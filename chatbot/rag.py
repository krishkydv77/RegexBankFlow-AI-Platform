"""Regex Bank, Jaipur - RAG chatbot.

Speed design
  * FAISS indexes are built once, saved to chatbot/faiss_index/ and re-used on every restart.
  * Query is embedded ONCE and searched in both indexes (MD + PDF).
  * Intent routing is rule based (no LLM call), greetings are answered instantly.
  * Identical non-sensitive questions are served from a small TTL cache.
  * LLM answers are short (max_tokens) and use only the top chunks.
Safety design
  * Sensitive / account-specific questions pause for a human Bank Officer approval.
  * Questions about banking that are NOT in the knowledge base use web search + LLM.
  * Non-banking questions are politely refused.
"""
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Literal, Optional, TypedDict
import weakref

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from logger import Timer, log_metric, log_step, logger, request_id_var
from sql import get_accounts_by_ids

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
KNOWLEDGE_DIR = BASE_DIR / "basic_knowledge"
MD_PATH = KNOWLEDGE_DIR / "bank_every_information.md"
PDF_PATH = KNOWLEDGE_DIR / "bank_policy.pdf"
INDEX_DIR = BASE_DIR / "faiss_index"

CHUNK_SIZE = 400      # same for the MD and the PDF
CHUNK_OVERLAP = 50    # same for the MD and the PDF
TOP_K = 3
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
MIN_RELEVANCE = float(os.getenv("RAG_MIN_RELEVANCE", "0.35"))  # cosine; below this the KB "does not know"
ENABLE_WEB_SEARCH = os.getenv("ENABLE_WEB_SEARCH", "true").lower() == "true"
WEB_TIMEOUT_SEC = float(os.getenv("WEB_SEARCH_TIMEOUT", "5"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "350"))
CACHE_TTL_SEC = int(os.getenv("CHAT_CACHE_TTL", "600"))


# ============================================================================ knowledge base (FAISS)
def _make_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL, encode_kwargs={"normalize_embeddings": True})


def _clean_pdf_text(text: str) -> str:
    """pypdf returns one '\\n' for every wrapped line. Restore paragraphs (clause numbers), join the rest."""
    text = text.replace("\r", "")
    text = re.sub(r"\n(?=\d{1,2}\.\d{1,2}\s)", "\n\n", text)       # "4.2 ..." starts a clause
    text = re.sub(r"\n(?=\d{1,2}\.\s+[A-Z]{3})", "\n\n", text)     # "4. DUAL ..." starts a section
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    return re.sub(r"[ \t]+", " ", text).strip()


def _md_chunks() -> list[Document]:
    splitter = RecursiveCharacterTextSplitter.from_language(
        Language.MARKDOWN, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    text = MD_PATH.read_text(encoding="utf-8")
    return splitter.create_documents([text], metadatas=[{"source": MD_PATH.name, "kind": "md"}])


def _pdf_chunks() -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
    )
    pages = PyPDFLoader(str(PDF_PATH)).load()
    for page in pages:
        page.page_content = _clean_pdf_text(page.page_content)
        page.metadata.update({"source": PDF_PATH.name, "kind": "pdf"})
    return splitter.split_documents(pages)


def _fingerprint(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    h.update(f"{CHUNK_SIZE}|{CHUNK_OVERLAP}|{EMBED_MODEL}|v2".encode())
    return h.hexdigest()


class KnowledgeBase:
    """Two separate FAISS indexes (MD and PDF), each chunked with size 400 / overlap 50."""

    SOURCES = {"md": (MD_PATH, _md_chunks), "pdf": (PDF_PATH, _pdf_chunks)}

    def __init__(self) -> None:
        self.embeddings = None
        self.stores: dict[str, FAISS] = {}
        self.info: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    @property
    def ready(self) -> bool:
        return bool(self.stores)

    @log_step(f"Load/Build FAISS Knowledge Base (chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    def load(self) -> None:
        with self._lock:
            if self.ready:
                return
            self.embeddings = _make_embeddings()
            for name, (path, make_chunks) in self.SOURCES.items():
                if not path.exists():
                    logger.warning("Knowledge file missing, skipped: %s", path)
                    continue
                folder = INDEX_DIR / name
                meta_file = folder / "meta.json"
                fp = _fingerprint(path)
                store: Optional[FAISS] = None
                if meta_file.exists() and (folder / "index.faiss").exists():
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                    if meta.get("fingerprint") == fp:
                        store = FAISS.load_local(
                            str(folder), self.embeddings, allow_dangerous_deserialization=True  # our own file
                        )
                        self.info[name] = meta
                        logger.info("Loaded saved FAISS index '%s' (%s chunks) from disk", name, meta["chunks"])
                if store is None:
                    chunks = make_chunks()
                    store = FAISS.from_documents(chunks, self.embeddings)
                    folder.mkdir(parents=True, exist_ok=True)
                    store.save_local(str(folder))
                    lengths = [len(c.page_content) for c in chunks]
                    meta = {
                        "fingerprint": fp, "file": path.name, "chunks": len(chunks),
                        "chunk_size": CHUNK_SIZE, "chunk_overlap": CHUNK_OVERLAP,
                        "max_chunk_chars": max(lengths), "avg_chunk_chars": round(sum(lengths) / len(lengths), 1),
                    }
                    meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
                    self.info[name] = meta
                    logger.info("Built FAISS index '%s': %d chunks (size=%d, overlap=%d)",
                                name, len(chunks), CHUNK_SIZE, CHUNK_OVERLAP)
                    log_metric("rag_chunks_built", source=name, total_chunks=len(chunks),
                               chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
                self.stores[name] = store
            if not self.stores:
                raise FileNotFoundError(f"No knowledge files found in {KNOWLEDGE_DIR}")
            self.embeddings.embed_query("warm up")  # first call is slow; pay it at startup, not for the user

    def search(self, query: str, k: int = TOP_K) -> list[tuple[Document, float]]:
        if not self.ready:
            self.load()
        vec = self.embeddings.embed_query(query)  # embedded once, used for both indexes
        hits: list[tuple[Document, float]] = []
        for store in self.stores.values():
            for doc, dist in store.similarity_search_with_score_by_vector(vec, k=k):
                hits.append((doc, 1.0 - float(dist) / 2.0))  # squared L2 of unit vectors -> cosine
        hits.sort(key=lambda h: h[1], reverse=True)
        return hits[:k]


KB = KnowledgeBase()


def init_knowledge_base() -> None:
    KB.load()


def get_kb_info() -> dict[str, Any]:
    return {"ready": KB.ready, "embedding_model": EMBED_MODEL, "min_relevance": MIN_RELEVANCE, "indexes": KB.info}


# ============================================================================ LLM + web
@lru_cache(maxsize=1)
def _get_groq_llm() -> Optional[ChatGroq]:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    model_name = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant").strip() or "llama-3.1-8b-instant"
    if not api_key or api_key == "gsk_your_groq_api_key_here":
        logger.warning("GROQ_API_KEY is not configured in .env; using grounded fallback")
        return None
    return ChatGroq(
        model=model_name, temperature=0.2, api_key=api_key,
        max_tokens=LLM_MAX_TOKENS, timeout=20, max_retries=1,
    )


_web_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="web")


def _ddgs_text(query: str, n: int) -> list[dict[str, str]]:
    from ddgs import DDGS  # imported lazily so the app still starts without the package

    rows = DDGS(timeout=int(WEB_TIMEOUT_SEC)).text(query, max_results=n, region="in-en", safesearch="moderate")
    return [
        {"title": r.get("title", ""), "url": r.get("href", ""), "snippet": (r.get("body") or "")[:350]}
        for r in rows or []
    ]


def _web_search(query: str, n: int = 4) -> list[dict[str, str]]:
    if not ENABLE_WEB_SEARCH:
        return []
    with Timer() as t:
        try:
            results = _web_pool.submit(_ddgs_text, query, n).result(timeout=WEB_TIMEOUT_SEC + 1)
        except Exception as exc:  # noqa: BLE001 - timeouts, rate limits, offline
            logger.warning("Web search failed/timed out: %s", exc)
            results = []
    log_metric("web_search", results=len(results), ms=t.ms)
    return results


def _format_history(history: list[dict[str, str]], limit: int = 4) -> str:
    if not history:
        return "(none)"
    return "\n".join(f"{m.get('role', 'user').upper()}: {m.get('content', '')[:300]}" for m in history[-limit:])


def _llm_answer(system: str, human: str) -> Optional[str]:
    llm = _get_groq_llm()
    if not llm:
        return None
    try:
        with Timer() as t:
            resp = llm.invoke([("system", system), ("human", human)])
        log_metric("llm_call", ms=t.ms)
        return str(resp.content).strip()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Groq LLM call failed, using fallback: %s", exc)
        return None


_STYLE = "Reply in the same language style as the user (English, Hindi or Hinglish). Be polite and concise (max 5 sentences)."
KB_SYSTEM = (
    "You are the official AI Banking Assistant of 'Regex Bank, Jaipur'. "
    "Answer ONLY from the Bank Context. If the context does not contain the answer, say you do not have that "
    "information and suggest calling 1800-120-7349. Never invent rates, fees or policies. "
    "Never ask for OTP, PIN, CVV or passwords. " + _STYLE
)
WEB_SYSTEM = (
    "You are a banking-sector assistant for 'Regex Bank, Jaipur' customers. Answer the GENERAL banking question "
    "using the web results (if any) and well-established banking knowledge about India. "
    "Do NOT state any Regex Bank specific rate, fee or policy. Say if you are unsure. "
    "Do not repeat URLs. " + _STYLE
)


# ============================================================================ intent rules (no LLM -> fast)
GREETINGS = {"hello", "hi", "hey", "namaste", "namaskar", "hola", "good morning", "good afternoon", "good evening"}
THANKS = {"thanks", "thank you", "thankyou", "thx", "dhanyavad", "shukriya", "bye", "goodbye", "ok thanks"}

BANKING_WORDS = {
    "bank", "banks", "banking", "regexbank", "account", "acount", "khata", "transfer", "transfar", "transaction",
    "money", "paisa", "paise", "balance", "balence", "loan", "lone", "karz", "emi", "msme", "vyapar", "fd", "rd",
    "deposit", "interest", "intrest", "byaj", "branch", "ifsc", "upi", "neft", "rtgs", "imps", "kyc", "atm",
    "debit", "credit", "card", "cheque", "passbook", "statement", "savings", "salary", "ombudsman", "grievance",
    "otp", "pan", "aadhaar", "aadhar", "withdraw", "withdrawal", "nominee", "nomination", "rbi", "repo", "crr",
    "slr", "npa", "cibil", "inflation", "mortgage", "forex", "locker", "overdraft", "fees", "charges", "dormant",
    "phishing", "fraud", "emi", "tenure", "collateral", "gst", "tds", "sip", "dicgc",
}
BANKING_PHRASES = (
    "regex bank", "fixed deposit", "recurring deposit", "mutual fund", "interest rate", "rate of interest",
    "current account", "home loan", "personal loan", "education loan", "credit score", "net banking",
    "open account", "close account", "delete account", "send money", "bank timing", "minimum balance",
)
OTHER_BANKS = {
    "sbi", "hdfc", "icici", "axis", "pnb", "kotak", "canara", "idfc", "yes bank", "bank of baroda", "bob",
    "union bank", "indusind", "paytm bank", "hsbc", "citibank", "citi bank", "standard chartered",
}

# Needs an officer approval (and an Account ID where the answer is account specific)
PERSONAL_LOOKUP = [
    r"\b(my|mera|meri|mere|apna|apni)\b.{0,25}\b(balance|balence|account\s*(details|number|status|info)|statement|passbook|transactions?)\b",
    r"\bbalance\s*(of|check|enquiry|inquiry|kitna|batao|bata|dikhao|dikha)\b",
    r"\b(kitna|how\s+much)\b.{0,20}\bbalance\b",
    r"\b(other|another|someone|dusre|kisi\s+aur|kisi\s+or)\b.{0,25}\b(customer|user|account|person|ka|ki|ke)\b",
    r"\b(account|customer|holder)\s+(details|info|information|number|status)\b",
    r"\btransaction\s+(history|details|list)\b",
    r"\b(phone|mobile|email)\b.{0,15}\b(number|no|id|of)\b",
    r"\bstatement\s+of\b",
]
INTERNAL_SENSITIVE = [
    r"\bledger\b", r"\bdatabase\b", r"\bdb\s+dump\b", r"\boverride\b", r"\bvault\b", r"\btreasury\b",
    r"internal\s+(policy|audit|document|data)", r"audit\s+log", r"\bconfidential\b", r"\bsensitive\b",
    r"\ball\s+accounts\b",
]
LOOKUP_HINT_WORDS = {"balance", "balence", "details", "detail", "statement", "history", "status", "holder", "phone", "email", "info"}

_WORD = re.compile(r"[a-z0-9]+")
_ID_TOKEN = re.compile(r"[A-Za-z0-9_-]{3,32}")


def _norm(q: str) -> str:
    return re.sub(r"\s+", " ", q.lower().strip())


def _tokens(q: str) -> set[str]:
    words = _WORD.findall(q.lower())
    return set(words) | {w[:-1] for w in words if len(w) > 3 and w.endswith("s")}


def _is_small(q: str, vocab: set[str]) -> bool:
    clean = re.sub(r"[^\w\s]", "", q.lower()).strip()
    if clean in vocab:
        return True
    return len(clean.split()) <= 3 and any(clean.startswith(v + " ") for v in vocab)


def _is_banking_query(q: str, has_account_ids: bool) -> bool:
    ql = _norm(q)
    return (
        has_account_ids
        or any(re.search(p, ql) for p in INTERNAL_SENSITIVE)  # ledger / vault ... -> must reach the approval gate
        or bool(_detect_navigation_action(ql))
        or bool(_tokens(ql) & BANKING_WORDS)
        or any(p in ql for p in BANKING_PHRASES)
    )


def _mentions_other_bank(q: str) -> bool:
    ql = _norm(q)
    if "regex" in ql:
        return False
    toks = _tokens(ql)
    return any((b in ql if " " in b else b in toks) for b in OTHER_BANKS) or "other bank" in ql or "dusre bank" in ql


def _account_id_candidates(q: str) -> set[str]:
    out = set()
    for tok in _ID_TOKEN.findall(q):
        if any(c.isdigit() for c in tok) and any(c.isalpha() for c in tok):
            out.add(tok.upper())
    return out


def _detect_navigation_action(query: str) -> Optional[dict[str, str]]:
    q = query.lower()
    if any(k in q for k in ["open account", "new account", "create account", "account open", "khata khol", "account khol"]):
        return {"label": "Open New Bank Account ->", "target_section": "open-account-section", "url": "#open-account-section"}
    if any(k in q for k in ["delete account", "close account", "account close", "account delete", "khata band"]):
        return {"label": "Manage / Close Account ->", "target_section": "accounts-list-section", "url": "#accounts-list-section"}
    if any(k in q for k in ["transfer", "send money", "paise bhej", "fund transfer", "payment"]):
        return {"label": "Go to Fund Transfer (Dual Approval) ->", "target_section": "transfer-section", "url": "#transfer-section"}
    return None


# ============================================================================ LangGraph workflow
class ChatState(TypedDict):
    query: str
    session_id: Optional[str]
    chat_history: list[dict[str, str]]
    intent: str  # greeting | non_bank | need_account_id | sensitive_bank | bank_rag
    account_ids: list[str]
    bank_decision: Optional[str]
    retrieved: list[dict[str, Any]]
    kb_hit: bool
    answer: str
    sources: list[str]
    source_type: str  # system | kb | web | db
    action_link: Optional[dict[str, str]]
    requires_bank_approval: bool


@log_step("Chatbot Node: classify_query_node")
def classify_query_node(state: ChatState) -> dict:
    q = state["query"]
    nav = _detect_navigation_action(q)
    account_ids: list[str] = []
    candidates = _account_id_candidates(q)
    if candidates and not (_is_small(q, GREETINGS) or _is_small(q, THANKS)):
        try:
            account_ids = [r["account_id"] for r in get_accounts_by_ids(candidates)]
        except Exception as exc:  # noqa: BLE001 - chat must keep working if MySQL is down
            logger.warning("Account lookup failed in classify: %s", exc)

    if _is_small(q, GREETINGS) or _is_small(q, THANKS):
        intent = "greeting"
    elif not _is_banking_query(q, bool(account_ids)):
        intent = "non_bank"
    else:
        ql = _norm(q)
        personal = any(re.search(p, ql) for p in PERSONAL_LOOKUP)
        internal = any(re.search(p, ql) for p in INTERNAL_SENSITIVE)
        asks_lookup = bool(candidates) and bool(_tokens(ql) & LOOKUP_HINT_WORDS)
        if account_ids:
            intent = "sensitive_bank"
        elif personal or asks_lookup:
            intent = "need_account_id"
        elif internal:
            intent = "sensitive_bank"
        else:
            intent = "bank_rag"

    logger.info("Classified query | intent=%s | account_ids=%s | nav=%s", intent, account_ids,
                nav["target_section"] if nav else None)
    return {
        "intent": intent,
        "account_ids": account_ids,
        "action_link": nav,
        "requires_bank_approval": intent == "sensitive_bank",
    }


def route_chat(state: ChatState) -> str:
    return {
        "greeting": "welcome_node",
        "non_bank": "reject_non_bank_node",
        "need_account_id": "need_account_id_node",
        "sensitive_bank": "bank_chat_approval_node",
    }.get(state["intent"], "retrieve_node")


@log_step("Chatbot Node: welcome_node")
def welcome_node(state: ChatState) -> dict:
    q = state["query"]
    if _is_small(q, THANKS):
        msg = "Aapka swagat hai! Koi aur sawal ho to bejhijhak puchhiye. - Regex Bank, Jaipur"
    else:
        msg = (
            "Namaste & Welcome to **Regex Bank, Jaipur**! Main aapki kaise madad kar sakta hoon? "
            "Aap account opening, fund transfer, FD/Loan interest rates, ya bank policies ke baare mein puchh sakte hain."
        )
    return {"answer": msg, "sources": [], "source_type": "system"}


@log_step("Chatbot Node: reject_non_bank_node")
def reject_non_bank_node(state: ChatState) -> dict:
    msg = (
        "Maaf kijiye, main sirf **banking** se judi jaankari (accounts, loans, interest rates, UPI/NEFT, "
        "bank policies aur general banking sawal) ka jawab de sakta hoon. Kripya banking se sambandhit sawal puchein."
    )
    return {"answer": msg, "sources": [], "source_type": "system"}


@log_step("Chatbot Node: need_account_id_node")
def need_account_id_node(state: ChatState) -> dict:
    msg = (
        "Account ki jaankari (jaise balance ya details) ke liye mujhe ek **valid Account ID** chahiye, "
        "jaise `ACC1001`. Aapne jo ID diya wo mila nahi ya diya hi nahi. Kripya sahi Account ID ke saath "
        "dobara puchein, tab Bank Officer ki manzoori li jayegi."
    )
    return {"answer": msg, "sources": ["bank_policy.pdf"], "source_type": "system"}


@log_step("Chatbot Node: bank_chat_approval_node (Human Approval from BANK)")
def bank_chat_approval_node(state: ChatState) -> dict:
    ids = state.get("account_ids") or []
    logger.info("[CHATBOT SENSITIVE GUARD] Pausing for BANK Officer approval | accounts=%s", ids)
    target = f" for account(s) {', '.join(ids)}" if ids else ""
    decision = interrupt(
        {
            "stage": "CHATBOT_BANK_APPROVAL",
            "approver_role": "BANK",
            "waiting_for": "BANK",
            "query": state["query"],
            "account_ids": ids,
            "message": (
                f"Sensitive Query Alert: User asked '{state['query']}'{target}. "
                "Regex Bank Officer approval is required before sharing this information."
            ),
        }
    )
    normalized = str(decision).strip().lower()
    logger.info("[CHATBOT SENSITIVE GUARD] BANK decision='%s'", normalized)
    log_metric("chatbot_bank_approval", decision=normalized, accounts=ids)
    return {"bank_decision": normalized}


def after_chat_bank_route(state: ChatState) -> str:
    if (state.get("bank_decision") or "") in {"yes", "y", "true", "approve", "approved"}:
        return "sensitive_answer_node"
    return "reject_sensitive_node"


@log_step("Chatbot Node: reject_sensitive_node")
def reject_sensitive_node(state: ChatState) -> dict:
    return {
        "answer": (
            "Security Policy Notice: Regex Bank, Jaipur Officer ne is sensitive/critical information "
            "ko share karne ki anumati (approval) nahi di hai. Suraksha kaaranon se yeh jankari nahi di ja sakti."
        ),
        "sources": ["bank_policy.pdf"],
        "source_type": "system",
    }


def _mask(value: str, keep_start: int = 2, keep_end: int = 2) -> str:
    if not value or len(value) <= keep_start + keep_end:
        return value or "-"
    return value[:keep_start] + "X" * (len(value) - keep_start - keep_end) + value[-keep_end:]


@log_step("Chatbot Node: sensitive_answer_node (after Bank approval)")
def sensitive_answer_node(state: ChatState) -> dict:
    ids = state.get("account_ids") or []
    if ids:
        rows = get_accounts_by_ids(ids)
        wants_contact = bool(_tokens(state["query"]) & {"phone", "mobile", "email"})
        lines = []
        for r in rows:
            line = (
                f"Account {r['account_id']} | Holder: {r['holder_name']} | Branch: {r['branch']} | "
                f"Type: {r['account_type']} | Status: {r['status']} | Balance: ₹{r['balance']:,.2f}"
            )
            if wants_contact:
                line += f" | Phone: {_mask(r['phone'])} | Email: {_mask(r['email'], 2, 8)}"
            lines.append(line)
        answer = "Bank Officer approved. Yeh rahi account ki jaankari:\n" + "\n".join(lines)
        return {"answer": answer, "sources": ["Core Banking DB (Officer approved)"], "source_type": "db"}

    hits = KB.search(state["query"], k=TOP_K)
    chunks = [d for d, _ in hits]
    answer = _kb_answer(state["query"], chunks, state.get("chat_history") or [], approved=True)
    return {"answer": answer, "sources": sorted({d.metadata.get("source", "kb") for d in chunks}), "source_type": "kb"}


@log_step("Chatbot Node: retrieve_node (FAISS)")
def retrieve_node(state: ChatState) -> dict:
    q = state["query"]
    with Timer() as t:
        hits = KB.search(q, k=TOP_K)
    best = hits[0][1] if hits else 0.0
    other_bank = _mentions_other_bank(q)
    kb_hit = bool(hits) and best >= MIN_RELEVANCE and not other_bank
    log_metric("rag_retrieval", best_score=round(best, 3), kb_hit=kb_hit, other_bank=other_bank, ms=t.ms)
    return {
        "kb_hit": kb_hit,
        "retrieved": [
            {"text": d.page_content, "source": d.metadata.get("source", "kb"), "score": round(s, 3)}
            for d, s in hits
        ],
    }


def after_retrieve_route(state: ChatState) -> str:
    return "rag_answer_node" if state.get("kb_hit") else "web_answer_node"


def _kb_answer(query: str, chunks: list[Document], history: list[dict[str, str]], approved: bool = False) -> str:
    context = "\n".join(f"[{c.metadata.get('source', 'doc')}] {c.page_content}" for c in chunks)
    human = (
        f"Bank Officer approval granted: {approved}\n"
        f"Chat History:\n{_format_history(history)}\n\nBank Context:\n{context}\n\nCustomer Question: {query}"
    )
    text = _llm_answer(KB_SYSTEM, human)
    if text:
        return text
    best = " ".join(c.page_content.strip() for c in chunks[:2])
    best = re.sub(r"^#+\s*", "", best, flags=re.M).replace("Question: ", "").replace(" Answer: ", " ")
    return f"According to Regex Bank, Jaipur records: {re.sub(r'\s+', ' ', best)}"


@log_step("Chatbot Node: rag_answer_node")
def rag_answer_node(state: ChatState) -> dict:
    chunks = [
        Document(page_content=r["text"], metadata={"source": r["source"]}) for r in state.get("retrieved") or []
    ]
    answer = _kb_answer(state["query"], chunks, state.get("chat_history") or [])
    nav = state.get("action_link")
    if nav:
        answer += f"\n\nDirect Action: Neeche diye button par click karke seedha **{nav['label']}** par jayein."
    sources = sorted({c.metadata["source"] for c in chunks})
    log_metric("rag_query_answered", sources=sources)
    return {"answer": answer, "sources": sources, "source_type": "kb"}


@log_step("Chatbot Node: web_answer_node (banking question not in knowledge base)")
def web_answer_node(state: ChatState) -> dict:
    q = state["query"]
    results = _web_search(q)
    web_ctx = "\n".join(f"- {r['title']}: {r['snippet']}" for r in results) or "(no web results available)"
    human = (
        f"Chat History:\n{_format_history(state.get('chat_history') or [])}\n\n"
        f"Web results:\n{web_ctx}\n\nQuestion: {q}"
    )
    text = _llm_answer(WEB_SYSTEM, human)
    if not text:
        if results:
            text = " ".join(r["snippet"] for r in results[:2])
        else:
            text = (
                "Yeh jaankari mere Regex Bank knowledge base mein nahi hai aur abhi internet se bhi nahi mil paayi. "
                "Kripya 1800-120-7349 par sampark karein."
            )
    text += "\n\n(General banking information - not an official Regex Bank rate or policy.)"
    domains = []
    for r in results[:3]:
        m = re.match(r"https?://(?:www\.)?([^/]+)", r["url"] or "")
        if m:
            domains.append(m.group(1))
    return {"answer": text, "sources": domains, "source_type": "web"}


chat_checkpointer = MemorySaver()
chat_builder = StateGraph(ChatState)
for _name, _fn in [
    ("classify_query_node", classify_query_node),
    ("welcome_node", welcome_node),
    ("reject_non_bank_node", reject_non_bank_node),
    ("need_account_id_node", need_account_id_node),
    ("bank_chat_approval_node", bank_chat_approval_node),
    ("reject_sensitive_node", reject_sensitive_node),
    ("sensitive_answer_node", sensitive_answer_node),
    ("retrieve_node", retrieve_node),
    ("rag_answer_node", rag_answer_node),
    ("web_answer_node", web_answer_node),
]:
    chat_builder.add_node(_name, _fn)

chat_builder.add_edge(START, "classify_query_node")
chat_builder.add_conditional_edges(
    "classify_query_node",
    route_chat,
    {
        "welcome_node": "welcome_node",
        "reject_non_bank_node": "reject_non_bank_node",
        "need_account_id_node": "need_account_id_node",
        "bank_chat_approval_node": "bank_chat_approval_node",
        "retrieve_node": "retrieve_node",
    },
)
chat_builder.add_conditional_edges(
    "bank_chat_approval_node",
    after_chat_bank_route,
    {"sensitive_answer_node": "sensitive_answer_node", "reject_sensitive_node": "reject_sensitive_node"},
)
chat_builder.add_conditional_edges(
    "retrieve_node",
    after_retrieve_route,
    {"rag_answer_node": "rag_answer_node", "web_answer_node": "web_answer_node"},
)
for _end in ("welcome_node", "reject_non_bank_node", "need_account_id_node", "reject_sensitive_node",
             "sensitive_answer_node", "rag_answer_node", "web_answer_node"):
    chat_builder.add_edge(_end, END)

chatbot_graph = chat_builder.compile(checkpointer=chat_checkpointer)


# ============================================================================ sessions, cache, locks
class IdempotencyConflict(ValueError):
    """Same chat_thread_id re-used with a different question."""


class ThreadNotFound(LookupError):
    pass


_locks: "weakref.WeakValueDictionary[str, threading.Lock]" = weakref.WeakValueDictionary()
_locks_guard = threading.Lock()


def _thread_lock(thread_id: str) -> threading.Lock:
    with _locks_guard:
        lock = _locks.get(thread_id)
        if lock is None:
            lock = threading.Lock()
            _locks[thread_id] = lock
        return lock


_SESSIONS: "OrderedDict[str, deque]" = OrderedDict()
_SESSIONS_LOCK = threading.Lock()
MAX_SESSIONS, MAX_TURNS = 300, 8


def _history(session_id: Optional[str]) -> list[dict[str, str]]:
    if not session_id:
        return []
    with _SESSIONS_LOCK:
        return list(_SESSIONS.get(session_id, ()))


def _remember(session_id: Optional[str], query: str, answer: str, sensitive: bool) -> None:
    if not session_id:
        return
    with _SESSIONS_LOCK:
        turns = _SESSIONS.setdefault(session_id, deque(maxlen=MAX_TURNS))
        _SESSIONS.move_to_end(session_id)
        turns.append({"role": "user", "content": query})
        # account data / sensitive answers are never fed back into later LLM prompts
        turns.append({"role": "assistant", "content": "[sensitive answer withheld]" if sensitive else answer})
        while len(_SESSIONS) > MAX_SESSIONS:
            _SESSIONS.popitem(last=False)


_CACHE: "OrderedDict[str, tuple[float, dict]]" = OrderedDict()
_CACHE_LOCK = threading.Lock()


def _cache_get(query: str) -> Optional[dict]:
    key = _norm(query)
    with _CACHE_LOCK:
        item = _CACHE.get(key)
        if item and time.time() - item[0] < CACHE_TTL_SEC:
            _CACHE.move_to_end(key)
            return dict(item[1])
        _CACHE.pop(key, None)
    return None


def _cache_put(query: str, out: dict) -> None:
    with _CACHE_LOCK:
        _CACHE[_norm(query)] = (time.time(), dict(out))
        while len(_CACHE) > 256:
            _CACHE.popitem(last=False)


# ============================================================================ API helpers
def _snapshot_to_response(chat_thread_id: str, snap) -> dict[str, Any]:
    values = snap.values
    if snap.next:  # paused on bank_chat_approval_node
        pending = [i for t in snap.tasks for i in (t.interrupts or ())]
        payload = pending[0].value if pending else {}
        return {
            "chat_thread_id": chat_thread_id,
            "status": "PAUSED_FOR_BANK_APPROVAL",
            "interrupt": payload,
            "answer": (
                "Yeh ek critical/sensitive banking query hai. Regex Bank, Jaipur Officer ka "
                "Human Approval pending hai. Approve karne ke baad jawab dikhaya jayega."
            ),
            "sources": ["bank_policy.pdf"],
            "source_type": "system",
            "action_link": values.get("action_link"),
            "intent": values.get("intent"),
        }
    return {
        "chat_thread_id": chat_thread_id,
        "status": "COMPLETED",
        "interrupt": None,
        "answer": values.get("answer", ""),
        "sources": values.get("sources", []),
        "source_type": values.get("source_type", "system"),
        "action_link": values.get("action_link"),
        "intent": values.get("intent"),
    }


def _finish(out: dict[str, Any], values: dict[str, Any]) -> None:
    if out["status"] == "COMPLETED":
        _remember(values.get("session_id"), values.get("query", ""), out["answer"],
                  sensitive=out.get("intent") == "sensitive_bank")


@log_step("Invoke RAG Chatbot Graph")
def ask_bank_chatbot(chat_thread_id: str, query: str, session_id: Optional[str] = None) -> dict[str, Any]:
    token = request_id_var.set(chat_thread_id)
    try:
        with Timer() as t, _thread_lock(chat_thread_id):
            config = {"configurable": {"thread_id": chat_thread_id}}
            snap = chatbot_graph.get_state(config)
            if snap.values:  # same chat_thread_id again -> never run twice
                if snap.values.get("query") != query:
                    raise IdempotencyConflict(
                        f"chat_thread_id '{chat_thread_id}' was already used for a different question."
                    )
                if snap.next and "bank_chat_approval_node" not in snap.next:  # crashed half-way: continue it
                    chatbot_graph.invoke(None, config=config)
                    snap = chatbot_graph.get_state(config)
                out = _snapshot_to_response(chat_thread_id, snap)
                out["idempotent_replay"] = True
                return out

            history = _history(session_id)
            if not history:
                cached = _cache_get(query)
                if cached:
                    cached.update(chat_thread_id=chat_thread_id, cached=True, idempotent_replay=False)
                    log_metric("chatbot_ask", thread_id=chat_thread_id, status="COMPLETED", cached=True, ms=t.ms)
                    return cached

            logger.info("Chatbot query received | thread=%s | query='%s'", chat_thread_id, query)
            chatbot_graph.invoke(
                {
                    "query": query, "session_id": session_id, "chat_history": history, "intent": "bank_rag",
                    "account_ids": [], "bank_decision": None, "retrieved": [], "kb_hit": False, "answer": "",
                    "sources": [], "source_type": "system", "action_link": None, "requires_bank_approval": False,
                },
                config=config,
            )
            snap = chatbot_graph.get_state(config)
            out = _snapshot_to_response(chat_thread_id, snap)
            out.update(idempotent_replay=False, cached=False)
            _finish(out, snap.values)
            if out["status"] == "COMPLETED" and not history and out.get("intent") in {"greeting", "bank_rag", "non_bank"}:
                _cache_put(query, out)
            log_metric("chatbot_ask", thread_id=chat_thread_id, status=out["status"],
                       intent=out.get("intent"), source_type=out.get("source_type"), ms=t.ms)
            return out
    finally:
        request_id_var.reset(token)


@log_step("Resume RAG Chatbot Bank Approval")
def resume_bank_chatbot(chat_thread_id: str, decision: str) -> dict[str, Any]:
    token = request_id_var.set(chat_thread_id)
    try:
        with Timer() as t, _thread_lock(chat_thread_id):
            config = {"configurable": {"thread_id": chat_thread_id}}
            snap = chatbot_graph.get_state(config)
            if not snap.values:
                raise ThreadNotFound(f"No chat found for chat_thread_id '{chat_thread_id}'.")
            if "bank_chat_approval_node" not in snap.next:  # already answered (double click / retry)
                out = _snapshot_to_response(chat_thread_id, snap)
                out["idempotent_replay"] = True
                return out

            logger.info("Resuming chatbot Bank approval | thread=%s | decision='%s'", chat_thread_id, decision)
            chatbot_graph.invoke(Command(resume=decision), config=config)
            snap = chatbot_graph.get_state(config)
            out = _snapshot_to_response(chat_thread_id, snap)
            out["idempotent_replay"] = False
            _finish(out, snap.values)
            log_metric("chatbot_resume", thread_id=chat_thread_id, status=out["status"], ms=t.ms)
            return out
    finally:
        request_id_var.reset(token)
