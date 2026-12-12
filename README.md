# RegexBankFlow-AI-Platform

**AI-powered digital banking platform with human-in-the-loop approvals, a RAG banking assistant, and an event-driven automation agent.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-0.2.60-1C3C3C)
![MySQL](https://img.shields.io/badge/MySQL-8%2B-4479A1?logo=mysql&logoColor=white)
![FAISS](https://img.shields.io/badge/Vector%20Search-FAISS-0467DF)
![Groq](https://img.shields.io/badge/LLM-Groq%20Llama%203.1-F55036)

> **Regex Bank, Jaipur** is a fictional bank built for learning and demonstration. All rates, fees, branches and policies in the knowledge files are sample data.



## 1. Overview

RegexBankFlow-AI-Platform combines three systems in a single FastAPI application:

| System | What it does |
| --- | --- |
| **Banking core** | Open and close accounts, and transfer money with **two human approvals** (Customer, then Bank). Built as a LangGraph workflow on top of MySQL. |
| **RAG chatbot** | Answers from the bank's Markdown and PDF knowledge base using **FAISS**. Falls back to web search for general banking questions, and asks a **Bank Officer for approval** before sharing sensitive data. |
| **Automation agent** | Listens to signed **webhooks**, puts events on a durable **queue**, runs **workflows** per trigger, and handles failures with **idempotent execution, retries with backoff and a Dead Letter Queue (DLQ)**. |

The main goal of the project is to show how money-moving operations can be made safe: no accidental double debit, no double credit, every approval confirmed, every event traceable.

---

## 2. Key Features

### Banking
- Open an account with **any initial deposit** (for example `10012` or `23456.10`, up to 2 decimal places).
- Transfer **any amount up to the sender's balance**. There is no "round number" rule.
- **Balance is validated before any approval** is requested.
- **1st Approval (Customer)** and **2nd Approval (Regex Bank)**, each with a Yes / No confirmation popup.
- Atomic MySQL transfer with row locks taken in sorted order, so opposite transfers never deadlock.
- Account closing records the paid-out balance in the ledger, so money never disappears silently.
- Full audit log in Markdown (`logs/banking.md`) and JSON Lines metrics (`logs/metrics.jsonl`).

### Idempotency and safety
- `thread_id` is the idempotency key of a transfer. Re-sending it never starts a second transfer.
- The same `thread_id` with different details returns `409 Conflict`.
- Approvals carry a `stage` (`CUSTOMER` or `BANK`), so a double click can never be read as the other approver's decision.
- The ledger has a **UNIQUE `idempotency_key`**, so even after a server restart the money cannot move twice.

### RAG chatbot
- Two separate **FAISS indexes**: one for the Markdown file and one for the PDF. Both use **chunk size 400 and overlap 50**.
- Indexes are saved to disk and reloaded in about a millisecond on restart.
- Rule-based intent routing (no LLM call), instant greetings, and a TTL answer cache for repeated questions.
- **Human approval** for sensitive questions (another customer's data, balances, internal ledger details).
- **Web search fallback** for banking questions that are not in the knowledge base, including questions about other banks.
- Polite refusal of non-banking questions.
- Conversation memory per session. Sensitive answers are never fed back into later prompts.

### Automation agent
- Signed webhook endpoint (**HMAC-SHA256**) that replies `202` immediately.
- Durable MySQL queue consumed by background workers (`SELECT ... FOR UPDATE SKIP LOCKED`).
- Trigger-to-workflow registry with step-level progress, so a retry resumes at the failed step.
- **Retry with exponential backoff and jitter**, **permanent vs transient error** classification, and a **DLQ with replay**.
- Crash recovery: an event stuck in `PROCESSING` is reclaimed after a visibility timeout.
- Live dashboard with a **Webhook Test Lab**, so every behaviour can be tested from the browser.



## 3. System Architecture

### 3.1 High level

```mermaid
flowchart LR
    UI[Web Dashboard<br/>index.html] -->|REST| API[FastAPI<br/>main.py]
    EXT[Payment Gateway<br/>Webhook] -->|signed POST| API

    API --> BANK[Banking Workflow<br/>LangGraph - banking.py]
    API --> BOT[RAG Chatbot<br/>LangGraph - rag.py]
    API --> QUEUE[(Event Queue<br/>MySQL)]

    BANK --> DB[(MySQL<br/>accounts, transactions)]
    BANK -- emits events --> QUEUE

    QUEUE --> AGENT[Automation Agent<br/>workers - automation.py]
    AGENT --> DB
    AGENT --> DLQ[(Dead Letter Queue)]

    BOT --> FAISS[(FAISS<br/>MD + PDF indexes)]
    BOT --> LLM[Groq LLM]
    BOT --> WEB[Web Search]
    BOT --> DB
```

### 3.2 Transfer workflow (two human approvals)

```mermaid
flowchart TD
    S([Start transfer]) --> V{Validate<br/>accounts + balance}
    V -- fails --> X([Stopped with message])
    V -- ok --> C[/1st Approval<br/>CUSTOMER/]
    C -- no --> R([Rejected - no money moved])
    C -- yes --> B[/2nd Approval<br/>REGEX BANK/]
    B -- no --> R
    B -- yes --> E[Atomic DB transfer<br/>+ ledger entry]
    E --> EV([Event: transfer.completed])
```

### 3.3 Automation pipeline

```mermaid
flowchart TD
    W[Webhook or internal event] --> SIG{Signature<br/>valid?}
    SIG -- no --> R401([401 Rejected])
    SIG -- yes --> VAL{Payload<br/>valid?}
    VAL -- no --> R422([422 Rejected])
    VAL -- yes --> DUP{Event ID<br/>seen before?}
    DUP -- yes --> R200([200 Duplicate ignored])
    DUP -- no --> Q[(Queue: PENDING)]
    Q --> WK[Worker claims event<br/>PROCESSING]
    WK --> WF[Run workflow steps<br/>skip finished steps]
    WF -- success --> DONE([DONE])
    WF -- transient error --> RT[RETRY<br/>backoff + jitter]
    RT --> Q
    WF -- permanent error --> DEAD([DLQ])
    WF -- retries exhausted --> DEAD
    DEAD -- operator replay --> Q
```

### 3.4 Chatbot routing

```mermaid
flowchart TD
    Q[User question] --> I{Intent<br/>rule based}
    I -- greeting --> G[Instant welcome]
    I -- not banking --> N[Polite refusal]
    I -- needs account ID --> A[Ask for Account ID]
    I -- sensitive --> H[/Bank Officer approval/]
    H -- approved --> DB[Answer from MySQL]
    H -- rejected --> D[Decline]
    I -- banking --> F[FAISS search<br/>MD + PDF]
    F -- good match --> K[LLM answer from<br/>knowledge base]
    F -- weak match or<br/>other bank --> W[Web search + LLM]
```



## 4. Tech Stack

| Layer | Technology |
| --- | --- |
| API | FastAPI, Uvicorn, Pydantic v2 |
| Workflow engine | LangGraph (`interrupt` / `Command` for human-in-the-loop, `MemorySaver` checkpointer) |
| Database | MySQL 8+ or MariaDB 10.6+ (`mysql-connector-python`) |
| Vector search | FAISS (`faiss-cpu`) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (normalized vectors, cosine relevance) |
| LLM | Groq `llama-3.1-8b-instant` through `langchain-groq` |
| Web search | `ddgs` (DuckDuckGo, no API key) |
| Documents | `pypdf` for reading, `fpdf2` for generating the sample policy PDF |
| Frontend | Plain HTML, CSS and JavaScript (no build step) |



## 5. Project Structure

```
RegexBankFlow-AI-Platform/
├── main.py                  # FastAPI app: routes, validation, webhook endpoint, lifespan
├── banking.py               # LangGraph transfer workflow, approvals, idempotent replay
├── automation.py            # Queue, worker agent, workflows, retry logic, DLQ
├── sql.py                   # MySQL access: atomic transfer, credit, validation, migrations
├── logger.py                # Markdown audit log + JSONL metrics + step timing
├── index.html               # Dashboard: accounts, transfers, automation, chatbot
├── requirements.txt
├── .env.example
├── README.md
├── logs/
│   ├── banking.md           # human readable audit log (auto generated)
│   └── metrics.jsonl        # machine readable metrics (auto generated)
└── chatbot/
    ├── __init__.py
    ├── rag.py               # RAG chatbot graph, FAISS index handling, web fallback
    ├── faiss_index/         # saved indexes (auto generated, safe to delete)
    └── basic_knowledge/
        ├── bank_every_information.md   # products, rates, branches, FAQs
        └── bank_policy.pdf             # security, privacy, AML, approval policy
```



## 6. Getting Started

### Prerequisites
- Python 3.10 or newer
- MySQL 8+ or MariaDB 10.6+ (required for `SKIP LOCKED`)
- A free [Groq API key](https://console.groq.com) (optional: without it the chatbot returns the matching knowledge text instead of a written answer)

### Installation

```bash
git clone https://github.com/krishkydv77/RegexBankFlow-AI-Platform.git
cd RegexBankFlow-AI-Platform

python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

### Configure and run

```bash
cp .env.example .env      # Windows: copy .env.example .env
# edit .env: MySQL password, GROQ_API_KEY, WEBHOOK_SECRET

python main.py
or
uv run uvicorn main:app --reload
```

Open **http://127.0.0.1:8000**.

On the first start the application:
1. creates the database and all tables (and migrates older tables),
2. downloads the embedding model (about 90 MB, once),
3. builds and saves the FAISS indexes,
4. starts the automation workers.



## 7. Configuration

All settings are read from `.env`.

| Variable | Default | Description |
| --- | --- | --- |
| `MYSQL_HOST` / `MYSQL_PORT` | `localhost` / `3306` | Database server |
| `MYSQL_USER` / `MYSQL_PASSWORD` | `root` / see `sql.py` | Database credentials. **Set your own password.** |
| `MYSQL_DATABASE` | `regexbankjaipur` | Created automatically |
| `GROQ_API_KEY` | none | Enables written LLM answers |
| `GROQ_MODEL` | `llama-3.1-8b-instant` | Groq model name |
| `ENABLE_WEB_SEARCH` | `true` | Web fallback for general banking questions |
| `RAG_MIN_RELEVANCE` | `0.35` | Minimum cosine score for a knowledge-base match |
| `EMBED_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |
| `WEBHOOK_SECRET` | none | **Required** for `POST /webhooks/{source}`. Without it the endpoint answers `503`. |
| `AUTOMATION_ENABLED` | `true` | Start the background workers |
| `AUTOMATION_DEMO_UI` | `false` | Show the Webhook Test Lab. **Testing only.** |
| `AUTOMATION_WORKERS` | `2` | Number of worker threads |
| `AUTOMATION_MAX_ATTEMPTS` | `5` | Attempts before an event goes to the DLQ |
| `AUTOMATION_BACKOFF_BASE` | `2` | First retry wait in seconds (doubles each time) |
| `AUTOMATION_BACKOFF_CAP` | `60` | Maximum retry wait in seconds |
| `AUTOMATION_STALE_SEC` | `120` | Time after which a stuck `PROCESSING` event is reclaimed |
| `AUTOMATION_POLL_SEC` | `2` | Worker idle polling interval |



## 8. Module Details

### 8.1 Banking Core and Dual Approval Transfers

**Rules**
- Account IDs are 3 to 32 characters: letters, digits, `-` or `_`.
- Money has at most 2 decimal places and a ceiling of 999,999,999.99.
- Sender and receiver must be different, active accounts.

**Transfer lifecycle**
1. `POST /transfers/start` validates accounts and balance. If invalid, the transfer stops before any approval.
2. The workflow pauses for the **Customer** approval.
3. The workflow pauses for the **Bank** approval.
4. Both rows are locked in sorted order, balances are re-checked, both balances are updated and the ledger row is written in **one transaction**.
5. A `transfer.completed` event is sent to the automation agent.

**Idempotency**

| Situation | Result |
| --- | --- |
| Same `thread_id`, same details | Existing result returned, no new run (`idempotent_replay: true`) |
| Same `thread_id`, different details | `409 Conflict` |
| Approval sent for the wrong stage (double click) | Ignored, current state returned |
| Same ledger `idempotency_key` after a restart | Blocked by the UNIQUE constraint |
| A run that crashed half way | Continued from the failed node on retry |

### 8.2 RAG Chatbot

**Knowledge base**
- `bank_every_information.md`: about 55 chunks (products, rates, branches, limits, Hinglish FAQs, glossary).
- `bank_policy.pdf`: about 49 chunks (privacy, KYC/AML, dual authorization, idempotency, fraud liability, AI usage policy).
- Each file has its own FAISS index. Chunk size is **400** and overlap is **50** for both.

**Answer paths**

| Question type | Example | Path |
| --- | --- | --- |
| Product, rate, branch | "Home loan ki eligibility kya hai?" | FAISS (MD) then LLM |
| Policy, security | "Dormant account kab mana jata hai?" | FAISS (PDF) then LLM |
| Other bank or not in knowledge base | "SBI home loan interest rate?" | Web search then LLM, labelled as general information |
| Needs an account | "ACC1001 ka balance batao" | Bank Officer approval, then answer from MySQL |
| Account question without an ID | "Mera balance kitna hai?" | Asks for an Account ID (no approval wasted) |
| Not banking | "Cricket score?" | Polite refusal |
| Greeting | "Hello" | Instant reply, no LLM call |

**Speed optimizations**
- Saved FAISS indexes and a warm-up query at startup.
- The question is embedded once and searched in both indexes.
- Rule-based intent detection instead of an LLM call.
- Short LLM answers (`max_tokens`) from the top 3 chunks only.
- TTL cache for repeated, non-sensitive questions.

**Sensitive answers**
- Approved answers are shown once.
- They are replaced by a placeholder in the conversation memory, so they are never reused in later prompts.

### 8.3 Event-Triggered Automation Agent

**Triggers and workflows**

| Trigger | Source | Workflow steps |
| --- | --- | --- |
| `payment.received` | External webhook | `credit_account` (idempotent) → `notify_customer` → `large_credit_review` |
| `transfer.completed` | Banking workflow | `notify_both` → `fraud_screen` → `low_balance_check` |
| `account.opened` | Banking workflow | `send_welcome` → `schedule_kyc_followup` |
| `account.closed` | Banking workflow | `send_closure_notice` → `schedule_retention` |
| `demo.flaky` | Dashboard | `prepare` → `flaky_step` → `finish` (retry and DLQ demo) |

Alerts: a transfer or credit of **₹10,00,000 or more** raises a HIGH alert for senior officer review, and a sender balance below **₹1,000** raises a low-balance warning.

> Notifications are recorded in the `automation_actions` table. No real SMS is sent. Replace the step functions in `automation.py` to connect a real SMS or email provider.

**Webhook contract**

```
POST /webhooks/{source}
X-Signature: sha256=<hex HMAC-SHA256 of the raw body using WEBHOOK_SECRET>
X-Event-ID:  optional idempotency key (or send "event_id" in the body)

{
  "event_id": "evt-1001",
  "event_type": "payment.received",
  "data": { "account_id": "ACC1001", "amount": 500.50, "reference": "UPI-8841" }
}
```

| Response | Meaning |
| --- | --- |
| `202` | New event queued |
| `200` with `duplicate: true` | Event was already received, ignored |
| `401` | Invalid signature |
| `422` | Unknown trigger or invalid payload |
| `503` | `WEBHOOK_SECRET` not configured, or the queue is unavailable |

**Event states**

`PENDING` → `PROCESSING` → `DONE`, or `PROCESSING` → `RETRY` → `PROCESSING` ..., or → `DEAD` (in the DLQ).

**Retry policy**
- Transient errors (database hiccup, downstream outage) retry after `2s, 4s, 8s, 16s` (doubling, with 20% jitter, capped at 60s). Default is 5 attempts.
- Permanent errors (invalid data, missing or closed account) go straight to the DLQ.
- A replay from the DLQ resets the attempts. Steps that already finished are skipped, and the ledger key prevents a double credit.

**Idempotency layers**
1. `event_key` is UNIQUE, so duplicate deliveries are dropped at the door.
2. Finished steps are stored and never re-run on retry.
3. Side effects use unique keys (`automation_actions`, ledger `idempotency_key`).



## 9. API Reference

Interactive docs are available at **http://127.0.0.1:8000/docs** (Swagger UI).

### Banking

| Method | Endpoint | Description |
| --- | --- | --- |
| `POST` | `/accounts/open` | Open an account |
| `DELETE` | `/accounts/{account_id}` | Close an account |
| `GET` | `/accounts` | List accounts |
| `GET` | `/transactions` | Latest ledger entries |
| `POST` | `/transfers/start` | Start a transfer (body: `thread_id`, `from_account`, `to_account`, `amount`) |
| `POST` | `/transfers/resume` | Give an approval (body: `thread_id`, `stage`, `decision`) |
| `GET` | `/transfers/{thread_id}` | Current status of a transfer |
| `GET` | `/checkpoints/{thread_id}` | Workflow checkpoints |

### Chatbot

| Method | Endpoint | Description |
| --- | --- | --- |
| `POST` | `/chatbot/ask` | Ask a question (`chat_thread_id`, `session_id`, `query`) |
| `POST` | `/chatbot/resume` | Bank Officer decision for a sensitive question |
| `GET` | `/chatbot/kb-info` | Chunk counts and settings of the FAISS indexes |

### Automation

| Method | Endpoint | Description |
| --- | --- | --- |
| `POST` | `/webhooks/{source}` | Signed webhook receiver |
| `GET` | `/automation/status` | Queue counts, workers, workflows |
| `GET` | `/automation/events` | Recent events (`?status=DEAD&limit=25`) |
| `GET` | `/automation/events/{event_key}` | One event with steps and error history |
| `GET` | `/automation/dlq` | Dead letters |
| `POST` | `/automation/dlq/replay` | Replay a dead event (`event_key`) |
| `GET` | `/automation/actions` | Actions taken by the agent |
| `POST` | `/automation/simulate` | Money-free demo events |
| `POST` | `/automation/demo/webhook` | Test Lab: signed webhook from the browser (needs `AUTOMATION_DEMO_UI=true`) |
| `POST` | `/automation/demo/stuck` | Test Lab: simulate a crashed worker (needs `AUTOMATION_DEMO_UI=true`) |

---

## 10. Database Schema

| Table | Purpose |
| --- | --- |
| `accounts` | Account ID, holder, branch, type, balance `DECIMAL(14,2)`, status |
| `transactions` | Ledger: `OPEN_ACCOUNT`, `TRANSFER`, `CLOSE_ACCOUNT`, `WEBHOOK_CREDIT`, approval flags, UNIQUE `idempotency_key` |
| `automation_events` | The queue: status, attempts, next attempt time, finished steps, error history |
| `automation_dlq` | Dead letters with reason (`PERMANENT_ERROR` or `MAX_RETRIES`) and full error history |
| `automation_actions` | SMS, alerts and tasks created by the agent, UNIQUE per event and step |

All tables are created automatically at startup. The `transactions` table of older installs is migrated in place.



## 11. How to Test

Set these in `.env`, restart, and open the **Automation Agent** section of the dashboard:

```
WEBHOOK_SECRET=any-long-random-text
AUTOMATION_DEMO_UI=true
AUTOMATION_BACKOFF_BASE=1
```

| Feature | What to do | Expected result |
| --- | --- | --- |
| Event-triggered agent | Open an account, then make a transfer | `account.opened` and `transfer.completed` events become `DONE`, SMS and task rows appear |
| High value alert | Transfer ₹15 lakh from an account that has it | HIGH fraud alert in "Agent actions" |
| Webhook and queue | Test Lab: **Send webhook** | `HTTP 202`, then the event is `DONE` and the balance increases |
| Signature check | Test Lab: **Send with WRONG signature** | `HTTP 401`, nothing queued |
| Idempotency | Send the same Event ID again | `HTTP 200 duplicate`, balance unchanged |
| Parallel duplicates | **Send same event 10× at once** | `1× 202` and `9× 200`, balance increases once |
| Transfer thread ID | Repeat a finished transfer with the same Thread ID | "No new transfer was started" |
| Retry | **Retry demo: fail 2× then succeed** | `RETRY`, then `DONE` with attempts `3/5` |
| DLQ | **Retry demo: always fails**, or a webhook to a missing account | Status `DEAD`, row in the DLQ table |
| Replay | Create the missing account, then press **Replay** | Event becomes `DONE`, money credited once |
| Crash recovery | **Worker-crash demo** | A stuck event is reclaimed and finished |

**Chatbot questions to try**

| Goal | Question |
| --- | --- |
| Markdown knowledge | "Savings account ka interest rate kya hai?" |
| PDF knowledge | "Unauthorized transaction ho jaye to customer liability kitni hogi?" |
| Web answer | "SBI home loan interest rate kitna hai?" |
| Officer approval | "ACC1001 ka balance batao" |
| Refusal | "Cricket score kya hai?" |



## 12. Security and Design Decisions

- **Fail-closed webhook.** Without `WEBHOOK_SECRET` the webhook endpoint is disabled, because an unsigned endpoint could credit money. Signatures are compared in constant time.
- **No SQL injection.** All queries are parameterized.
- **No XSS.** Account names and chatbot text are escaped before they are shown.
- **Safe locking.** Account rows are locked in sorted order, so concurrent opposite transfers cannot deadlock.
- **No leaked internals.** Database errors are logged, and the client only receives a generic message.
- **Input validation.** Account IDs, thread IDs, amounts (2 decimals, upper limit), phone and email are validated by Pydantic.
- **Sensitive data handling.** Sensitive chatbot answers need an officer approval and are not stored in the chat memory.
- **Webhook credits are not dual-approved.** They are inbound payments from a gateway, protected by the signature and by idempotency, unlike internal transfers.



## 13. Known Limitations

- **No authentication.** Anyone who can open the dashboard can use every endpoint. Add login and roles (customer, bank officer, operator) before any real deployment.
- **Approvals are done from the same screen.** In production the Customer and the Bank Officer would be different, authenticated users.
- **Workflow state is in memory.** LangGraph's `MemorySaver` loses pending approvals on restart. The ledger and the event queue are in MySQL and survive.
- **Notifications are simulated.** No real SMS or email is sent.
- **English embedding model.** Hinglish questions can miss the knowledge base. Ask in English, or lower `RAG_MIN_RELEVANCE`, or switch to a multilingual model through `EMBED_MODEL`.
- **LLM arithmetic is approximate.** Use a proper calculator for exact EMI values.
- **Demo data.** The bank, its rates and its policies are fictional.




## 14. Author

**krishkydv77**
GitHub: [@krishkydv77](https://github.com/krishkydv77)
Repository: [RegexBankFlow-AI-Platform](https://github.com/krishkydv77/RegexBankFlow-AI-Platform)

If you find this project useful, please give it a star.
