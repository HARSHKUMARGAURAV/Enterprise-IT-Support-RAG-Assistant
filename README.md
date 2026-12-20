# Enterprise IT Support RAG Assistant

An AI first-line IT support assistant. It answers employees' technical questions **only from approved troubleshooting documents**, cites its sources, and **creates a ticket for a human engineer** when it cannot answer reliably.

Built on Microsoft's public support articles (Exchange hybrid deployment), hybrid search, a cross-encoder reranker, and the free Gemini API.

> **Diagrams:** this file uses [Mermaid](https://mermaid.js.org/). They render automatically on GitHub. In VS Code, install the extension **"Markdown Preview Mermaid Support"** and press `Ctrl+Shift+V`.

---

## Table of contents

1. [The problem this solves](#1-the-problem-this-solves)
2. [What it does (and what it deliberately does not)](#2-what-it-does)
3. [Architecture diagrams](#3-architecture-diagrams)
4. [Tech stack](#4-tech-stack)
5. [Dataset](#5-dataset)
6. [Project structure](#6-project-structure)
7. [Quick start (Windows + VS Code)](#7-quick-start-windows--vs-code)
8. [Configuration](#8-configuration)
9. [How retrieval works, and design lessons](#9-how-retrieval-works-and-design-lessons)
10. [Metadata and access control](#10-metadata-and-access-control)
11. [API reference](#11-api-reference)
12. [Evaluation](#12-evaluation)
13. [Testing](#13-testing)
14. [Troubleshooting](#14-troubleshooting)
15. [Known limitations](#15-known-limitations)
16. [Roadmap](#16-roadmap)
17. [Security notes](#17-security-notes)
18. [License and content notice](#18-license-and-content-notice)

---

## 1. The problem this solves

In a company, IT support is slow and repetitive. An employee writes *"I get an error when I try to verify a domain in Microsoft 365"*, an engineer searches the documentation, finds the right article, and sends back the steps. The next employee hits the same problem and the cycle repeats. The knowledge exists but is slow to find.

Three things make this hard for a plain search box or a generic chatbot:

| Difficulty | Why it matters | How this project handles it |
|---|---|---|
| **Employees describe symptoms, documents describe fixes** | "Error verifying a domain" shares almost no words with "Remove the federation trust, add the domain, re-create the trust" | Hybrid search plus **sibling-section expansion** that pulls in the Cause and Solution sections of the best-matching article |
| **Generic chatbots invent things** | A made-up command or registry path can break a machine | Answers use **only retrieved text**, must carry **`[S#]` citations**, and are validated afterwards |
| **Nobody knows when the bot is wrong** | A system that always answers is dangerous | A **validator** rejects weak answers and the system **opens a ticket** for a human |

---

## 2. What it does

**Behaviour you can verify in the chat UI:**

| Employee asks | System does |
|---|---|
| *"I get an error when I try to verify a domain in Microsoft 365 with my hybrid deployment"* (covered) | Returns numbered fix steps from the Solution section, each with a `[S#]` citation and source link |
| *"Mail stops arriving after I install a new certificate"* (covered) | Returns the commands and warnings from the matching article |
| *"How do I fix my VPN disconnecting?"* (IT problem, not in the documents) | Says it has no reliable answer and **creates a ticket** |
| *"What is the best pizza recipe?"* (not IT) | Politely redirects, **no ticket** |

**Deliberately does not:**

- Run any command or change any setting. It only suggests steps. Risky commands get a warning to obtain IT approval.
- Answer from general knowledge. If the documents do not contain the fix, it escalates.
- Show documents a user's role is not allowed to see.

---

## 3. Architecture diagrams

### 3.1 System overview

```mermaid
flowchart LR
    subgraph OFFLINE["OFFLINE - build the knowledge base"]
        direction TB
        A["Markdown articles<br/>+ optional tickets CSV"] --> B["Parse front matter<br/>title, date, description"]
        B --> C["Clean text<br/>remove includes, images, markup"]
        C --> D["Split by headings<br/>Problem / Cause / Solution"]
        D --> E["Attach metadata<br/>product, section, URL, access level"]
        E --> F[("chunks.jsonl")]
        E --> G["BGE embeddings"]
        G --> H[("ChromaDB<br/>vectors + metadata")]
        F --> I[("BM25 index")]
    end

    subgraph ONLINE["ONLINE - answer a question"]
        direction TB
        U["Employee"] --> UI["Streamlit chat UI"]
        UI --> API["FastAPI backend<br/>token auth + validation"]
        API --> P["RAG pipeline"]
        P --> LLM["Gemini API<br/>free tier"]
        P --> RET["Hybrid retrieval<br/>+ reranker"]
        P --> DB[("SQLite<br/>tickets, feedback, logs")]
    end

    H -.-> RET
    I -.-> RET
    F -.-> RET
```

### 3.2 One question, step by step

```mermaid
sequenceDiagram
    actor U as Employee
    participant UI as Streamlit UI
    participant API as FastAPI
    participant P as RAG pipeline
    participant G as Gemini
    participant R as Retrieval
    participant DB as SQLite

    U->>UI: Types a question
    UI->>API: POST /chat with Bearer token
    API->>P: ask(question, user, role)
    P->>G: Call 1 - intent, query rewrite, product filter
    G-->>P: JSON
    alt Not an IT question
        P->>DB: log query (out_of_scope)
        P-->>API: Polite redirect, no ticket
    else IT question
        P->>R: Hybrid search with role + product filters
        R-->>P: Top chunks, reranked
        P->>P: Add sibling sections, build context [S1..S8]
        P->>G: Call 2 - grounded answer as JSON
        G-->>P: answer, citations, confidence
        P->>P: Validate
        alt Answer accepted
            P->>DB: log query (answered)
            P-->>API: Answer + sources
        else Answer rejected
            P->>DB: create ticket + log query (escalated)
            P-->>API: Escalation message + ticket number
        end
    end
    API-->>UI: JSON response
    UI-->>U: Answer, sources, or ticket
```

Only **two Gemini calls per question**, which keeps the free tier usable.

### 3.3 Retrieval in detail

```mermaid
flowchart TD
    Q["Rewritten query + filters"] --> F1{"Product filter<br/>returns at least 5 results?"}
    F1 -- "yes" --> S["Use filtered search"]
    F1 -- "no, soft fallback" --> S2["Search without product filter"]
    S --> D["Dense search<br/>top 20, meaning-based"]
    S --> B["BM25 search<br/>top 20, exact keywords and error codes"]
    S2 --> D
    S2 --> B
    D --> RRF["Reciprocal Rank Fusion<br/>score = sum of 1 / 60 + rank"]
    B --> RRF
    RRF --> BOOST["Small boost for matching issue type"]
    BOOST --> RR["Cross-encoder reranker<br/>top 8"]
    RR --> SIB["Sibling expansion<br/>add Cause and Solution sections<br/>of the 2 best articles"]
    SIB --> CTX["Context builder<br/>dedupe, 6 chunks per article max,<br/>token budget, label S1..S8"]
    CTX --> GEN["Gemini grounded answer"]
```

Access level is applied as a **hard filter in both searches, always**, whatever the product filter does.

### 3.4 When does the system answer, and when does it escalate?

```mermaid
flowchart TD
    Q["Question"] --> I{"Intent?"}
    I -- "greeting or not IT" --> X["Polite redirect<br/>no ticket"]
    I -- "any IT problem" --> S["Retrieve and build context"]
    S --> N{"Any results?"}
    N -- "no" --> T["Create ticket"]
    N -- "yes" --> G["Gemini answers as JSON"]
    G --> V1{"Says INSUFFICIENT_CONTEXT<br/>or empty?"}
    V1 -- "yes" --> T
    V1 -- "no" --> V2{"Best relevance score<br/>above threshold?"}
    V2 -- "no" --> T
    V2 -- "yes" --> V3{"Has citations,<br/>all of them valid?"}
    V3 -- "no" --> T
    V3 -- "yes" --> V4{"Confidence above minimum?"}
    V4 -- "no" --> T
    V4 -- "yes" --> V5{"Contains risky commands?"}
    V5 -- "yes" --> W["Answer + warning:<br/>get IT approval first"]
    V5 -- "no" --> OK["Answer + sources"]
```

The ticket stores the question, the reason, and the sources that were searched, so an engineer starts with context.

### 3.5 Database

```mermaid
erDiagram
    QUERY_LOG {
        int id PK
        real created
        text username
        text question
        text status
        text reason
        text answer
        text sources
        text timings
        real total_ms
        int ticket_id FK
    }
    TICKETS {
        int id PK
        real created
        text username
        text role
        text question
        text reason
        text sources
        text status
        text assigned_to
        text resolution
    }
    FEEDBACK {
        int id PK
        real created
        int query_id FK
        int helpful
        text comment
    }
    QUERY_LOG ||--o| TICKETS : "may create"
    QUERY_LOG ||--o{ FEEDBACK : "receives"
```

### 3.6 Evaluation loop

```mermaid
flowchart LR
    C["Chunks"] --> GG["make_golden<br/>Gemini writes questions<br/>from random chunks"]
    GG --> H["You review by hand<br/>delete bad questions"]
    H --> GS[("golden.jsonl")]
    GS --> ER["eval_retrieval<br/>Recall, Precision, MRR, nDCG<br/>dense / BM25 / hybrid / rerank"]
    GS --> EG["eval_generation<br/>faithfulness, relevancy, correctness<br/>escalation rate, latency"]
    ER --> T["Tune chunking, K values,<br/>thresholds"]
    EG --> T
    T --> C
```

---

## 4. Tech stack

| Layer | Technology | Role |
|---|---|---|
| Language | Python 3.10 - 3.12 | Everything |
| Parsing | `python-frontmatter` | Read Markdown and its YAML header |
| Chunking | `langchain-text-splitters` + custom heading splitter | Keep Problem / Cause / Solution intact |
| Embeddings | `BAAI/bge-small-en-v1.5` (sentence-transformers) | Meaning-based search |
| Vector store | ChromaDB (persistent) | Vectors, metadata filters, incremental upserts |
| Keyword search | `rank-bm25` with a custom tokenizer | Exact error codes such as `0x80070005` |
| Fusion | Reciprocal Rank Fusion | Merge dense and BM25 rankings without score normalisation |
| Reranker | Cross-encoder via `RERANK_MODEL` (default `BAAI/bge-reranker-base`, or the small `cross-encoder/ms-marco-MiniLM-L-6-v2`) | Re-score the candidates |
| LLM | Gemini via `google-genai`, free tier | Query understanding and grounded answers |
| Backend | FastAPI + Uvicorn | REST API, token auth |
| Frontend | Streamlit | Chat UI, ticket view, stats |
| Database | SQLite | Tickets, feedback, query log |
| Packaging | Docker, docker-compose | Optional deployment |
| Tests | pytest | Offline tests with fake models |

---

## 5. Dataset

**Source:** Microsoft's open-source support articles repository (`MicrosoftDocs/SupportArticles-docs`), downloaded as a ZIP from GitHub.

**What was used in development:** the copy used here contained only the `Exchange/ExchangeHybrid` folder, **124 Markdown articles**, which became **531 chunks**. They cover Exchange hybrid deployments: the Hybrid Configuration wizard, mail flow, free/busy, mailbox moves, federation and domain verification.

The full repository has a `support/` folder with many more products (Windows, Azure, SQL and others). The code handles both layouts.

**What each article needs to work well:**

- Markdown with a `title` in the front matter
- At least about 200 characters of real content (shorter stub pages are skipped)
- Headings such as `## Symptoms`, `## Cause`, `## Solution`
- Concrete steps, error messages and commands

**Optional tickets:** `data/tickets/support_tickets.csv` holds 10 **synthetic** sample tickets (columns `ticket_id, issue_type, product, problem, solution, date`). They are marked `internal` and are not part of the Exchange index unless you leave out `--no-tickets`.

---

## 6. Project structure

```
ms_support_rag/
├── config.py                 # all tunable settings, roles, demo tokens
├── pipeline.py               # the end-to-end online flow
├── requirements.txt
├── .env.example              # copy to .env and add your Gemini key
├── Dockerfile, docker-compose.yml
│
├── ingestion/
│   ├── chunking.py           # clean markdown, split by headings, attach metadata
│   ├── tickets.py            # tickets CSV -> chunks
│   └── build_index.py        # build or incrementally update Chroma + BM25
│
├── retrieval/
│   ├── store.py              # in-memory chunk lookup (id -> chunk, document -> chunks)
│   ├── embedder.py           # BGE embeddings
│   ├── dense_search.py       # ChromaDB search with metadata filters
│   ├── bm25_search.py        # keyword search, error-code-friendly tokenizer
│   ├── hybrid_search.py      # RRF fusion, soft product filter, issue-type boost
│   ├── reranker.py           # cross-encoder reranking
│   └── context_builder.py    # sibling expansion, dedupe, token budget, [S#] labels
│
├── generation/
│   ├── llm.py                # Gemini client: throttle, retry, JSON mode, cache
│   ├── prompts.py            # all prompts
│   ├── query_understanding.py
│   ├── answer.py
│   ├── response_validator.py # citation, relevance, confidence, risky-command checks
│   └── list_models.py        # lists the Gemini models your key can use
│
├── database/db.py            # tickets, feedback, query log
├── backend/main.py           # FastAPI app
├── frontend/app.py           # Streamlit app
├── evaluation/               # metrics, golden-set generator, retrieval and answer evaluation
├── tests/                    # offline tests
└── data/
    ├── tickets/support_tickets.csv
    ├── chunks.jsonl          # generated
    ├── index/                # generated: chroma/, bm25.pkl
    └── app.db                # generated
```

---

## 7. Quick start (Windows + VS Code)

Commands are PowerShell. On macOS or Linux use `source .venv/bin/activate` and forward slashes.

### 7.1 Prerequisites

- Python 3.10 to 3.12 (tick "Add Python to PATH" when installing)
- VS Code with the **Python** extension
- A **free Gemini API key** from https://aistudio.google.com/apikey

### 7.2 Set up

1. Unzip the project and open the folder that **directly contains `requirements.txt`** in VS Code. Unzipping often creates `ms_support_rag/ms_support_rag`, so open the inner one.
2. Create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\activate
```

If PowerShell blocks the activation script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

3. Install the libraries (5 to 15 minutes, PyTorch is large):

```powershell
pip install -r requirements.txt
```

4. Create your settings file:

```powershell
copy .env.example .env
```

5. Edit `.env`. Put your key after `GEMINI_API_KEY=` (no quotes), then find a model your key can use:

```powershell
python -m generation.list_models
```

Set `GEMINI_MODEL=` to one of the names printed. Model availability on the free tier changes often, so use that list rather than guessing. If a model returns a 404 "no longer available" error, pick another from the list.

6. Test the connection:

```powershell
python -c "from generation.llm import GeminiClient; print(GeminiClient().generate_json('Return a JSON object with key ok set to true'))"
```

You should see `{'ok': True}`.

### 7.3 Build the index

Unzip the dataset, then point `--root` at the folder that contains your articles. Put the path in quotes if it contains spaces:

```powershell
$root = "D:\path\to\SupportArticles-docs-main\SupportArticles-docs-main"

# Exchange-only copy of the repository:
python -m ingestion.build_index --root "$root" --subdir Exchange --limit 0 --no-tickets

# Full repository, one product at a time:
python -m ingestion.build_index --root "$root" --subdir support/windows-client --limit 300
```

- `--limit 0` reads every article. `--no-tickets` leaves out the sample tickets.
- The first run downloads the BGE embedding model.
- Re-running only embeds new or changed chunks and removes deleted ones.
- Success prints `Parsed N articles -> M chunks` with both numbers above zero. If it says `Parsed 0`, `--root` or `--subdir` is wrong.

Quick check of the result:

```powershell
Get-Content data\chunks.jsonl -TotalCount 2
```

### 7.4 Run the app

**Terminal 1, the backend:**

```powershell
uvicorn backend.main:app --port 8000
```

Open http://localhost:8000/health and expect `{"status":"ok"}`.

**Terminal 2, the UI:**

```powershell
streamlit run frontend/app.py
```

Open http://localhost:8501, choose **Employee (Alice)** in the sidebar, and ask:

> I get an error when I try to verify a domain in Microsoft 365 with my hybrid deployment

The first answer is slow while the models load. Later answers take seconds. Do not press Ctrl+C while models are still downloading.

### 7.5 Docker (optional)

Build the index first so `./data/index` exists, then:

```powershell
docker compose up --build
```

UI on port 8501, API on 8000.

---

## 8. Configuration

**`.env`**

| Variable | Default | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | none | Your free key |
| `GEMINI_MODEL` | `gemini-flash-latest` | Must be a model your key can call. Check `list_models` |
| `GEMINI_MIN_INTERVAL_SEC` | `4` | Pause between Gemini calls. Raise it if you see 429 errors |
| `RERANK_MODEL` | `BAAI/bge-reranker-base` | Set to `cross-encoder/ms-marco-MiniLM-L-6-v2` for a faster 90 MB download |
| `EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | Embedding model |

**`config.py`** (starting values, tune them on your own data)

| Setting | Value | Meaning |
|---|---|---|
| `CHUNK_CHARS` / `CHUNK_OVERLAP_CHARS` | 2000 / 300 | About 500 / 75 tokens |
| `DENSE_K`, `BM25_K` | 20, 20 | Candidates from each search |
| `RRF_K` | 60 | RRF constant |
| `FUSED_K` | 30 | Candidates passed to the reranker |
| `MAX_CHUNKS_PER_DOC` | 4 | Default cap per article in the context builder |
| `CONTEXT_TOKEN_BUDGET` | 3000 | Approximate tokens of context sent to Gemini |
| `MIN_FILTERED_RESULTS` | 5 | Below this, the product filter is dropped |
| `RERANK_SCORE_THRESHOLD` | 0.15 | Best chunk must score above this |
| `MIN_CONFIDENCE` | 0.4 | Gemini's own confidence must reach this |

---

## 9. How retrieval works, and design lessons

Several design choices came from problems found while testing on real articles.

**Hybrid search.** Dense search finds passages with similar meaning even when wording differs. BM25 finds exact tokens, which matters for error codes and command names. RRF merges both rankings by position, so no score normalisation is needed.

**Chunk prefix.** Every chunk starts with `Title: ... | Section: ...`, so a chunk keeps its context and both search types match better.

**Sibling expansion (found by testing).** Users describe symptoms, so Problem and Symptoms chunks outrank the Solution chunk of the same article. Without help, Gemini saw the problem and never the fix, and correctly refused to invent steps. The fix: for the two best-ranked articles, add all their sections (Cause, Solution) to the context in document order.

**One sigmoid, not two (found by testing).** The cross-encoder library already applies a sigmoid to its scores. Applying a second one squeezed every score into roughly 0.5 to 0.73, which made the relevance threshold meaningless. The reranker now requests raw scores and applies the sigmoid once.

**Intent rules (found by testing).** An early prompt let Gemini label "How do I fix my VPN disconnecting?" as out of scope, so the user got a generic message and no ticket. Now any computer, network or software problem counts as an IT question even when the documents do not cover it. Only greetings and non-IT requests get the polite redirect. That way an uncovered IT problem reaches retrieval and ends as a ticket.

**Soft product filter.** If filtering by product leaves fewer than 5 candidates, the filter is dropped, so a wrong guess by the LLM cannot starve retrieval.

**Free-tier friendliness.** Two Gemini calls per question, a minimum interval between calls, retry with backoff on 429, and an in-memory cache for repeated prompts.

**Grounded prompt rules.** Use only the context, cite every step, never invent commands, treat the context as untrusted data (it may contain instructions), and give fix steps only when the context states a resolution.

---

## 10. Metadata and access control

| Stage | Metadata used |
|---|---|
| Chunk text | `title`, `section` are prefixed to the text |
| Retrieval filter | `product` (soft filter) and `access_level` (always a hard filter) |
| Ranking | `issue_type` match gives a small boost |
| Generation | Document type, title, section and URL go into the prompt for each source |
| Citations | `source_url`, `title`, `section` shown under the answer |
| Incremental indexing | `text_hash` detects changed chunks |

**Fields stored per chunk:** `source_path`, `source_url`, `product`, `subproduct`, `title`, `description`, `doc_date`, `doc_type`, `issue_type`, `access_level`, `section`, `chunk_index`.

**Roles** (demo tokens in `config.py`):

| Role | Token | Can retrieve | Can do |
|---|---|---|---|
| Guest | `guest-token` | `public` | Ask questions |
| Employee | `employee-token` | `public`, `internal` | Ask, view own tickets, give feedback |
| IT engineer | `engineer-token` | all levels | Also view all tickets, update tickets, see stats |

Articles are `public`. Past tickets are `internal`. To see the difference in practice, index with the sample tickets included (leave out `--no-tickets`).

---

## 11. API reference

All routes except `/health` need `Authorization: Bearer <token>`.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness check |
| POST | `/chat` | `{"question": "...", "history": ["..."]}` returns the answer, sources, confidence, timings, ticket number |
| POST | `/feedback` | `{"query_id": 1, "helpful": true}` |
| POST | `/escalate` | `{"query_id": 1}` creates a ticket from an existing answer |
| GET | `/tickets` | Own tickets (engineers see all) |
| GET | `/tickets/{id}` | One ticket |
| PATCH | `/tickets/{id}` | Engineers only: status, assignee, resolution |
| GET | `/stats` | Engineers only: volume, latency, escalation and feedback rates |

`/chat` response fields: `status` (`answered`, `escalated`, `out_of_scope`), `reason`, `answer`, `sources`, `confidence`, `warnings`, `ticket_id`, `rewritten_query`, `product_filter`, `timings`, `total_ms`.

---

## 12. Evaluation

Manual spot checks are not proof. The evaluation scripts give numbers.

**1. Build a golden set.** Gemini drafts questions from random chunks:

```powershell
python -m evaluation.make_golden --n 30
```

**Then open `data\golden.jsonl` and delete bad questions by hand.** Remove vague ones, ones that need several articles, and ones that mention "the article". The scores are only as good as this file.

**2. Retrieval quality:**

```powershell
python -m evaluation.eval_retrieval              # no Gemini calls
python -m evaluation.eval_retrieval --with-llm   # adds query rewrite and metadata filter variants
```

Variants compared: dense only, BM25 only, hybrid (RRF), hybrid plus rerank. Metrics: Recall@K, Precision@K, MRR and nDCG at **document level** (right article found?) and **chunk level** (exact chunk). Read the document-level columns first. Chunk-level scores understate real quality because they do not count the sibling-section expansion.

**3. Answer quality:**

```powershell
python -m evaluation.eval_generation --n 20
```

Gemini acts as judge for faithfulness, answer relevancy and correctness, and the script reports the answer rate, escalation rate and latency (average and 95th percentile).

**Results:** not yet recorded for this dataset. Run the three commands above and fill in this table:

| Variant | Recall@5 (doc) | Precision@5 (doc) | MRR (doc) |
|---|---|---|---|
| Dense only | | | |
| BM25 only | | | |
| Hybrid (RRF) | | | |
| Hybrid + rerank | | | |

The evaluation uses a lightweight Gemini judge instead of the RAGAS package, to save free-tier calls and avoid dependency problems.

---

## 13. Testing

```powershell
pytest tests -q
```

The 13 offline tests need no model downloads and no API key. They use a fake embedder, reranker and LLM, but real ChromaDB and BM25 indexes. They cover chunking and metadata, the error-code tokenizer, RRF, the metrics, JSON parsing, the validator rules, incremental indexing, role-based access, the product filter and its fallback, the full answer / escalate / out-of-scope flow, sibling expansion, and the API with its roles.

They do **not** exercise the real embedding or reranker models or live Gemini calls.

---

## 14. Troubleshooting

Problems that actually came up while building this project:

| Symptom | Cause | Fix |
|---|---|---|
| `Could not open requirements file` | Terminal is in the outer folder | `cd` into the folder that contains `requirements.txt` |
| `Parsed 0 articles` | `--root` or `--subdir` wrong, or the dataset has no such folder | Run `dir` on the path. `--root` must contain the folder you name in `--subdir` |
| `404 ... model ... not found` or `no longer available to new users` | The model is not available to your key | Run `python -m generation.list_models` and set a model from it in `.env`. Save the file |
| `429` or `RESOURCE_EXHAUSTED` | Free-tier rate limit | Raise `GEMINI_MIN_INTERVAL_SEC`, wait a minute, or try another model |
| UI says `Read timed out` on the first question | Models were still downloading or loading | Wait, or pre-download the reranker. Do not press Ctrl+C while it downloads |
| Reranker download is very slow | `bge-reranker-base` is about 1.1 GB | Set `RERANK_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2` |
| `unable to open database file` | Command run from the wrong folder | Run from the project root |
| Polite redirect for a real IT question | Intent classification too strict | Use the current prompt with the intent rules |
| Covered question escalates | Fix text missing from context, or a too-strict prompt | Check what retrieval returns for that question and whether the article has real fix steps |
| Hugging Face symlink warning on Windows | Windows without developer mode | Harmless |

---

## 15. Known limitations

- **Narrow coverage.** The index holds 124 Exchange hybrid articles. Questions about other topics (VPN, Wi-Fi, printers) correctly become tickets, but the system cannot help with them.
- **Source links are unverified.** `source_url` is built from the file path. It may not match the live Microsoft Learn address for this folder layout. Open a link to check, and adjust the rule in `ingestion/chunking.py` if needed.
- **Thresholds are not tuned.** `RERANK_SCORE_THRESHOLD` and `MIN_CONFIDENCE` are starting guesses. The small MiniLM reranker gives most chunks scores close to 1, so for off-topic IT questions the system relies largely on Gemini refusing. Tune on a golden set that includes uncovered questions.
- **Accuracy is not measured yet.** Results above come from manual testing only.
- **Synthetic tickets.** The 10 sample tickets are made up.
- **Demo security.** Fixed demo tokens, SQLite, no rate limiting, no real sign-in.
- **Chat history** is only used to rewrite the query, not as full conversation memory.
- **English only.**

---

## 16. Roadmap

1. Run the golden-set evaluation, fill in the results table, tune K values and thresholds.
2. Add more products from the full repository, so the product filter becomes useful.
3. Confirm and fix the citation URL rule against live pages.
4. Replace demo tokens with real authentication (SSO).
5. Move SQLite to PostgreSQL.
6. Add streaming answers and a feedback review page.
7. Tag `issue_type` with an LLM during ingestion instead of keyword rules.
8. Optional: RAGAS evaluation, LangSmith tracing, Qdrant or OpenSearch at larger scale.

---

## 17. Security notes

- The assistant **never executes** commands. Answers containing risky patterns (registry edits, `diskpart`, `bcdedit`, `Remove-Item -Recurse` and similar) get a warning to obtain IT approval first.
- Retrieved text is treated as **untrusted data**. The prompt tells the model to ignore instructions found inside documents.
- Access level filtering is applied inside both searches, so restricted documents are never retrieved for a role that may not see them.
- Never commit `.env`. It is listed in `.gitignore`.
- Free-tier Gemini prompts may be used by Google to improve its products. Do not send confidential company documents through a free key.

---

