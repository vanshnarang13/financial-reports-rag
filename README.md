# Financial Reports RAG: a multimodal Q&A chatbot over annual reports

Ask questions about 14 financial reports (about 4,700 pages: text PDFs, scanned pages, charts and tables). Every answer cites the source file and page, and the backend checks every figure against the sources before showing it.

| | |
|---|---|
| **Live chatbot (Vercel)** | **https://financial-reports-rag.vercel.app** |
| **Demo video (Loom)** | https://www.loom.com/share/2ab3543e3e4b4a5bbefcd36a0d5a4d32 |
| Query API (FastAPI on Render) | https://financial-reports-rag-api.onrender.com (`/health`) |

> **First request after idle:** the API runs on Render's free tier, which sleeps after about 15 minutes of inactivity. The first question after a quiet period can take about a minute while it wakes. Later questions take 5-8 s. Opening `/health` first wakes it up.

---

## Contents
1. [Answers to the 4 sample questions](#1-answers-to-the-4-sample-questions)
2. [Architecture](#2-architecture)
3. [Approach and strategies](#3-approach-and-strategies)
4. [Evaluation](#4-evaluation)
5. [Challenges and decisions](#5-challenges-and-decisions)
6. [Setup: run locally](#6-setup-run-locally)
7. [Deployment](#7-deployment)
8. [Repository layout](#8-repository-layout)
9. [Limitations and next steps](#9-limitations-and-next-steps)
10. [AI usage declaration](#10-ai-usage-declaration)

---

## 1. Answers to the 4 sample questions

The provided dataset contains **real companies**: Adani Green Energy (AGEL) annual reports FY18-FY25 plus the Q4 FY25 results, ReNew Energy Global FY22-FY24, and Waaree Energies FY23-FY24. It does not contain the fictional *Innovate Inc.*, *Global Corp*, *Company X* or *report_xyz.pdf*.

So each sample question was answered twice:
- **(a) Literal question:** the system must refuse rather than make something up.
- **(b) Real-data equivalent:** a question that tests the same capability on the actual documents.

All answers below come from the **live deployment** (`eval/ask.mjs` against the Render API). Every figure was checked by the output guard (`unverified = []`).

### Q1. Net income from a text-based PDF
**(a)** *"What was the Net Income for 'Innovate Inc.' in their 2023 annual report?"*
> I couldn't find that in the indexed documents. I can only answer questions about the financial reports I have: Adani Green Energy (FY18-FY25 annual reports and the Q4 FY25 results), ReNew Energy Global (FY22-FY24) and Waaree Energies (FY23-FY24).

The router identified an unknown company, so no retrieval ran and no number was invented.

**(b)** *"What was the net income of Adani Green Energy in its FY24 annual report?"*
> Net income (profit for the year) was **₹1,260 crore** on a consolidated basis. The standalone figure was **(₹546) crore**.

| Source | Page | Type |
|---|---|---|
| `agel_FY24.pdf`: Consolidated Statement of Profit and Loss | **p.417** | text (table) |
| `agel_FY24.pdf`: Standalone Statement of Profit and Loss | p.293 | text (table) |

### Q2. Total liabilities from a scanned balance sheet (OCR)
**(a)** *"List the 'Total Liabilities' from the scanned balance sheet of 'Global Corp'."* Same refusal as Q1(a).

**(b)** *"List the total liabilities from the scanned balance sheet in Adani Green's Q4 FY25 results."*

`agel_Q4-FY25.pdf` has 35 image-only pages. They carry only a garbled scanner text layer, so they were OCR'd with a vision model at ingestion time.
> Total liabilities on the scanned consolidated balance sheet were **₹88,825 crore** as at 31 March 2025, compared with **₹71,090 crore** as at 31 March 2024.

| Source | Page | Type |
|---|---|---|
| `agel_Q4-FY25.pdf`: Consolidated Balance Sheet (scanned) | **p.22** | **ocr** |

### Q3. Operating cash flow compared across documents
**(a)** *"Compare the 'Cash Flow from Operating Activities' for Company X in Q2 and Q3 of 2023."* Same refusal as Q1(a).

**(b)** *"Compare Adani Green's cash flow from operating activities in FY23 and FY24."*

The router split this into **one search per year**, and each year is answered from **its own report**.

| Basis | FY23 | FY24 | Change |
|---|---:|---:|---:|
| Consolidated: net cash from operating activities | ₹7,265 crore | ₹7,713 crore | **+₹448 crore** |
| Standalone | ₹5,003 crore (inflow) | ₹2,482 crore *used* (outflow) | -₹7,485 crore |

| Source | Page | Type |
|---|---|---|
| `agel_FY23.pdf`: Consolidated Cash Flow Statement | **p.410** | text (table) |
| `agel_FY24.pdf`: Consolidated Cash Flow Statement | **p.420** | text (table) |
| `agel_FY23.pdf` / `agel_FY24.pdf`: Standalone Cash Flow | p.273 / p.295 | text (table) |

12 figures were checked, including the derived +₹448 crore.

### Q4. Metadata question
**(a)** *"What company is the document report_xyz.pdf about?"*
> I couldn't find this in the indexed documents. The indexed documents cover Adani Green Energy Limited, ReNew Energy Global PLC, and Waaree Energies Limited, but there is no document named **report_xyz.pdf**.

**(b)** *"What company is the document waree_FY24.pdf about?"*
> **waree_FY24.pdf** is about **Waaree Energies Limited**.

The router detected the file name and set a `file` filter. The answer comes from the document-summary chunk and the cover pages (`waree_FY24.pdf` **p.1**, p.2).

### Bonus: conversation memory
Ask *"What was Adani Green's net profit in FY24?"* and then *"And how did that compare with FY23?"*. The router rewrites the follow-up as *"How did Adani Green Energy's consolidated net profit in FY24 compare with FY23?"*.

Answer: up from ₹973 crore to ₹1,260 crore (+₹287 crore), citing `agel_FY23.pdf` p.407 and `agel_FY24.pdf` p.417.

---

## 2. Architecture

```
            ONE-TIME LOCAL INGESTION (Python, ingest/)                     QUERY TIME
┌──────────────────────────────────────────────────────────┐   ┌────────────────────────────────────────┐
│ loader     magic-byte file type + sha256 (idempotent)    │   │  Browser ── Next.js chat UI (Vercel)   │
│ classify   per PAGE: text / scanned / mixed / blank      │   │        │  POST /api/chat (SSE stream)  │
│ extract    PyMuPDF text, layout, headings, units         │   │        ▼                               │
│ tables     find_tables → grid + Markdown + statement tag │   │  FastAPI backend (Render, Python)      │
│ ocr        GPT vision → Markdown (Tesseract fallback)    │   │   1 validate + rate limit              │
│ visual     charts/infographics → description + facts    │   │   2 injection guard  (Guardrails AI)   │
│ chunk      parent-child, table-aware, section-aware      │   │   3 moderation + query router (LLM)    │
│ describe   GPT/template table descriptions (verified)   │   │   4 hybrid search per sub-query        │
│ embed      text-embedding-3-small (cached)               │   │   5 parent expansion + diversity cap   │
│ store      one transaction per doc, COPY bulk load  ─────┼──►│   6 relevance gate                     │
└──────────────────────────────────────────────────────────┘   │   7 grounded generation (streamed)     │
                         Supabase Postgres                     │   8 output guard: citations + numbers  │
               pgvector HNSW + full-text (GIN) + RRF  ◄────────┤      (Guardrails AI)                   │
               documents · pages · parents · chunks            └────────────────────────────────────────┘
               Storage: source PDFs + page renders
```

| Layer | Choice |
|---|---|
| Ingestion | Python 3.12, PyMuPDF, OpenAI vision (`gpt-5.4-mini`), Tesseract fallback |
| Embeddings | OpenAI `text-embedding-3-small` (1536-d), same model at ingest and query time |
| Vector store | Supabase Postgres + pgvector (HNSW) + Postgres full-text search, fused in one SQL function |
| LLM | OpenAI `gpt-5.4-mini` (router and answers, reasoning effort `none`) |
| Query API | Python FastAPI, streamed in the Vercel AI SDK UI-message protocol |
| Guardrails | Guardrails AI custom validators + OpenAI moderation |
| UI | Next.js 16 + Vercel AI SDK `useChat`, deployed on Vercel |
| Evaluation | RAGAS (test-set generation + ID-based context precision/recall), hit@k, MRR |

No LangChain or LlamaIndex: the pipeline is plain code, as the brief suggested.

---

## 3. Approach and strategies

### 3.1 Telling document types apart, per page
The brief asks to tell text PDFs apart from scanned ones. Real reports mix both inside one file, so classification is done per page, not per file (`ingest/classify.py`).

| Page kind | Rule | Handling |
|---|---|---|
| `text` | Enough visible characters | Direct text extraction (PyMuPDF), reading order, headings |
| `scanned` | A full-page image with an *invisible* scanner OCR layer (render mode 3), or < 200 chars on an image-dominated page | Vision OCR of the page render |
| `mixed` | Text plus large charts or infographics | Text is extracted, and each informative image is OCR'd and described separately |
| `blank` | No content | Skipped |
| PNG / JPEG files | File type from magic bytes, not the extension | Vision OCR, same path as scanned pages |

Result across the 4,718 pages:
- 4,311 text, 265 mixed, 123 scanned, 19 blank.
- 0 failed files.
- 35 of the scanned pages are the audited results in `agel_Q4-FY25.pdf`. Their scanner text layer was garbled ("ADAN! GRESN ENERGY"), and the classifier caught this.

### 3.2 OCR choice: a vision LLM first, Tesseract as fallback
I benchmarked OCR engines on the scanned results page (`agel_Q4-FY25.pdf` p.21):

| Engine | Time | Result |
|---|---|---|
| Tesseract 5 | fast | 8 wrong values in 6 rows ("1,993" read as "1.893", "(9)" read as "@"), all 7 columns lost, confidence 0.64 |
| gpt-4.1-mini (vision) | 60 s | 2 wrong digits |
| gpt-5.4-mini (vision) | 15 s | All values right, checked by the row arithmetic 2,666 + 385 + 22 + 214 - 9 = 3,278 |

So OCR uses gpt-5.4-mini vision. One call returns:
- verbatim Markdown with tables kept intact
- page title, unit, periods and entities
- a short description
- an `is_informative` flag.

**Tesseract** is the offline fallback when a vision call fails. Mistakes in financial OCR are expensive, so accuracy matters more than cost here.

Cost controls:
- Embedded images are deduplicated by hash (180 of 428 were repeats).
- A cheap low-detail pre-check skips photos and logos (192 skipped).
- Results are cached on disk, so re-runs cost nothing.

### 3.3 Tables: structure, units and statement type
Financial answers sit in tables. A plain text dump of a table loses the columns, and the unit ("₹ in crore") appears only once, in the header. `ingest/tables.py` and `ingest/textnorm.py` handle this:
- **Gated table detection.** `find_tables()` with the ruled-lines strategy runs only on pages with drawings or dense numbers, which avoids its cost of about 0.2 s/page.
- **Statements merged across pages.** A statement that continues onto the next page is merged into one table (234 merges).
- **Units parsed per page and table.** This matters because units change by company and year:
  - AGEL FY18-20 report in ₹ lakh; FY21 onward in ₹ crore.
  - Waaree reports in ₹ million; ReNew in INR and USD million.
  - Getting this wrong is a 100× error.
- **Each table is tagged** with its statement type (balance sheet, P&L, cash flow), consolidated or standalone, and a caption built from the page title and nearest heading.
- **Fonts fixed.** Font artefacts that render ₹ as `` ` ``/`C`/`H` are repaired.

Result: 3,684 tables, and 209 financial-statement tables tagged by type and scope.

### 3.4 Chunking: parent-child, table-aware and section-aware
Plain fixed-size chunks cut tables in half and separate numbers from their headers. I used parent-child chunking (`ingest/chunk.py`), where small children are searched and their parent is sent to the LLM.

| Parent (sent to the LLM) | Children (embedded and searched) |
|---|---|
| Section: heading-bounded, up to 1,800 tokens | `text`: about 300 tokens with 40-token overlap |
| Table: the whole table | `table_rows`: groups of 12 rows with the caption, unit and column headers repeated, plus `table_description` |
| Image: an informative chart or scan | `image_description`, `image_ocr` |
| Document | `doc_summary`, used for metadata questions |

Every child starts with a context header, for example `Adani Green Energy (agel) · FY24 annual_report · agel_FY24.pdf p.417 · Financial Statements › Consolidated Statement of Profit and Loss`. A chunk is meaningful on its own, and keyword search can match company, year and file name.

**How tables are embedded (decided by an experiment).** I compared 6 table representations on 60 tables and 8 questions:

| Representation | MRR |
|---|---|
| The raw table as one chunk | 0.29 (worst) |
| Row groups + a GPT description | 0.71 (best) |

So each table gets row-group children plus a description:
- **GPT descriptions** for the 1,162 statement and large numeric tables. A description contains a summary, key facts and analyst synonyms such as "PAT" and "net income".
- **Every number in a GPT key fact is checked against the table grid**, and unverified facts are dropped.
- The other tables get a free template description.
- The LLM always answers from the original table. A description is labelled "AI-generated summary" in the context.

Index totals:
- **19,283 chunks** over 9,656 parents, of which 566 have `document_type = 'ocr'`.
- Supabase size: 373 MB of the 500 MB free tier.

### 3.5 Metadata stored and used
The table below lists the metadata each chunk carries (on the row or through its parent and document), and what uses it.

| Field | Purpose |
|---|---|
| `source_document` (file name), `page_start/page_end` | Citations and "Open p.N" links in the UI |
| `document_type` (`text` / `ocr`) | OCR badge in the UI, and the LLM is told when a source was OCR'd |
| `company_slug`, `fiscal_year`, `period`, `doc_kind` | Retrieval filters, set by the router |
| `statement_type`, `is_consolidated`, `unit`, `section`, `content_type` | Filters, context headers and units in answers |

### 3.6 Retrieval: router, then hybrid search, then parent expansion
1. **Query router.** One structured-output LLM call (`backend/app/rag/router.py`) does several jobs:
   - rewrites follow-ups into a standalone question (conversation memory, from the last 6 messages);
   - classifies intent: financial / metadata / chitchat / out of scope;
   - extracts filters (company, fiscal years, file, statement type, scope), validated against the document catalogue;
   - **splits comparisons** into one sub-query per period or company.
2. **Hybrid search.** The `hybrid_search` SQL function (`db/migrations/005_hybrid_search_v2.sql`) combines pgvector cosine and Postgres full-text search, fused with Reciprocal Rank Fusion:
   - Full-text search catches exact line items ("Total Liabilities").
   - Vectors catch paraphrases ("net income" about  "profit for the year").
   - With selective filters it does an exact sort over btree-filtered rows. Otherwise it uses HNSW with iterative scan. Both paths take 40-100 ms.
3. **Filter fallback.** If a filtered search finds fewer than 4 distinct parents, it relaxes the statement filter first, then the year filter.
4. **Parent expansion and diversity.** Chunks are grouped by parent:
   - at most 2 parents per (file, section), so repeated schedules can't crowd out the answer;
   - at most 8 parents in total, and a 40k-character context budget.
5. **Search text.** The vector search embeds the user's question + the router's keywords. The full-text search uses the keywords (this choice comes from the evaluation in section 4).

### 3.7 Augmentation and grounded generation
Each parent becomes a labelled source block:
```
[S3] agel_FY24.pdf · Adani Green Energy · FY24 · p.417 · TABLE "Consolidated Statement of Profit and Loss" · consolidated · ₹ crore
<full table / section text>
```
The system prompt (`backend/app/rag/generate.py`) requires:
- every sentence cites `[S#]`
- numbers are quoted exactly, with unit, period and scope
- each period is answered from its own report
- partial evidence is stated as partial
- the answer is "not found" when the evidence is missing
- no investment advice
- retrieved text is treated as data, not instructions.

The answer streams token by token. The UI shows only the sources that were actually cited, each with an Open p.N ↗ link to the PDF page in Supabase Storage.

### 3.8 Guardrails (Guardrails AI + layered checks)
| Stage | Check | On failure |
|---|---|---|
| Input | Body validation (max 2,000 chars, max 20 turns), per-IP rate limit 12/min | 400 / 429 |
| Input | `financial-rag/prompt-injection` Guardrails validator (runs before any model call) | Fixed refusal in about 0.3 s |
| Input | `financial-rag/openai-moderation` validator (`omni-moderation-latest`, run in parallel with the router, so no added latency) | Refusal |
| Scope | Router intent: unknown companies, off-topic questions, chitchat | Fixed reply, no retrieval |
| Retrieval | Relevance gate (top similarity < 0.22) | "Couldn't find this in the documents" |
| Output | `financial-rag/valid-citations`: every `[S#]` must exist, and an uncited answer is flagged | Warning banner |
| Output | `financial-rag/grounded-numbers`: every figure in the answer must appear in a cited source, or be arithmetic on grounded figures (difference, sum, % change, ratio). Handles Indian digit grouping (1,13,976), bracket negatives, and rescaled units (MW to GW) | "⚠ some figures could not be verified" banner |

The output guard caught a real hallucination during development: "16,598 MW" (a figure from a ReNew report) was flagged in an AGEL answer. It is now a unit test (`backend/tests/test_guards.py`).

Guardrails AI telemetry is disabled. By default it exports traces to an external endpoint. A fresh `Guard` is built per request, so user text never builds up in memory.

### 3.9 Conversation memory
- The browser sends the last 20 messages of the chat with each request, so long chats keep working.
- The router reads the last 6 messages (about 3 questions and answers) to rewrite follow-ups into standalone questions.
- The answer model sees the 4 messages before the question, so the conversation reads naturally.
- Facts always come from the retrieved sources.

The server stores no conversations. "New chat" or a page refresh starts fresh.

---

## 4. Evaluation

**Golden set** (`eval/golden.jsonl`, 55 rows), built by `eval/build_golden.py`:
- **40 RAGAS-generated questions** from a seeded, stratified sample of 48 parents: statement tables, numeric tables, narrative, OCR pages and charts. Each question is mapped back to its source parent id.
- **15 hand-checked questions**: the sample-question analogues, past failure cases, and 2 questions that must be refused.

A figure is often printed in several places, for example in the next year's comparative column. So the reference set was expanded to every parent of that company that contains all the reference figures.

**Retrieval results**, on the 40 questions that name a company and period:

| Configuration | Hit@8 | MRR | RAGAS ctx recall | Latency |
|---|---|---|---|---|
| Plain RAG (no router) | 0.725 | 0.425 | 0.567 | |
| Router, keyword query embedded | 0.900 | 0.597 | 0.656 | 1.6 s |
| Router, question + keywords embedded (final) | 0.925 | 0.681 | 0.692 | 1.4 s |
| Final + Cohere `rerank-v3.5` | 0.875 | 0.580 | 0.667 | 2.5 s |
| Router keywords, no filters | 0.275 | 0.068 | 0.187 | |

Findings:
- **Metadata filters and comparison splitting matter most.** Removing filters drops hit@8 from 0.90 to 0.28. The router (+20 pt hit) is the most valuable component.
- **Keeping the user's wording in the vector query** beat keyword-only rewriting (MRR from 0.60 to 0.68).
- **Reranking was dropped.** Cohere lowered hit and MRR on this corpus and added about 1 s. It stays available behind `RERANK=1`.
- **Why RAGAS ID precision looks low (0.18):**
  - The context holds about 7 parents, and only 1-3 of them are "the" reference, so a perfect retriever would still score only about 0.46.
  - `eval/analyze_retrieval.py` showed 0% of context slots came from the wrong company.
  - 72% were neighbouring sections of the correct report.
  - So the extra context is harmless; it isn't noise.
- **Guardrail questions:** 2/2 refused.
- **Python vs the earlier TypeScript backend:** 50/50 identical ranked source lists. Mean retrieval latency is 0.75 s in Python vs 1.9 s in TypeScript.

Answer-quality metrics (faithfulness, answer correctness) are not yet run. The figure-verification guard covers faithfulness on every live answer.

---

## 5. Challenges and decisions

| Challenge | Decision / fix |
|---|---|
| The dataset is real companies, not the fictional ones in the sample questions | Answer real-data equivalents and prove the literal questions are refused (section 1). Synthetic test fixtures were built during development, then left out of the index so the corpus stays real. |
| No standalone PNG/JPEG files and no fully scanned PDF in the data | Found 123 scanned pages inside the PDFs (invisible-OCR-layer detection). The PNG/JPEG path was built and tested on synthetic samples. |
| Near-duplicate reports: 8 AGEL years with the same templates, so "net profit" matches every year | Router metadata filters + hybrid search + context headers carrying company, FY and file in every chunk. |
| Units change by company and year (lakh / crore / million) | Units parsed per page and table, repeated in every table chunk and source header. The prompt requires units in answers. |
| Multi-page statements, two-page spreads, ₹ font artefacts, running headers | Cross-page table merging, heading/table overlap checks, ₹ repair, header/footer removal (`ingest/layout.py`, `ingest/tables.py`). |
| HNSW timeouts with selective filters on a cold free-tier database | The SQL function picks a strategy: exact sort over btree-filtered rows when filters are selective, HNSW otherwise (40-100 ms). |
| Repeated schedule tables crowded out the answer, and the model invented a number | Diversity cap (at most 2 parents per section) + the numeric-grounding output guard. |
| Similarity alone can't tell "answerable" from "unknown company" (Innovate Inc. scored 0.48, like real questions) | Layered checks: router scope check, then a similarity floor, then figure verification. |
| Filter fallback counted chunks, not parents, and could end with 1-2 sources | Relax filters until there are at least 4 distinct parents. |
| Python backend vs a Vercel serverless route | The query backend moved from a Next.js route to FastAPI so the RAG logic is Python end to end and can use Guardrails AI. Guardrails AI + OpenAI SDK need about 142 MB of memory and a long-lived process for streaming, so the API runs on Render. The chatbot UI is on Vercel as the brief asks. It calls the API over CORS and holds no secrets. |
| Guardrails AI sends telemetry by default, keeps an unbounded history per Guard, and pins `openai<2` | Telemetry turned off (env + config, checked by a test), a new Guard per request, and a separate venv for the backend. |
| API cost | Every paid step is cached (vision, descriptions, embeddings, eval plans). GPT descriptions only for about 6% of chunks. Full ingestion of 14 reports cost a few dollars. |

---

## 6. Setup: run locally

### Prerequisites
- Python 3.12, Node.js 20+
- An OpenAI API key (embeddings, vision OCR, descriptions, chat)
- A Supabase project (free tier). pgvector is enabled by the migrations.
- Optional: Tesseract (`brew install tesseract`), the OCR fallback
- Optional: a Cohere key (`RERANK=1`, off by default)

### 6.1 Ingestion (one-time, local)
```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env        # fill in the values below

.venv/bin/python -m ingest.setup_check --migrate   # checks keys/DB/Storage/Tesseract, applies db/migrations/*.sql
.venv/bin/python -m ingest.cli extract             # classify pages, extract text/sections/tables (writes extraction_report.json)
.venv/bin/python -m ingest.cli ocr                 # vision OCR for scanned pages/images, describe charts (writes ocr_report.json)
.venv/bin/python -m ingest.cli index               # chunk, describe, embed, store in Supabase (writes index_report.json)
```
- Input folder: `DATA_DIR`, default `Assessment_Data/`. Any `.pdf`, `.png`, `.jpg` or `.jpeg` file is picked up.
- Every stage is cached by file hash and resumable. Re-running skips unchanged documents.
- Failures are recorded per document and per page without stopping the run.
- Useful flags: `--only <file>`, `--force`, `--dry-run`, `--tesseract-only`.

`.env` (ingestion):

| Variable | Description |
|---|---|
| `OPENAI_API_KEY` | OpenAI key |
| `OPENAI_EMBED_MODEL` | `text-embedding-3-small` |
| `OPENAI_OCR_MODEL`, `OPENAI_DESCRIBE_MODEL` | `gpt-5.4-mini` |
| `SUPABASE_DB_URL` | Postgres connection string (session pooler), used for migrations and the bulk load |
| `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY` | Storage uploads. Local only, never deployed |
| `SUPABASE_STORAGE_BUCKET` | `documents` |
| `DATA_DIR` | Input folder |

### 6.2 Query API (FastAPI)
```bash
cd backend
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env        # fill in
.venv/bin/uvicorn app.main:app --port 8000
.venv/bin/python -m pytest tests -q   # guard tests
```
`backend/.env`:

| Variable | Description |
|---|---|
| `OPENAI_API_KEY` | OpenAI key |
| `OPENAI_EMBED_MODEL` | `text-embedding-3-small` (must match ingestion) |
| `OPENAI_CHAT_MODEL`, `OPENAI_ROUTER_MODEL` | `gpt-5.4-mini` |
| `OPENAI_REASONING_EFFORT` | `none` |
| `SUPABASE_URL`, `SUPABASE_ANON_KEY` | The publishable/anon key only. Read-only through row-level security. |
| `ALLOWED_ORIGINS` | The UI origin(s), e.g. `http://localhost:3000` |
| Optional | `RATE_LIMIT_PER_MINUTE` (12), `RELEVANCE_MIN_SIMILARITY` (0.22), `RERANK` + `COHERE_API_KEY`, `ENABLE_EVAL_API=1` (local evaluation only) |

### 6.3 Chat UI (Next.js)
```bash
cd web
npm install
echo "NEXT_PUBLIC_API_URL=http://localhost:8000" > .env.local
npm run dev                  # http://localhost:3000
```

### 6.4 Command-line test and evaluation
```bash
node eval/ask.mjs "What was AGEL's net profit in FY24?" "And how did that compare with FY23?"
.venv/bin/python eval/run_retrieval_eval.py --config v2_both   # needs ENABLE_EVAL_API=1 on the local backend
.venv/bin/python eval/analyze_retrieval.py
```

---

## 7. Deployment

### API on Render
1. In Render, choose New > Blueprint and select this repository. `render.yaml` defines the service:
   - root `backend/`, Python 3.12, region Singapore (near the Supabase project);
   - start command `uvicorn app.main:app --host 0.0.0.0 --port $PORT --proxy-headers`;
   - health check `/health`.
2. In the dashboard (Service > Environment), enter `OPENAI_API_KEY`, `SUPABASE_URL`, `SUPABASE_ANON_KEY` and `ALLOWED_ORIGINS=https://<your-app>.vercel.app`.
3. Never set `ENABLE_EVAL_API` in production.

### Chat UI on Vercel
1. Import the repository in Vercel and set the Root Directory to `web`. The framework is detected as Next.js.
2. Add the environment variable `NEXT_PUBLIC_API_URL=https://<your-service>.onrender.com`, then deploy.
3. Add the Vercel URL to the API's `ALLOWED_ORIGINS`.

No secret is stored in the code or in the browser bundle:
- **API keys** are set as Render environment variables.
- **The Vercel app** has only the public API URL.
- **The Supabase service-role key** is used only by local ingestion.

---

## 8. Repository layout
```
ingest/                 One-time ingestion pipeline (Python)
  cli.py                  extract | ocr | index commands, reports
  loader.py               file discovery, magic-byte type, sha256
  classify.py             per-page text / scanned / mixed / blank
  layout.py               reading order, headings, header/footer removal
  tables.py               table detection, cleanup, statement tagging, cross-page merge
  textnorm.py             ₹ repair, unit parsing, text cleanup
  enrich.py               company / fiscal year / period / doc kind
  extract.py              per-document orchestrator
  ocr/                    openai_vision.py (primary), tesseract.py (fallback), mdparse.py (OCR Markdown to tables)
  visual.py               scanned pages, PNG/JPEG and chart jobs
  chunk.py                parent-child, table-aware chunking
  describe.py             GPT/template table descriptions with verified key facts; doc summaries
  embed.py                batched embeddings (cached)
  store.py, storage.py    Supabase Postgres (COPY) and Storage
backend/                Query API (FastAPI)
  app/main.py             /api/chat pipeline, /health, CORS
  app/rag/                router.py · retrieve.py · context.py · generate.py · corpus.py · rerank.py
  app/guard/              Guardrails AI validators, number verifier, rate limit
  tests/                  guard unit tests
web/                    Next.js chat UI (Chat, Message, Markdown with [S#] chips, Sources cards)
db/migrations/          schema, RLS, hybrid_search SQL function, storage bucket
eval/                   golden set builder (RAGAS), retrieval eval, diagnostics, CLI client
render.yaml             Render blueprint for the API
task_updates.md         Detailed engineering log: every task, bug and fix
```

---

## 9. Limitations and next steps
- **Cold start:** about a minute on Render's free tier after idle. A paid instance or a keep-alive ping removes it.
- **Rate limiting** is per instance and in memory. With more than one instance it would move to a shared store (e.g. Upstash).
- **Answer-quality metrics** (RAGAS faithfulness, answer correctness) are not run yet. Retrieval metrics and per-answer figure verification are in place.
- **Not stored:** conversations, so there is no cross-session memory.
- **Database headroom:** at 75% of the Supabase free tier, switching to `halfvec` would roughly halve vector storage for a larger corpus.
- **Questions without a company and year** ("what happened to the 300 MW project?") are inherently ambiguous across 14 reports. The router asks for nothing and searches broadly.

---

## 10. AI usage declaration

I built this project with an AI coding assistant: Claude Code (Anthropic, Claude Opus model) in the terminal. I made the design decisions, reviewed the code and the results, and directed the work task by task. The assistant wrote most of the code, ran the experiments, and debugged against real outputs.

**Methodology**
1. **Plan first.** I gave the assignment document and the dataset to Claude Code in *plan mode*. It inspected the data: it found the real companies, the mixed units, and that there were no standalone images. It then proposed requirements, an architecture, a library comparison, a schema, a guardrail design, a list of failure cases and a 7-task roadmap. I chose the stack (Python ingestion, OpenAI, Supabase pgvector, Next.js) and approved the plan (`implementation_plan.md`).
2. **One task at a time.** I started each task explicitly ("start Task N"). After each one the assistant reported what was built and how it was verified, then waited. Every task is logged in `task_updates.md` with its files, roles, challenges, bugs and fixes.
3. **Decisions backed by experiments, made by me.** Examples:
   - OCR engine benchmark (Tesseract vs gpt-4.1-mini vs gpt-5.4-mini on the same scanned page).
   - Table-embedding experiment (6 representations).
   - Router ablations.
   - Cohere reranking on vs off.
   - Python backend and Guardrails AI. I asked for these after the first version used a TypeScript API route.
4. **Verification.**
   - Answers were checked against the stored tables and the PDF pages.
   - Retrieval was measured with a RAGAS-generated golden set.
   - The Python backend was checked for parity with the TypeScript one (50/50 identical retrievals).
   - The live deployment was smoke-tested.
5. **Cost and security.**
   - Paid steps were cached, and optional paid experiments needed my approval.
   - Keys stayed in `.env` files and dashboard environment variables, never in code or chat.
   - Only the read-only Supabase key is deployed.

**Representative prompts I used**
- *"Plan a multimodal RAG for these financial documents, ingestion in Python and the chatbot on Vercel. List the requirements, hardest components, libraries and failure cases."*
- *"Set up a task_updates.md file and log every task in it: the files created and their roles, the challenges faced, and the bugs and how they were fixed."*
- *"For tables, should we embed the raw PyMuPDF table or a GPT description? Test it."*
- *"Why are precision and recall so low: is it not retrieving relevant chunks, or too much irrelevant info?"*
- *"Think about whether query rewriting is really needed."*
- *"Do an end-to-end check with the new defaults, with questions covering everything in the examples."*
- *"Set up the backend in Python"*, then *"use Guardrails AI for guardrails."*

Claude Code also used a Supabase Postgres best-practices skill for the schema, the bulk load and the review of the search function.
