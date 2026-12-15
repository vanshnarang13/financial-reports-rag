-- =====================================================================
-- 001_schema.sql — core tables for the financial-document RAG system
-- Run in the Supabase SQL editor (or psql) once, before ingestion.
--
--   documents 1─* pages
--   documents 1─* parents  (sections / tables / images — returned to the LLM)
--   parents   1─* chunks   (CHILDREN: small embedded units used for search)
-- =====================================================================

create extension if not exists vector;

-- ---------------------------------------------------------------------
-- documents: one row per source file
-- ---------------------------------------------------------------------
create table if not exists documents (
  id            uuid primary key default gen_random_uuid(),
  file_name     text unique not null,             -- 'agel_FY24.pdf'
  file_hash     text not null,                    -- sha256 → idempotent re-runs
  mime_type     text not null,                    -- application/pdf | image/png | image/jpeg
  company       text,                             -- 'Adani Green Energy Limited'
  company_slug  text,                             -- 'agel'
  fiscal_year   text,                             -- 'FY24'
  period        text,                             -- 'FY' | 'Q4' ...
  doc_kind      text,                             -- annual_report | investor_presentation | statement_image ...
  page_count    int,
  summary       text,                             -- short LLM summary (metadata questions)
  storage_url   text,                             -- public URL of the original file (optional)
  status        text not null default 'pending',  -- pending | done | failed
  error         text,
  ingested_at   timestamptz not null default now()
);

-- ---------------------------------------------------------------------
-- pages: how each page was extracted (verification / reporting)
-- ---------------------------------------------------------------------
create table if not exists pages (
  id             bigserial primary key,
  document_id    uuid not null references documents(id) on delete cascade,
  page_number    int  not null,                   -- 1-based (matches PDF viewers' #page=N)
  extraction     text not null,                   -- text | ocr | mixed
  ocr_engine     text,                            -- openai-vision | tesseract | null
  ocr_confidence real,
  char_count     int,
  has_tables     boolean not null default false,
  unique (document_id, page_number)
);

-- ---------------------------------------------------------------------
-- parents: PARENT units of parent-child chunking. Never embedded directly;
-- fetched after their children match and sent whole to the LLM.
--   kind = section   → heading-bounded text (e.g. "Note 17 Borrowings"),
--                      capped ~2,000 tokens (long sections → several windows)
--   kind = table     → one full table (cross-page continuations merged)
--   kind = image | chart | page_scan → OCR markdown of a visual
-- ---------------------------------------------------------------------
create table if not exists parents (
  id              bigserial primary key,
  document_id     uuid not null references documents(id) on delete cascade,
  kind            text not null,                  -- section | table | image | chart | page_scan
  heading_path    text[],                         -- {'Financial Statements','Consolidated','Balance Sheet'}
  title           text,
  page_start      int  not null,
  page_end        int  not null,
  content         text not null,                  -- full markdown sent to the LLM
  token_count     int,
  caption         text,
  unit            text,                           -- '₹ crore', '₹ million' ...
  statement_type  text,                           -- balance_sheet | income_statement | cash_flow | null
  is_consolidated boolean,
  data            jsonb,                          -- {"headers":[...],"rows":[[...]]} or chart series
  description     jsonb,                          -- GPT output (tables/images): title, description, key_facts ...
  desc_model      text,
  facts_verified  int,
  facts_dropped   int,
  is_informative  boolean not null default true,
  content_hash    text,                           -- cache key for description generation
  storage_url     text,                           -- image crop / page render in Supabase Storage
  bbox            real[]                          -- [x0, y0, x1, y1] on page_start
);

-- ---------------------------------------------------------------------
-- chunks: the embedded, searchable units
-- ---------------------------------------------------------------------
create table if not exists chunks (
  id              bigserial primary key,
  document_id     uuid not null references documents(id) on delete cascade,
  parent_id       bigint not null references parents(id) on delete cascade,
  -- denormalised document fields → filter without a join
  file_name       text not null,
  company_slug    text,
  fiscal_year     text,
  page_start      int  not null,
  page_end        int  not null,
  chunk_index     int  not null,
  content         text not null,                  -- header line + body (what gets embedded)
  content_type    text not null,                  -- text | table_rows | table_description
                                                  -- | image_ocr | image_description | doc_summary
  document_type   text not null,                  -- text | ocr   (required by the assignment)
  section         text,
  statement_type  text,
  is_consolidated boolean,
  unit            text,
  token_count     int,
  embedding       vector(1536) not null,          -- text-embedding-3-small
  fts             tsvector generated always as (to_tsvector('english', content)) stored
);

create index if not exists chunks_embedding_hnsw on chunks using hnsw (embedding vector_cosine_ops);
create index if not exists chunks_fts_gin        on chunks using gin (fts);
create index if not exists chunks_document_idx   on chunks (document_id);
create index if not exists chunks_filter_idx     on chunks (company_slug, fiscal_year);
create index if not exists chunks_file_idx       on chunks (file_name);
create index if not exists chunks_parent_idx    on chunks (parent_id);
create index if not exists parents_document_idx  on parents (document_id);

-- ---------------------------------------------------------------------
-- Row-level security: the web app (anon key) may only READ.
-- Ingestion uses the direct Postgres connection / service role (bypasses RLS).
-- ---------------------------------------------------------------------
alter table documents enable row level security;
alter table pages     enable row level security;
alter table parents   enable row level security;
alter table chunks    enable row level security;

drop policy if exists "read documents" on documents;
drop policy if exists "read pages"     on pages;
drop policy if exists "read parents"   on parents;
drop policy if exists "read chunks"    on chunks;
create policy "read documents" on documents for select using (true);
create policy "read pages"     on pages     for select using (true);
create policy "read parents"   on parents   for select using (true);
create policy "read chunks"    on chunks    for select using (true);
