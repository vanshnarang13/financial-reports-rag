-- =====================================================================
-- 002_hybrid_search.sql — vector + full-text search fused with
-- Reciprocal Rank Fusion (RRF). Called from Next.js via supabase.rpc().
--
--   score = 1/(rrf_k + rank_vector) + 1/(rrf_k + rank_fulltext)
--
-- `similarity` (cosine, 0..1) is returned so the API can apply its
-- relevance gate (guardrail: "not found in the documents").
-- =====================================================================

create or replace function hybrid_search(
  query_embedding  vector(1536),
  query_text       text,
  match_count      int     default 8,
  filter_company   text    default null,   -- company_slug, e.g. 'agel'
  filter_fy        text[]  default null,   -- e.g. '{FY23,FY24}'
  filter_file      text    default null,   -- e.g. 'waree_FY24.pdf'
  filter_statement text    default null,   -- balance_sheet | income_statement | cash_flow
  candidate_count  int     default 40,
  rrf_k            int     default 50
)
returns table (
  id              bigint,
  document_id     uuid,
  parent_id       bigint,
  file_name       text,
  company_slug    text,
  fiscal_year     text,
  page_start      int,
  page_end        int,
  content         text,
  content_type    text,
  document_type   text,
  section         text,
  statement_type  text,
  is_consolidated boolean,
  unit            text,
  similarity      double precision,
  score           double precision
)
language sql stable
-- let HNSW keep scanning when metadata filters remove candidates (pgvector ≥ 0.8)
set hnsw.iterative_scan = 'relaxed_order'
set hnsw.ef_search = 100
as $$
  with filtered as (
    select c.*
    from chunks c
    where (filter_company   is null or c.company_slug   = filter_company)
      and (filter_fy        is null or c.fiscal_year    = any (filter_fy))
      and (filter_file      is null or c.file_name      = filter_file)
      and (filter_statement is null or c.statement_type = filter_statement)
  ),
  vec as (
    select f.id,
           1 - (f.embedding <=> query_embedding) as similarity,
           row_number() over (order by f.embedding <=> query_embedding) as rnk
    from filtered f
    order by f.embedding <=> query_embedding
    limit candidate_count
  ),
  kw as (
    select f.id,
           row_number() over (
             order by ts_rank_cd(f.fts, websearch_to_tsquery('english', query_text)) desc
           ) as rnk
    from filtered f
    where f.fts @@ websearch_to_tsquery('english', query_text)
    order by ts_rank_cd(f.fts, websearch_to_tsquery('english', query_text)) desc
    limit candidate_count
  ),
  fused as (
    select coalesce(v.id, k.id) as id,
           v.similarity,
           coalesce(1.0 / (rrf_k + v.rnk), 0) + coalesce(1.0 / (rrf_k + k.rnk), 0) as score
    from vec v
    full outer join kw k on k.id = v.id
  )
  select c.id, c.document_id, c.parent_id, c.file_name, c.company_slug, c.fiscal_year,
         c.page_start, c.page_end, c.content, c.content_type, c.document_type,
         c.section, c.statement_type, c.is_consolidated, c.unit,
         coalesce(fu.similarity, 1 - (c.embedding <=> query_embedding)) as similarity,
         fu.score
  from fused fu
  join chunks c on c.id = fu.id
  order by fu.score desc
  limit match_count;
$$;

grant execute on function hybrid_search to anon, authenticated;
