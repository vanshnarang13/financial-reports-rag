-- =====================================================================
-- 005_hybrid_search_v2.sql — retrieval filters needed by the query router
--   * filter_consolidated : true = consolidated, false = standalone
--   * filter_statements   : text[] (several statement types at once)
--   * filter_companies    : text[] (comparisons across companies)
-- PL/pgSQL so HNSW settings can be applied with set_config() and the vector
-- search can switch between exact (selective filters) and HNSW.
-- Old signature is dropped so PostgREST resolves one function unambiguously.
-- =====================================================================

drop function if exists hybrid_search(vector, text, int, text, text[], text, text, int, int);

create or replace function hybrid_search(
  query_embedding      vector(1536),
  query_text           text,
  match_count          int      default 8,
  filter_companies     text[]   default null,   -- company_slug values, e.g. '{agel}'
  filter_fy            text[]   default null,   -- e.g. '{FY23,FY24}'
  filter_file          text     default null,   -- e.g. 'renew_FY23.pdf'
  filter_statements    text[]   default null,   -- balance_sheet | income_statement | cash_flow | equity_changes
  filter_consolidated  boolean  default null,
  candidate_count      int      default 40,
  rrf_k                int      default 50
)
returns table (
  id bigint, document_id uuid, parent_id bigint, file_name text, company_slug text, fiscal_year text,
  page_start int, page_end int, content text, content_type text, document_type text, section text,
  statement_type text, is_consolidated boolean, unit text,
  similarity double precision, score double precision
)
language plpgsql stable
set search_path = public, extensions
as $$
#variable_conflict use_column
declare
  -- A year / file / statement filter leaves at most a few thousand rows: an exact
  -- distance sort over them (via the btree indexes) is fast and exact. With only
  -- a company filter (or none) the HNSW index is used. Without this split the
  -- planner walks most of the HNSW graph for very selective filters, which on a
  -- cold free-tier cache exceeded the API role's statement timeout.
  selective boolean := filter_fy is not null or filter_file is not null or filter_statements is not null;
  vec_ids   bigint[];
  vec_sims  double precision[];
begin
  -- HNSW tuning, transaction-local. (A function-level SET clause is refused for
  -- the Supabase `postgres` role: "permission denied to set parameter".)
  -- iterative_scan keeps scanning the index when metadata filters remove candidates.
  perform set_config('hnsw.ef_search', '100', true);
  perform set_config('hnsw.iterative_scan', 'relaxed_order', true);

  if selective then
    select array_agg(x.id order by x.dist), array_agg(1 - x.dist order by x.dist)
      into vec_ids, vec_sims
    from (
      select c2.id, (c2.embedding <=> query_embedding)::double precision as dist
      from chunks c2
      where (filter_companies    is null or c2.company_slug    = any (filter_companies))
        and (filter_fy           is null or c2.fiscal_year     = any (filter_fy))
        and (filter_file         is null or c2.file_name       = filter_file)
        and (filter_statements   is null or c2.statement_type  = any (filter_statements))
        and (filter_consolidated is null or c2.is_consolidated = filter_consolidated)
      order by (c2.embedding <=> query_embedding) + 0   -- "+ 0": exact sort, not the HNSW index
      limit candidate_count
    ) x;
  else
    select array_agg(x.id order by x.dist), array_agg(1 - x.dist order by x.dist)
      into vec_ids, vec_sims
    from (
      select c2.id, (c2.embedding <=> query_embedding)::double precision as dist
      from chunks c2
      where (filter_companies    is null or c2.company_slug    = any (filter_companies))
        and (filter_consolidated is null or c2.is_consolidated = filter_consolidated)
      order by c2.embedding <=> query_embedding          -- HNSW (iterative scan)
      limit candidate_count
    ) x;
  end if;

  return query
  -- NOTE: no shared "filtered" CTE. A CTE referenced twice is materialized,
  -- which copies every matching row (vectors included) and bypasses the HNSW
  -- index. The filter is written out in each branch instead.
  with vec as (
    select v.id, v.similarity, v.rnk
    from unnest(coalesce(vec_ids, '{}'), coalesce(vec_sims, '{}')) with ordinality as v(id, similarity, rnk)
  ),
  kw as (
    select k.id, row_number() over (order by k.rank desc) as rnk
    from (
      select c3.id, ts_rank_cd(c3.fts, q.tsq) as rank
      from chunks c3, websearch_to_tsquery('english', query_text) as q(tsq)
      where c3.fts @@ q.tsq
        and (filter_companies    is null or c3.company_slug    = any (filter_companies))
        and (filter_fy           is null or c3.fiscal_year     = any (filter_fy))
        and (filter_file         is null or c3.file_name       = filter_file)
        and (filter_statements   is null or c3.statement_type  = any (filter_statements))
        and (filter_consolidated is null or c3.is_consolidated = filter_consolidated)
      order by rank desc
      limit candidate_count
    ) k
  ),
  fused as (
    select coalesce(v.id, k.id) as id, v.similarity,
           (coalesce(1.0 / (rrf_k + v.rnk), 0) + coalesce(1.0 / (rrf_k + k.rnk), 0))::double precision as score
    from vec v full outer join kw k on k.id = v.id
  )
  select c.id, c.document_id, c.parent_id, c.file_name, c.company_slug, c.fiscal_year,
         c.page_start, c.page_end, c.content, c.content_type, c.document_type,
         c.section, c.statement_type, c.is_consolidated, c.unit,
         coalesce(fu.similarity, (1 - (c.embedding <=> query_embedding))::double precision) as similarity,
         fu.score
  from fused fu join chunks c on c.id = fu.id
  order by fu.score desc
  limit match_count;
end;
$$;

grant execute on function hybrid_search(vector, text, int, text[], text[], text, text[], boolean, int, int)
  to anon, authenticated;

-- statement/scope filters are common in financial questions
create index if not exists chunks_statement_idx on chunks (statement_type, is_consolidated)
  where statement_type is not null;

-- The API role's default 3 s timeout is too tight for the first (cold-cache)
-- query on the free tier; 8 s matches the `authenticated` role.
alter role anon set statement_timeout = '8s';
notify pgrst, 'reload config';
