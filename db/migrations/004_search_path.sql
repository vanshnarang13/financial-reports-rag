-- =====================================================================
-- 004_search_path.sql — pin the search_path of hybrid_search()
-- (Supabase linter: "function_search_path_mutable"). With a fixed path the
-- function cannot be hijacked by objects in another schema on the caller's
-- search_path. pgvector lives in `public` here (created by 001), and
-- `extensions` is included for projects where it was installed there.
-- =====================================================================
alter function hybrid_search(vector, text, int, text, text[], text, text, int, int)
  set search_path = public, extensions;
