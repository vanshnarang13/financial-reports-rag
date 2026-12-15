-- =====================================================================
-- 003_storage.sql — public bucket for source PDFs, page renders and
-- image crops shown in the chat UI's sources panel.
-- Writes happen only from local ingestion (service role); reads are public.
-- =====================================================================

insert into storage.buckets (id, name, public)
values ('documents', 'documents', true)
on conflict (id) do nothing;
