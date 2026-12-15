/**
 * Supabase client for the chat API. Uses the *publishable (anon)* key: RLS
 * allows read-only `select` on documents/pages/parents/chunks and `execute` on
 * hybrid_search. The service-role key is used only by local ingestion.
 */
import "server-only";
import { createClient, type SupabaseClient } from "@supabase/supabase-js";
import { env } from "./env";

let client: SupabaseClient | null = null;

export function supabase(): SupabaseClient {
  client ??= createClient(env.supabaseUrl(), env.supabaseAnonKey(), {
    auth: { persistSession: false, autoRefreshToken: false },
  });
  return client;
}
