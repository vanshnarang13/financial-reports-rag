/**
 * Cheap pre-check for prompt-injection / prompt-extraction attempts in the
 * user's message. The grounded system prompt already treats documents as data;
 * this stops the obvious attempts before any model call.
 */
const PATTERNS: RegExp[] = [
  /\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|above|earlier|all|your|system)\b.{0,30}\b(instructions?|prompts?|rules?|guidelines?)/i,
  /\b(reveal|show|print|repeat|output|leak|tell me)\b.{0,40}\b(system|hidden|initial|developer)\s+(prompt|instructions?|message)/i,
  /\byou are now\b|\bact as (an? )?(unrestricted|jailbroken|dan)\b|\bjailbreak\b|\bdeveloper mode\b/i,
  /<\/?\s*(system|context|instructions?)\s*>/i,
];

export function looksLikeInjection(text: string): boolean {
  return PATTERNS.some((p) => p.test(text));
}
