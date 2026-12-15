/**
 * Output verification, run on the finished answer:
 *  (a) citations: every [S#] must exist in the context; unknown ids are reported;
 *  (b) numbers: every figure in the answer must appear in the text of a source
 *      given to the model, or be simple arithmetic on figures that do (a
 *      difference, sum or % change shown in a comparison).
 * Years, dates, fiscal-year labels, page numbers and small counts are ignored.
 * The result is streamed to the UI, which shows a warning badge listing any
 * figure that could not be traced to a source.
 */

export interface Verification {
  citedIds: string[];
  unknownIds: string[];
  unverifiedNumbers: string[];
  checkedNumbers: number;
  hasCitations: boolean;
}

const NUM = /(?<![\w.])\(?-?\d{1,3}(?:,\d{2,3})+(?:\.\d+)?\)?|(?<![\w.])\(?-?\d+(?:\.\d+)?\)?/g;

/** "1,13,976.09" → 113976.09; "(4,667.28)" → -4667.28 */
export function parseNumber(raw: string): number | null {
  const neg = raw.startsWith("(") && raw.endsWith(")");
  const n = Number(raw.replace(/[(),]/g, ""));
  if (!Number.isFinite(n)) return null;
  return neg ? -n : n;
}

/** Text with the parts that contain non-figure numbers removed. */
function stripNonFigures(text: string): string {
  return text
    .replace(/\[S\d+\]/g, " ") // citation ids
    .replace(/\bFY\s?\d{2,4}(?:-\d{2,4})?\b/gi, " ") // FY24, FY2023-24
    .replace(/\bQ[1-4]\b/gi, " ")
    .replace(/\b(?:pp?\.|pages?)\s*\d+(?:\s*[–-]\s*\d+)?/gi, " ") // p.417
    .replace(/\b\d{1,2}(?:st|nd|rd|th)?\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?,?\s+\d{4}\b/gi, " ")
    .replace(/\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}\b/gi, " ")
    .replace(/\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b/g, " ") // 31.03.2025
    .replace(/\b(19|20)\d{2}\s*[-–]\s*\d{2,4}\b/g, " "); // 2023-24
}

function numbersIn(text: string): { raw: string; value: number }[] {
  const out: { raw: string; value: number }[] = [];
  for (const m of stripNonFigures(text).matchAll(NUM)) {
    const value = parseNumber(m[0]);
    if (value === null) continue;
    const abs = Math.abs(value);
    if (Number.isInteger(abs) && abs <= 31) continue; // counts, days, small ordinals
    if (Number.isInteger(abs) && abs >= 1900 && abs <= 2100 && !m[0].includes(",")) continue; // years
    out.push({ raw: m[0], value });
  }
  return out;
}

const close = (a: number, b: number) => Math.abs(a - b) <= Math.max(0.011, Math.abs(b) * 0.0015);

export function verifyAnswer(answer: string, sources: { sid: string; text: string }[]): Verification {
  const citedIds = [...new Set([...answer.matchAll(/\[S(\d+)\]/g)].map((m) => `S${m[1]}`))];
  const known = new Set(sources.map((s) => s.sid));
  const unknownIds = citedIds.filter((s) => !known.has(s));

  // Every figure present in any source (absolute values; signs vary with brackets).
  const pool = new Set<number>();
  for (const s of sources) for (const n of numbersIn(s.text)) pool.add(Math.abs(n.value));
  const poolArr = [...pool];
  // Also accept a source figure restated in another scale and rounded:
  // 14,243 MW → "14.2 GW", ₹4,667.28 lakh → "₹46.7 crore", 1,232,036 → "1.23 million".
  const SCALES = [1e3, 1e2, 1e5, 1e6, 1e7];
  const scaled = (x: number) =>
    x >= 0.1 && poolArr.some((p) => p >= 100 && SCALES.some((f) => Math.abs(x * f - p) / p < 0.006));
  const inSources = (v: number) =>
    pool.has(Math.abs(v)) || poolArr.some((p) => close(Math.abs(v), p)) || scaled(Math.abs(v));

  const nums = numbersIn(answer);
  const grounded = nums.filter((n) => inSources(n.value)).map((n) => Math.abs(n.value));
  const derived = (v: number) => {
    const x = Math.abs(v);
    for (const a of grounded)
      for (const b of grounded) {
        if (a === b) continue;
        if (close(x, Math.abs(a - b)) || close(x, a + b)) return true;
        if (b !== 0) {
          const pct = ((a - b) / b) * 100;
          if (Math.abs(x - Math.abs(pct)) < 0.06 || Math.abs(x - Math.round(Math.abs(pct))) < 0.01) return true;
          const ratio = (a / b) * 100;
          if (Math.abs(x - ratio) < 0.06) return true;
          if (Math.abs(x - a / b) < 0.006) return true; // "1.3x"
        }
      }
    return false;
  };
  const unverified = nums.filter((n) => !inSources(n.value) && !derived(n.value)).map((n) => n.raw);

  return {
    citedIds,
    unknownIds,
    unverifiedNumbers: [...new Set(unverified)],
    checkedNumbers: nums.length,
    hasCitations: citedIds.length > 0,
  };
}
