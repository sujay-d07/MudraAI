// Text normalisation and fuzzy similarity for English, Hindi and Hinglish input.
// A lexical stand-in for the multilingual-e5 retrieval the ML service will do (ARCHITECTURE.md §5.1).

// Contractions are expanded after apostrophes are dropped, so "where's", "wheres" and "where is" all agree.
const EXPAND: Record<string, string> = {
  whats: "what is", wheres: "where is", hows: "how is", whos: "who is", im: "i am", youre: "you are", lets: "let us",
  dont: "do not", didnt: "did not", doesnt: "does not", cant: "can not", cannot: "can not", isnt: "is not",
  arent: "are not", wasnt: "was not", wont: "will not",
};

export function normalize(s: string): string {
  return s
    .normalize("NFC")
    .toLowerCase()
    .replace(/\u093C/g, "") // nukta: फ़ → फ, ज़ → ज
    .replace(/\u0901/g, "\u0902") // chandrabindu → anusvara: हाँ → हां
    .replace(/[’'`]/g, "")
    .replace(/[?!.,।|;:"“”()\-]/g, " ")
    .split(/\s+/)
    .filter(Boolean)
    .map((w) => EXPAND[w] ?? w)
    .join(" ");
}

const STOP = new Set(["is", "the", "a", "an", "are", "am", "to", "of", "it", "this", "that", "for", "in", "on", "at", "है", "हैं", "हूं", "का", "की", "के", "को", "जी"]);
export const contentWords = (n: string) => n.split(" ").filter((w) => w && !STOP.has(w));

function trigrams(s: string): Set<string> {
  const p = ` ${s} `;
  const out = new Set<string>();
  for (let i = 0; i + 3 <= p.length; i++) out.add(p.slice(i, i + 3));
  return out;
}
function dice<T>(a: Set<T>, b: Set<T>): number {
  if (!a.size && !b.size) return 1;
  let inter = 0;
  for (const x of a) if (b.has(x)) inter++;
  return (2 * inter) / (a.size + b.size);
}

/** 0..1 similarity of two already-normalised strings: word overlap blended with character trigrams. */
export function similarity(a: string, b: string): number {
  return 0.6 * dice(new Set(contentWords(a)), new Set(contentWords(b))) + 0.4 * dice(trigrams(a), trigrams(b));
}

export const isDevanagari = (s: string) => /[ऀ-ॿ]/.test(s);
