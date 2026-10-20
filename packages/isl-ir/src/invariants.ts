// Semantic-invariant check (ARCHITECTURE.md §5.5). Deterministic and shared by both pipelines:
// any output whose meaning frame disagrees with the source frame must not be shown as a translation.
import type { SemanticFrame } from "./schema.ts";

export type Violation =
  | { invariant: "polarity"; expected: string; actual: string }
  | { invariant: "speech_act"; expected: string; actual: string }
  | { invariant: "numbers"; expected: number[]; actual: number[] }
  | { invariant: "named_entities"; missing: string[] }
  | { invariant: "time"; expected: string; actual: string | null };

const sorted = (xs: number[]) => [...xs].sort((a, b) => a - b);

export function checkInvariants(source: SemanticFrame, output: SemanticFrame): Violation[] {
  const v: Violation[] = [];
  if (source.polarity !== output.polarity) v.push({ invariant: "polarity", expected: source.polarity, actual: output.polarity });

  if (source.speech_act !== output.speech_act) v.push({ invariant: "speech_act", expected: source.speech_act, actual: output.speech_act });

  const a = sorted(source.quantities), b = sorted(output.quantities);
  if (a.length !== b.length || a.some((x, i) => x !== b[i])) v.push({ invariant: "numbers", expected: a, actual: b });

  const have = new Set(output.named_entities.map((e) => e.toLowerCase()));
  const missing = source.named_entities.filter((e) => !have.has(e.toLowerCase()));
  if (missing.length) v.push({ invariant: "named_entities", missing });

  if (source.time && source.time.ref !== output.time?.ref) v.push({ invariant: "time", expected: source.time.ref, actual: output.time?.ref ?? null });
  return v;
}
