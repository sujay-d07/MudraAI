// ISL Intermediate Representation (ARCHITECTURE.md §2.2).
// Zod is the authoring source; schema.json is generated from it (npm run gen) for the Python side,
// and a test fails if the committed schema.json drifts from these definitions.
import { z } from "zod";

export const IR_VERSION = "isl-ir-1.0" as const;

export const SignId = z.string().regex(/^isl_[a-z0-9_]+$/, "sign_id must look like isl_<slug>");

export const SpeechAct = z.enum(["statement", "question_yn", "question_wh", "request", "command", "greeting"]);
export const Polarity = z.enum(["affirmative", "negative"]);
export const TimeRef = z.enum(["past", "present", "future"]);

export const SemanticFrame = z.object({
  speech_act: SpeechAct,
  polarity: Polarity,
  predicate: z.string().nullable(),
  roles: z.record(z.string(), z.string()),
  time: z.object({ ref: TimeRef, value: z.string().nullable() }).nullable(),
  quantities: z.array(z.number()),
  named_entities: z.array(z.string()),
});

export const Token = z.discriminatedUnion("kind", [
  z.object({ kind: z.literal("sign"), sign_id: SignId, gloss: z.string().min(1), locus: z.string().nullable().optional() }),
  z.object({ kind: z.literal("fingerspell"), text: z.string().min(1), script: z.enum(["latin", "devanagari"]) }),
  z.object({ kind: z.literal("number"), value: z.number() }),
]);

export const NmmType = z.enum(["headshake", "nod", "brow_raise", "brow_furrow", "mouth_morpheme"]);
export const Nmm = z.object({
  type: NmmType,
  span: z.tuple([z.number().int().min(0), z.number().int().min(0)]),
});

export const Timing = z.object({
  token: z.number().int().min(0),
  start_ms: z.number().min(0),
  end_ms: z.number().min(0),
  confidence: z.number().min(0).max(1),
});

export const Provenance = z.object({
  source: z.enum(["phrase_bank", "constrained_llm", "recognizer", "compositional"]),
  phrase_bank_id: z.string().nullable(),
  review_status: z.enum(["validated", "unverified"]),
  model_version: z.string().nullable(),
  feature_spec: z.string().nullable(),
});

export const IslIr = z
  .object({
    ir_version: z.literal(IR_VERSION),
    utterance_id: z.string().min(1),
    semantic_frame: SemanticFrame,
    tokens: z.array(Token).min(1),
    nmm: z.array(Nmm),
    timing: z.array(Timing),
    provenance: Provenance,
  })
  .superRefine((ir, ctx) => {
    for (const [i, m] of ir.nmm.entries()) {
      if (m.span[0] > m.span[1] || m.span[1] >= ir.tokens.length) {
        ctx.addIssue({ code: "custom", path: ["nmm", i, "span"], message: "NMM span must lie within tokens" });
      }
    }
  });

export type SignId = z.infer<typeof SignId>;
export type SpeechAct = z.infer<typeof SpeechAct>;
export type Polarity = z.infer<typeof Polarity>;
export type SemanticFrame = z.infer<typeof SemanticFrame>;
export type Token = z.infer<typeof Token>;
export type Nmm = z.infer<typeof Nmm>;
export type Provenance = z.infer<typeof Provenance>;
export type IslIr = z.infer<typeof IslIr>;

/** JSON Schema for non-TS consumers (Pydantic codegen in services/ml). */
export function toJsonSchema(): unknown {
  return z.toJSONSchema(IslIr, { target: "draft-2020-12", unrepresentable: "any" });
}
