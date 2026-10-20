// POST /api/translate/text — Hindi/English text → ISL-IR + playback plan.
// Runs the TS phrase-bank planner in-process today; becomes a proxy to services/ml once it exists (ARCHITECTURE.md §13).
import { planText } from "@mudraai/lexicon";
import { z } from "zod";
import { toPlaybackPlan } from "@/lib/render/playback";

const Body = z.object({ text: z.string().trim().min(1).max(500) });

export async function POST(req: Request) {
  const t0 = performance.now();
  const parsed = Body.safeParse(await req.json().catch(() => null));
  if (!parsed.success) return Response.json({ error: "text must be 1–500 characters" }, { status: 400 });

  try {
    const result = planText(parsed.data.text);
    const plan = result.kind === "plan" ? toPlaybackPlan(result.ir, result.phrase?.en ?? parsed.data.text, result.phrase?.gif ?? null) : null;
    const latency_ms = Math.round(performance.now() - t0);
    // Log the path and timing only; never the user's text (§11 privacy).
    console.info(JSON.stringify({ evt: "translate.text", match: result.kind === "plan" ? result.match : "abstain", latency_ms }));
    return Response.json({ result, plan, latency_ms });
  } catch (e) {
    console.error(JSON.stringify({ evt: "translate.text.error", message: e instanceof Error ? e.message : "unknown" }));
    return Response.json({ error: "translation failed" }, { status: 500 });
  }
}
