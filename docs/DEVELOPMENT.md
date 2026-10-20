# MudraAI prototype: developer guide

This is the state of the build after milestone **M0 (contracts) + M1 (vocabulary draft)**.
It covers the general greetings and basic small questions domain.

## Run it

```bash
npm install
npm run dev          # copies signs/ into apps/web/public/signs, then starts http://localhost:3000
```

| Command | What it does |
|---|---|
| `npm test` | Vitest across packages and the web app: golden phrase set, minimal pairs, encoder, segmenter, playback |
| `npm run typecheck` | `tsc` for every package and the web app |
| `npm run build` | Production build of `apps/web` |
| `npm run gen` | Regenerates `packages/isl-ir/schema.json`, `supabase/seed.sql`, `docs/VOCABULARY.md` from the lexicon JSON |

Edit vocabulary only in `packages/lexicon/data/signs.json` and `phrases.json`, then run `npm run gen`.
A test fails if `schema.json` drifts from the zod source.

## Layout

```text
apps/web/                     Next.js App Router UI + BFF
  app/api/translate/text/     POST text → ISL-IR + playback plan (proxy point for services/ml later)
  components/app.tsx          shell: sidebar, language switch, settings dialog
  components/chat/            ChatGPT-style thread, composer (type/speak/Sign), camera dock
  components/teach/           Teach signs view
  lib/app/                    settings (per browser) + shared recogniser state
  lib/capture/                Holistic loader (GPU→CPU fallback), rest-pose segmenter, capture hook
  lib/ml/                     WS protocol types (§4.2) + MockMlSession
  lib/render/                 IR → PlaybackPlan (§5.4)
packages/isl-ir/              IR zod schema, generated JSON Schema, semantic-invariant check (§2.2, §5.5)
packages/feature-spec/        feature_spec.v1.json + TS encoder (§2.1); 449-dim frames at 25 fps
packages/lexicon/             signs + phrase bank data, text→IR planner, signs→text translator
supabase/migrations/          schema + RLS (§3)
supabase/seed.sql             generated lexicon/phrase-bank seed
```

## What is real and what is mocked

| Piece | Status |
|---|---|
| Camera → MediaPipe Holistic → feature encoder → batched frames | Real, on device. GPU delegate with automatic CPU fallback. |
| Rest-pose utterance segmentation + Done button | Real |
| Sign recognition | **Real, few-shot, signer-dependent** (`lib/recognition`, `lib/ml/taught-session.ts`). Teach 3–5 takes per sign with the camera, stored in IndexedDB. Each sign is matched by DTW over wrist path and hand shape. Drop your hands briefly between words, and hold them down ~1.5 s or press Done to end the sentence. "Demo script" is kept as a stage backup. The trained Conv1D+Transformer replaces it behind the same `MlSession` interface. |
| 3D avatar | Restored from the original prototype (`lib/render/avatar.ts`). It follows the clip on screen via Pose + Hand landmarkers, and holds a raised-hand pose for fingerspelling. |
| Signs → Hindi/English (phrase bank, word-by-word fallback, abstain, top-3 alternatives, confirm step) | Real |
| Text → ISL planner (exact/alias, slot fingerspelling, fuzzy match with invariant veto, word-by-word fallback) | Real (TS). The ML service adds multilingual-e5 retrieval and the Gemini constrained fallback. |
| Speech in | Browser Web Speech API, standing in for Whisper small |
| Speech out | Browser speech synthesis |
| Supabase | Migration and seed are ready but not applied, because no project is linked yet. The app reads the bundled lexicon. |

## Applying the database - Sujaysince2007:)

Pick or create the Supabase project first. The migration is not applied anywhere yet.

```bash
npx supabase link --project-ref <ref>
npx supabase db push            # applies supabase/migrations
psql "$DATABASE_URL" -f supabase/seed.sql
```

## Known gaps (next milestones)

- **Assets:** 53 of 58 signs have no single-sign clip. They render as labelled cards
  (21 of 43 phrases do have a whole-phrase clip).
  Import INCLUDE videos (CC BY 4.0) for the 29 INCLUDE-backed signs, and record the 29 others (`docs/VOCABULARY.md`).
- **Licensing:** the reference GIFs come from a repo with no licence. Use them for internal demos only.
- **Review:** every sign and phrase is `draft`. ISL reviewers must confirm gloss order and the Hindi wording.
- **Recogniser:** train on Kaggle/Colab with the INCLUDE subset plus our recordings, using feature_spec fs-1.0.0.
- Holistic runs on the main thread. Move it to a Web Worker (§4.1) when profiling on low-end Android.
