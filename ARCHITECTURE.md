# ISL ↔ Hindi/English Communication System — Technical Architecture

**Status:** Design v1.1 (2026-10-19; v1 2026-10-14). v1.1 records the
model and data decisions in §0.1. Builds on
`ISL_Bidirectional_Communication_System_Complete_Blueprint.md`. That document
covers *what* and *why*. This one decides *how*: concrete components,
contracts, data flows, latency budgets and build order.

**Evidence labels used below**
- **[Decision]**: an architectural choice made in this document.
- **[Verify]**: a fact about a third-party tool or dataset, taken from
  recollection or the blueprint. Confirm it before you build on it.
- **[Target]**: an engineering target to measure. It is not a guarantee.

---

## 0. Changes from the blueprint

The blueprint is sound on scope and on being honest about limits. It leaves
eight architectural gaps or weaknesses open. This design resolves them:

| # | Blueprint gap | Resolution in this design |
|---|---------------|---------------------------|
| 1 | Doesn't decide where landmark extraction runs | **On-device, in the browser.** Raw video never leaves the device. Only landmark tensors (~20 KB/s) are streamed. Wins on privacy, bandwidth and latency at the same time. |
| 2 | The Express gateway sits on the real-time hot path, adding an extra network hop and a second session store | **No Express layer.** Next.js handles app/BFF. The browser opens a WebSocket **directly** to the ML service using a short-lived signed ticket. |
| 3 | Train/serve skew: training landmarks come from Python MediaPipe, inference landmarks from JS MediaPipe | **One feature spec package** shared by TS and Python, plus a **parity test**. Training data is extracted with the *same* browser pipeline running headless. |
| 4 | No turn-taking or utterance-segmentation strategy for continuous signing | **Rest-pose detector + explicit "done" control** (big button / key / tap). This gives clean utterance boundaries, and the model only has to handle within-utterance segmentation. |
| 5 | Nothing guarantees meaning is preserved, beyond "validate with experts" | **Phrase-bank-first translation** (validated pairs) with a **constrained generative fallback**. Every output passes a **semantic-invariant check** (negation, question, numbers, names). Generative output is visibly labelled "unverified". |
| 6 | No source of motion data for the avatar | **Same landmark pipeline run over validated reference videos** produces motion clips, which are retargeted to a rigged avatar. One asset pipeline feeds both video and avatar output. |
| 7 | LLM use is unconstrained | LLMs only emit **closed-vocabulary structured output**: `sign_id` must come from the lexicon (enum/tool schema). Out-of-lexicon content falls back to fingerspelling or abstention. |
| 8 | Stack (Vite + Express) differs from the AIVH standard | Next.js App Router + Supabase (Auth/Postgres/Storage) + Vercel. Python/FastAPI stays because the ML ecosystem requires it. |

If the team must stay on Vite + Express (for example, hackathon rules), the
rest of this design is unchanged. Swap `apps/web` for Vite and keep the
direct browser→ML WebSocket.

### 0.1 Model and data decisions (v1.1, 2026-10-19)  **[Decision]**

The build target is a **demonstration**, and the team uses free resources
wherever possible. These choices replace the candidates listed in v1:

| Area | v1 | v1.1 decision | Why |
|---|---|---|---|
| Landmarks | Holistic *or* separate hand/pose/face landmarkers | **MediaPipe Holistic Landmarker** (`@mediapipe/tasks-vision`), one pipeline | One call per frame. The result type includes optional face blendshapes. |
| Sign recognition | Conv+Transformer family, 3–8M params | **PyTorch port of the Google ISLR 2023 1st-place model** (Hoyeol Sohn, MIT licence): dim 192, ~1.8M params, plus our CTC and NMM heads (§4.3) | Best published landmark-only design, and small enough for CPU |
| Training compute | Local RTX 5050 | **Cloud notebooks** (Kaggle / Colab free GPU). The laptop is for quick debugging only. | Avoids long runs on the laptop |
| ASR | Benchmark Whisper-turbo vs IndicConformer vs hosted | **Whisper `small` (multilingual)** via faster-whisper, int8, CPU | One engine for Hindi, English and Hinglish, good enough for a demo. IndicConformer has no English. |
| Embeddings | multilingual-e5 / LaBSE class | **`intfloat/multilingual-e5-base`** (768-d) | Matches the `vector(768)` columns. Hindi and English share one space. |
| LLM fallback | Claude Haiku/Sonnet | **Gemini API, Google AI Studio free tier** (current Flash or Flash-Lite model), behind an `LlmProvider` adapter | No cost for the demo |

**Free-tier constraint.** Google's Gemini API Additional Terms (checked
2026-10-19) say unpaid-service content is used to improve Google's products,
that "human reviewers may read, annotate, and process your API input and
output", and: "Do not submit sensitive, confidential, or personal
information to the Unpaid Services." The terms also prohibit use in clinical
practice. Therefore:
- The free tier is used **only for the demo, with scripted or synthetic
  conversations**. It never sees real patient or passenger conversations.
- Prompts carry **placeholders, not values**. Names, numbers, places and
  times become `{NAME_1}`, `{NUM_1}` and so on before the call, and are
  restored on our server (§7).
- No conversation history is sent on the free tier.
- Before any pilot with real users, and before any healthcare use, the
  adapter moves to a paid tier (open decision, §16).

---

## 1. System context

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│                               USER DEVICE (browser)                          │
│                                                                              │
│  Camera ─► Web Worker: MediaPipe landmarkers ─► Feature encoder (spec v1)    │
│                                │                       │                     │
│                       quality checks             float16 frames              │
│                     (light, framing, fps)              │                     │
│                                                        ▼                     │
│  Mic ─► audio chunks ──────────────────────┐   WebSocket (binary, msgpack)   │
│  Text input ───────────────────────────────┤           │                     │
│                                            │           │                     │
│  Renderer: <video> stitcher | Three.js avatar ◄── ISL-IR playback plan       │
│  Transcript / confidence / correction UI ◄─── hypotheses, translations       │
└────────────────────────────────────────────┼───────────┼─────────────────────┘
                                             │ HTTPS     │ WSS (ticket auth)
                        ┌────────────────────▼───┐   ┌───▼──────────────────────────┐
                        │ Next.js (Vercel)       │   │ ML Service (FastAPI, Python) │
                        │ - UI / SSR             │   │ - Session actor per WS       │
                        │ - Supabase Auth        │   │ - Recognition (ONNX Runtime) │
                        │ - /api/* BFF routes    │──►│ - Translation (phrase bank + │
                        │ - WS ticket minting    │   │   constrained LLM)           │
                        │ - Lexicon admin /      │   │ - ISL planner (text → IR)    │
                        │   review console       │   │ - Whisper ASR, TTS adapter   │
                        └──────────┬─────────────┘   └───┬──────────────┬───────────┘
                                   │                     │              │
                        ┌──────────▼─────────────────────▼──┐   ┌───────▼───────────┐
                        │ Supabase                          │   │ External AI APIs  │
                        │ Postgres (lexicon, phrase bank,   │   │ Gemini (planner / │
                        │  sessions, feedback, models)      │   │  fallback MT)     │
                        │ Storage (sign videos, motion      │   │ TTS (ElevenLabs)  │
                        │  clips, ONNX models)  + CDN       │   │ (see §7)          │
                        └───────────────────────────────────┘   └───────────────────┘

        Offline plane (not on the request path)
        ┌───────────────────────────────────────────────────────────────────┐
        │ Dataset registry ─► headless extraction ─► feature shards ─►      │
        │ training (PyTorch, cloud notebook) ─► eval harness ─► ONNX ─►     │
        │ model registry (model_versions) ─► promoted to ML service         │
        └───────────────────────────────────────────────────────────────────┘
```

### 1.1 Deployable units

| Unit | Tech | Host | Why separate |
|------|------|------|--------------|
| `apps/web` | Next.js App Router, TS, Tailwind, shadcn/ui, Three.js | Vercel | UI, auth, admin console, light BFF |
| `services/ml` | Python 3.11, FastAPI, uvicorn, ONNX Runtime, PyTorch (training only) | Container host with persistent WebSockets (Fly.io / Railway / Render / a GPU box) **[Verify WS + idle-timeout limits]** | Python ML ecosystem, long-lived sessions |
| Supabase | Postgres + Auth + Storage | Supabase | System of record |
| `ml/` (offline) | PyTorch, Playwright (headless extraction) | Cloud notebook GPU (Kaggle / Colab). Laptop RTX 5050 for quick debugging only. | Training and evaluation only |

That is three runtime units. Don't split further until load or team ownership
requires it.

---

## 2. Shared contracts: the spine of the system

Two versioned packages are imported by **both** TypeScript and Python. Most
silent failures in ML products come from contract drift, and these packages
prevent it.

### 2.1 `packages/feature-spec`: landmark → feature contract  **[Decision]**

A single `feature_spec.v1.json` that defines:

```jsonc
{
  "version": "fs-1.0.0",
  "landmarker": { "package": "@mediapipe/tasks-vision", "version": "<pinned>", "task": "HolisticLandmarker", "model": "holistic_landmarker.task", "face_blendshapes": true },
  "target_fps": 25,
  "points": {
    "pose":  { "indices": [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24], "dims": ["x","y","z","vis"] },
    "left_hand":  { "indices": "0..20", "dims": ["x","y","z"] },
    "right_hand": { "indices": "0..20", "dims": ["x","y","z"] },
    "face":  { "indices": "<~40 points: brows, eye contours, lips, nose tip, chin>", "dims": ["x","y","z"] },
    "face_blendshapes": ["browInnerUp","browDownLeft","browDownRight","eyeSquintLeft","eyeSquintRight","jawOpen","mouthPucker","cheekPuff", "..."]
  },
  "normalization": {
    "origin": "shoulder_midpoint",
    "scale": "shoulder_width",
    "handedness": "canonicalize_dominant_to_right",
    "mirror_input": false
  },
  "derived": ["velocity", "hand_to_face_dist", "hand_to_chest_dist", "hand_rel_wrist"],
  "missing": "mask_channel"
}
```

- **Browser** (`feature-spec/ts`) and **training** (`feature-spec/py`) both
  implement `encode(frame) -> Float32Array[D] + mask[D]` against this file.
- **Parity test (CI gate):** a fixed set of 20 reference videos goes through
  the browser encoder (Playwright, headless Chromium) and the Python encoder,
  and outputs must agree within tolerance. **[Decision]** For training
  extraction, prefer **running the browser pipeline headless** over Python
  MediaPipe, because then the train and serve code paths are identical.
- Every model checkpoint records the `feature_spec.version` it was trained
  on. The ML service refuses a session whose spec version doesn't match the
  loaded model.
- **Face blendshapes:** the Holistic Landmarker result has an optional
  `faceBlendshapes` field (per the tasks-vision API reference). Confirm the
  option that enables it in the pinned version **[Verify]**. They are a compact,
  semantically meaningful non-manual-marker (NMM) signal, and they map
  directly onto avatar facial rigs (§6).
- **Approximate size:** about 13 pose + 42 hand + 40 face points × 3 dims,
  plus about 15 blendshapes and derived features, gives ~350 dims. As float16
  at 25 fps that is **~18 KB/s upstream** **[Target]**.

### 2.2 `packages/isl-ir`: the ISL Intermediate Representation  **[Decision]**

The IR is the meeting point of both pipelines. It is **not** a bare gloss
list. It carries meaning, manual tokens, non-manual markers, spatial
references and provenance.

The source of truth is JSON Schema. Zod (TS) and Pydantic (Python) types are
generated from it.

```jsonc
{
  "ir_version": "isl-ir-1.0",
  "utterance_id": "utt_01J...",
  "semantic_frame": {                       // language-neutral meaning
    "speech_act": "statement|question_yn|question_wh|request|command|greeting",
    "polarity": "affirmative|negative",
    "predicate": "GO",
    "roles": { "agent": "SELF", "destination": "HOSPITAL" },
    "time": { "ref": "future", "value": null },
    "quantities": [], "named_entities": []
  },
  "tokens": [                                // ordered manual signs
    { "kind": "sign", "sign_id": "isl_00017", "gloss": "INDEX-1", "locus": null },
    { "kind": "sign", "sign_id": "isl_00042", "gloss": "HOSPITAL" },
    { "kind": "sign", "sign_id": "isl_00105", "gloss": "GO" },
    { "kind": "fingerspell", "text": "RAMESH", "script": "latin" },
    { "kind": "number", "value": 3 }
  ],
  "nmm": [                                   // non-manual markers spanning tokens
    { "type": "headshake", "span": [2, 2] },
    { "type": "brow_raise", "span": [0, 2] }
  ],
  "timing": [ { "token": 0, "start_ms": 0, "end_ms": 520, "confidence": 0.93 } ],   // filled by recognizer
  "provenance": {
    "source": "phrase_bank|constrained_llm|recognizer",
    "phrase_bank_id": "pb_000231",
    "review_status": "validated|unverified",
    "model_version": "rec-0.3.1", "feature_spec": "fs-1.0.0"
  }
}
```

**Rules**
- `sign_id` must exist in the lexicon. This is enforced by schema enum at
  generation time and by DB FK at storage time.
- `semantic_frame` is what the **semantic-invariant check** compares (§4.4,
  §5.5).
- Gloss strings are display-only. Code keys on `sign_id`.

---

## 3. Data model (Supabase Postgres)

```sql
-- ===== Lexicon & language assets =====
create table signs (
  id              text primary key,                 -- 'isl_00042'
  gloss           text not null,                    -- 'HOSPITAL'
  meaning_en      text not null,
  meaning_hi      text not null,
  category        text,                             -- medical, transport, greeting...
  handedness      text check (handedness in ('one','two','either')),
  nmm_required    jsonb default '[]',               -- e.g. ["brow_raise"]
  regional_note   text,
  review_status   text not null default 'draft' check (review_status in ('draft','reviewed','validated')),
  created_at      timestamptz default now()
);

create table sign_aliases (                         -- lookup words → sign (many-to-many, per language)
  sign_id   text references signs(id) on delete cascade,
  lang      text check (lang in ('en','hi')),
  term      text not null,
  primary key (sign_id, lang, term)
);

create table sign_assets (
  id           uuid primary key default gen_random_uuid(),
  sign_id      text references signs(id) on delete cascade,
  kind         text check (kind in ('video','motion_clip','thumbnail')),
  uri          text not null,                       -- Supabase Storage path
  checksum     text not null,
  duration_ms  int,
  signer_id    uuid references signers(id),
  license      text not null,
  provenance   text not null,
  is_primary   boolean default false
);

create table phrase_bank (                          -- VALIDATED bidirectional pairs; the trust anchor
  id              text primary key,                 -- 'pb_000231'
  domain          text,                             -- healthcare, railway, govt, general
  text_en         text,
  text_hi         text,
  isl_ir          jsonb not null,                   -- validated IR (tokens + nmm + frame)
  gloss_key       text not null,                    -- normalized sign_id sequence for recognition lookup
  embedding_en    vector(768),                      -- pgvector, for planner retrieval
  embedding_hi    vector(768),
  slots           jsonb default '[]',               -- templated slots e.g. {name}, {number}, {platform}
  review_status   text not null check (review_status in ('draft','validated')),
  reviewed_by     uuid references reviewers(id),
  reviewed_at     timestamptz
);

-- ===== People & consent =====
create table signers (
  id            uuid primary key default gen_random_uuid(),
  pseudonym     text not null,                      -- never real name in training metadata
  region        text, dominant_hand text,
  consent_scope text[] not null,                    -- {'training','asset_display','research_publication'}
  consent_doc   text not null,                      -- storage path of signed consent
  revoked_at    timestamptz
);
create table reviewers ( id uuid primary key, user_id uuid references auth.users, qualification text );

-- ===== Runtime =====
create table sessions (
  id            uuid primary key default gen_random_uuid(),
  user_id       uuid references auth.users,         -- null = anonymous
  mode          text check (mode in ('single_device','paired','kiosk')),
  domain        text,
  retain_text   boolean default false,              -- user opt-in to keep transcripts
  started_at    timestamptz default now(),
  ended_at      timestamptz
);
create table utterances (
  id              uuid primary key default gen_random_uuid(),
  session_id      uuid references sessions(id) on delete cascade,
  direction       text check (direction in ('isl_to_text','text_to_isl')),
  source_lang     text, target_lang text,
  source_text     text,                             -- null unless sessions.retain_text
  output_text     text,
  isl_ir          jsonb,
  path            text check (path in ('phrase_bank','constrained_llm','abstained')),
  confidence      real,
  latency_ms      jsonb,                            -- per-stage timings
  model_version   text,
  created_at      timestamptz default now()
);
create table feedback (
  id             uuid primary key default gen_random_uuid(),
  utterance_id   uuid references utterances(id) on delete cascade,
  kind           text check (kind in ('correct','wrong_sign','wrong_translation','missing_sign','unnatural')),
  correction     jsonb,
  consent_train  boolean not null default false,
  triage_status  text default 'new'
);

-- ===== ML governance =====
create table datasets ( id text primary key, name text, license text, access_terms text, url text, notes text );
create table recordings (
  id uuid primary key default gen_random_uuid(),
  dataset_id text references datasets(id), signer_id uuid references signers(id),
  uri text, feature_uri text, feature_spec text, label_kind text, labels jsonb, split text check (split in ('train','val','test'))
);
create table model_versions (
  id text primary key,                              -- 'rec-0.3.1'
  kind text check (kind in ('isolated','continuous','translator')),
  feature_spec text not null, artifact_uri text not null,
  train_dataset_refs text[], metrics jsonb, promoted boolean default false, created_at timestamptz default now()
);
```

**RLS:** users read only their own `sessions`, `utterances` and `feedback`.
Lexicon, assets and the *validated* phrase bank are public-read. Writes to
`signs`, `phrase_bank` and `sign_assets` require role `reviewer` or `admin`.
The ML service uses a scoped service role and stays on the server only.

**Splits:** `recordings.split` is assigned **per signer**, never per clip or
frame, and is enforced by a DB check job. This prevents signer leakage.

---

## 4. Pipeline B: ISL video → Hindi/English (real-time)

### 4.1 On-device capture (Web Worker)

```text
getUserMedia(720p, 30fps)
  └─► OffscreenCanvas / VideoFrame ─► Worker
        ├─ HolisticLandmarker (single pipeline: pose + both hands + face + blendshapes)   [Decision]
        ├─ feature-spec encode() → Float16Array + mask
        ├─ quality monitor: luminance, hands-in-frame %, face visible, effective fps
        ├─ rest-pose detector: both wrists below chest line & low velocity ≥ 600 ms  → utterance_end
        └─ batch 5 frames (~200 ms) → postMessage → WS send
```

- **Rest-pose plus an explicit control.** ISL users signal "done" either by
  resting their hands, which is detected automatically, or by tapping a large
  "Send" control or pressing Space. Both emit `utterance.end`. Automatic end
  detection is tunable, and users can switch it off.
- **Mirroring.** The preview is mirrored for comfort. Features are
  **never** mirrored. Handedness is canonicalised in the encoder per the
  spec.
- **Quality gating happens on the client.** If quality fails, the UI
  prompts the user ("Move back, both hands should be visible") *before*
  inference wastes cycles.
- **Fallback for low-end devices.** If the device sustains less than 12 fps
  extraction, reduce to 15 fps and lower the input resolution. Holistic runs
  face, hands and pose together, so the face mesh cannot be dropped on its
  own. If it still fails, show "device not supported". **[Decision]** Do not fall back to
  uploading raw video. That would break the privacy promise.

### 4.2 Transport protocol (WebSocket, msgpack)

```text
Client → Server
  session.start   { ticket, feature_spec, fps, src:"isl", target_lang:"hi"|"en", domain }
  frames          { seq, t0_ms, n, data: <float16 bytes>, mask: <bitset> }
  utterance.end   { seq_last, reason: "rest_pose"|"user" }
  utterance.cancel{ }
  correction      { utterance_id, chosen_rank | free_text }
  ping

Server → Client
  session.ready   { model_version, feature_spec, max_fps }
  hypothesis      { utterance_id, status:"partial", tokens:[{sign_id,gloss,conf}], stable_prefix_len }
  result          { utterance_id, status:"final", isl_ir, text, alternatives:[...3], path, confidence, verified:bool }
  tts             { utterance_id, audio_url | audio_chunk }      (only if requested)
  warning         { code: "low_confidence"|"out_of_vocab"|"fps_drop"|"spec_mismatch" }
  error           { code, retryable }
```

- `seq` is monotonic. The server drops duplicate chunks and reorders within
  a 500 ms window. Gaps are masked, never zero-filled silently.
- **Reconnect:** the client resends `session.start` with `resume_utterance_id`.
  The server keeps the session actor alive for 30 s after disconnect.
- **Auth:** Next.js `POST /api/ml/ticket` validates the Supabase session and
  returns an HMAC-signed ticket `{sid, uid|anon, exp: +60s}`. The ML service
  verifies it with a shared secret. JWTs never go in URLs.

### 4.3 Server: session actor and recognition

One asyncio task per WebSocket. State is a ring buffer (~10 s of features)
plus the current utterance.

```text
frames ─► ring buffer ─► every 200 ms: encoder over last 64-frame window (stride 8)
                              │
                              ├─ Phase 1: isolated classifier head  → top-k signs per window
                              │           + window-level "signing vs transition" score
                              │           → greedy segmenter → token stream
                              │
                              └─ Phase 2: CTC head over full utterance
                                          → prefix beam search
                                          + lexicon constraint
                                          + gloss n-gram LM (built from phrase_bank.gloss_key)
                                          → N-best sign_id sequences
utterance.end ─► final decode ─► translation (§4.4) ─► result
```

**Model** **[Decision]**: a PyTorch port of the 1st-place solution to
Google's Isolated Sign Language Recognition Kaggle competition (2023, Hoyeol
Sohn, TensorFlow original, MIT licence:
https://github.com/hoyso48/Google---Isolated-Sign-Language-Recognition-1st-place-solution).
The layers below are as in the published notebook, with our heads added:

```text
input (T × D)          D ≈ 350 from feature-spec
stem:                  Linear(D→192, no bias) → BatchNorm
2 × [ Conv1DBlock ×3 → TransformerBlock ]
  Conv1DBlock:         Linear expand ×2 (swish) → causal depthwise Conv1D (k=17)
                       → BatchNorm → ECA channel attention → Linear project
                       → dropout 0.2 → residual
  TransformerBlock:    BN → 4-head self-attention → residual
                       → BN → FFN ×2 (swish) → residual
heads:
  isolated:            Linear(384) → masked avg-pool → dropout 0.8 (late start) → Linear(N_signs)
  ctc:                 per-frame Linear(N_signs + 1 blank)
  nmm:                 masked avg-pool → Linear(3 speech_act) + Linear(2 polarity)
```

- **Size:** about 1.8M parameters at dim 192 (estimated from layer sizes).
  Go to dim 256 only if it underfits. It serves on CPU via ONNX Runtime in a
  few ms per window **[Target]**.
- **Causal convolutions** see only past frames, which suits streaming
  partial results.
- **Recipe from the notebook:** RAdam + Lookahead, one-cycle cosine LR,
  weight decay 0.1, label smoothing 0.1, late dropout and AWP adversarial
  weight perturbation from epoch 15.
- **Change from the original:** it keeps 118 lip, eye, nose and hand points
  (x, y only) and drops the pose. We keep shoulders, elbows and wrists,
  because where a sign is made relative to the body carries meaning in ISL.
- **Baseline:** a 2-layer BiGRU on the same features. If it matches the main
  model, the bottleneck is data, not architecture.
- **Demo scope:** the isolated head with the greedy segmenter is enough.
  The CTC head follows in M4.

- Training progression:
  1. Optional pretraining on ASL landmarks (PopSign ASL, CC BY 4.0; the
     Google ISLR data only if its licence allows).
  2. Isolated-sign classification on INCLUDE plus your own recordings.
  3. CTC on synthetic concatenations, with random transition frames,
     speed jitter and hand-drop augmentation.
  4. CTC fine-tuned on real continuous recordings (ISL-CSLTR plus your
     phrase-bank sentences).
- **Why a phrase-bank n-gram LM:** in Phase 1–2 the system's world *is*
  the phrase bank. Biasing decoding toward known-valid sequences sharply
  cuts error rates on in-domain utterances. Keep it as a soft prior with a
  tunable weight, so it does not hard-block novel sequences.
- **NMM channel:** a small auxiliary head predicts utterance-level
  `speech_act` (statement / yes-no question / wh-question) and `polarity`
  from blendshapes plus head-pose features. These feed straight into
  `semantic_frame`, so a headshake-negated sentence is never rendered as
  affirmative.
- **Augmentations** (from the 1st-place notebook): temporal resample
  0.5×–1.5×, left/right flip with hand swap, affine (scale 0.8–1.2, shear
  ±0.15, shift ±0.1, rotation ±30°), temporal and spatial masking of 20–40%,
  plus simulated tracking loss.

### 4.4 Translation: IR → Hindi/English

```text
N-best sign sequences + NMM predictions
        │
        ▼
1. Phrase-bank match: exact/fuzzy gloss_key match (weighted edit distance over sign_ids, slot-aware)
        │ hit with score ≥ τ_pb  ──► validated text_en / text_hi (+ slot fill)     path=phrase_bank, verified=true
        │ miss
        ▼
2. Constrained generation: Gemini Flash / Flash-Lite (free tier for the demo) with
   - input: N-best token sequences (slot values as placeholders) + NMM + domain
     (+ last 3 turns only on a paid tier)
   - output: response schema { text, semantic_frame, used_tokens[], uncertainty }
   - system rule: may not add entities/numbers/negation absent from input
        │
        ▼
3. Semantic-invariant check (deterministic):
   polarity, speech_act, numbers, named entities in output frame == recognized IR
        │ pass ──► path=constrained_llm, verified=false ("unverified" badge in UI)
        │ fail ──► abstain: show recognized signs + "Please repeat / confirm"
```

- Hindi output comes **directly** from the phrase bank or LLM, not from
  English via IndicTrans2. IndicTrans2 stays optional for Hindi↔English
  text normalisation in Pipeline A.
- **Abstention is a feature.** Below a confidence threshold, show the top-3
  interpretations as tappable chips instead of guessing.

### 4.5 Output

The UI shows text, with large type and high contrast, plus a confidence
indicator and a "verified / unverified" badge. TTS is optional. For
`verified` phrases, cache TTS audio per phrase-bank entry so it plays
instantly.

---

## 5. Pipeline A: Hindi/English speech or text → ISL

### 5.1 Flow

```text
Mic (push-to-talk, VAD end) ──► ASR ─┐
Typed text ──────────────────────────┴─► normalize (lang-id, numerals, punctuation, transliteration)
                                              │
                                              ▼
                               Planner step 1: phrase-bank retrieval
                               (pgvector cosine on embedding_{lang} + slot extraction)
                                  │ score ≥ τ  → validated IR (slots filled: names → fingerspell, numbers → number signs)
                                  │ miss
                                  ▼
                               Planner step 2: constrained LLM planner (Gemini Flash / Flash-Lite, free tier for the demo)
                               - response schema: semantic_frame + tokens[] where sign_id ∈ ENUM(lexicon subset)
                               - names / numbers / places / times sent as placeholders, restored after the call
                               - candidate lexicon subset: top-200 signs by alias/embedding match
                               - OOV words → fingerspell token or omit + flag
                                  │
                                  ▼
                               Semantic-invariant check (source frame vs IR frame)
                                  │ pass → IR (verified=false)     │ fail → ask speaker to rephrase / show text only
                                  ▼
                               Playback planner: IR → clip list + transitions + NMM overlays + speed
                                  ▼
                               Renderer (video stitcher | avatar)
```

### 5.2 Speech recognition

- **Push-to-talk by default.** It is more reliable in noisy public spaces
  (railway counters) and avoids continuous mic capture.
- ASR adapter interface: `transcribe(audio, lang_hint) -> {text, lang, confidence, words[]}`.
- **Engine [Decision]:** Whisper `small`, the multilingual model (not
  `small.en`), self-hosted in the ML service via faster-whisper with int8 on
  CPU. MIT licence, no per-call cost.
  - `lang_hint` comes from the Hindi/English toggle on the mic button.
    Without it, Whisper auto-detects. With `hi`, English words are usually
    written in Devanagari, and multilingual-e5 tolerates that.
  - `vad_filter=True`, so Whisper does not invent text from silence.
  - `initial_prompt` lists the active domain's key terms (e.g. "platform",
    "ticket", "दर्द") to improve recognition of in-domain words.
  - Its Hindi accuracy is clearly below the large models. The transcript
    edit step and fuzzy phrase-bank retrieval cover that for the demo.
  - Upgrade path: `large-v3-turbo` on a GPU host. Choose by measured Hindi
    WER on your own recordings.
- Show the transcript to the speaker before signing starts, with an option
  to edit. A wrong transcript is the most common source of wrong signing.

### 5.3 Slot handling (critical for real use)

Phrase-bank entries are templates. For example, `pb_railway_012`: "Platform
{number} is that way". Slot fillers render as:
- `{number}` → number-sign tokens
- `{name}` / `{place}` → fingerspelling, unless the place has a lexicon sign
  (e.g. major cities)
- `{time}` → number + time-unit signs, according to validated patterns

### 5.4 Playback planner

Input is an IR. Output is a `PlaybackPlan`:

```ts
type PlaybackPlan = {
  utterance_id: string;
  items: Array<
    | { kind: "clip"; sign_id: string; asset_uri: string; in_ms: number; out_ms: number }
    | { kind: "fingerspell"; letters: string[] }
    | { kind: "transition"; duration_ms: number }          // crossfade or pose interpolation
  >;
  nmm_overlays: Array<{ type: string; from_item: number; to_item: number }>;  // avatar only
  rate: number;                                             // 0.5–1.5, user controlled
  caption: string;                                          // always shown alongside
  verified: boolean;
};
```

Trim `in_ms`/`out_ms` per asset to remove rest-pose lead-in and lead-out.
That alone makes stitched video look far more natural.

### 5.5 Semantic-invariant check (shared by both pipelines)

A deterministic function `checkInvariants(sourceFrame, outputFrame) -> Violation[]`:

| Invariant | Rule |
|-----------|------|
| Polarity | must match exactly |
| Speech act | must match (statement vs question types) |
| Numbers | multiset equal |
| Named entities | each source entity present (sign or fingerspell) |
| Time reference | past/present/future must match when present in source |

This check is a merge-blocking unit-test target. Each invariant gets
**minimal-pair tests** ("I *am* / *am not* in pain", "Platform 3 / 8").

---

## 6. Sign rendering: video first, avatar second

### Phase 1: validated video stitcher  **[Decision for MVP]**

- Use two `<video>` elements in a double buffer. Preload the next clip. Use
  a 120–180 ms crossfade, trimmed in/out points, a 0.5–1.5× speed control,
  replay, and per-sign step-through.
- Assets are H.264 MP4 plus a WebM fallback, one consistent signer per
  domain set, uniform framing and background. Serve from the Supabase
  Storage CDN.
- Only `validated` signs with `consent_scope ⊇ {asset_display}` are
  eligible.

### Phase 2: avatar driven by extracted motion

```text
Validated reference video
   └─► same headless landmark pipeline (feature-spec) ─► raw keypoints + blendshapes
         └─► smoothing (One-Euro / Savitzky-Golay), outlier repair
               └─► retarget: pose → upper-body IK, hands → finger joint rotations, blendshapes → face morphs
                     └─► motion_clip asset (compact JSON/GLB animation)
                           └─► Three.js + VRM/GLB rig in browser
                                 - SLERP pose interpolation between clips (150–250 ms)
                                 - NMM overlays layered on face/head independent of hand clips
```

- **Why this is the right asset strategy:** a single capture of a validated
  signer produces the video asset *and* the motion clip, with matching
  provenance and consent. No hand-keyframing is needed in Blender. Blender
  is used only for rig prep.
- **Known hard parts:**
  - 2.5D landmark depth makes hand rotations noisy.
  - Self-contact (hand-to-face, hand-to-hand) needs IK contact constraints.
  - Finger occlusion produces gaps.

  Budget review time with ISL users for each clip. Ship avatar output only
  for clips that pass review, and fall back to video otherwise.

### Phase 3: learned motion generation (research track)

The interface stays the same (`PlaybackPlan` → frames). The model replaces
the clip lookup only after it passes intelligibility review. It never sits
on the critical path for the demo.

---

## 7. AI component choices

| Function | Phase 1 choice | Upgrade path | Notes |
|----------|----------------|--------------|-------|
| Landmarks | MediaPipe Holistic Landmarker (web, tasks-vision) | — | Pin version. Measure fps on target devices in M3. |
| Sign recognition | ISLR 1st-place Conv1D+Transformer (PyTorch port, dim 192, ~1.8M params), ONNX Runtime CPU | CTC continuous; dim 256/384; RGB branch for fine handshape if needed | Trained in-house on cloud notebooks (§4.3, §10) |
| ISL→text translation | Phrase bank → Gemini Flash / Flash-Lite constrained fallback (free tier, demo only) | Paid Gemini tier for real users; fine-tuned seq2seq (mT5/IndicBART-class) on iSign/ISLTranslate data, licence permitting (NC) | Invariant check always on |
| Text→ISL planning | Phrase bank (pgvector) → Gemini Flash / Flash-Lite structured output with lexicon enum | Fine-tuned planner on validated pairs | |
| Embeddings | `intfloat/multilingual-e5-base` (768-d), self-hosted on CPU | — | Prefix every input with `"query: "`, including phrase-bank entries |
| ASR | Whisper `small` (multilingual) via faster-whisper, int8, CPU | `large-v3-turbo` on GPU | Choose the upgrade by measured Hindi WER |
| TTS | ElevenLabs (hi + en voices) with per-phrase cache | AI4Bharat Indic TTS self-hosted | Browser `speechSynthesis` as offline fallback |

**LLM guardrails (all calls):**
- Every call goes through an `LlmProvider` adapter (`planIsl()`,
  `translateGloss()`). Switching between Gemini free tier, Gemini paid tier
  or another provider is configuration, not code.
- Structured output via response schema only.
- `temperature` 0.
- Lexicon enum sized at most ~300 per call, filtered by retrieval.
- **Placeholder rule:** names, numbers, places and times are replaced with
  `{NAME_1}`, `{NUM_1}`, `{PLACE_1}` and `{TIME_1}` before the call and
  restored on our server. The invariant check compares the placeholders.
- **Free tier (demo only):** scripted or synthetic conversations only, no
  conversation history, never healthcare with real people (§0.1).
- Free-tier quotas are small and change. Check the live quota in AI Studio,
  and treat a quota error like a timeout (abstain).
- No prompt or response logging for sessions where `retain_text = false`.
- Timeout of 2.5 s, then abstain.

---

## 8. Latency budget  **[Target — measure every stage]**

### ISL → text (from `utterance.end` to text on screen)

| Stage | Budget |
|-------|--------|
| Rest-pose detection hold (or 0 ms if user taps Send) | 600 ms |
| Last chunk upload | 50–100 ms |
| Final CTC decode + beam search | 30–60 ms |
| Phrase-bank match | < 20 ms |
| *(fallback)* constrained LLM | 500–1500 ms |
| Render | < 16 ms |
| **Total: phrase-bank path / LLM path** | **≈ 0.8 s / ≈ 2.2 s** |

Partial hypotheses stream every ~200 ms while signing.

### Text/speech → ISL (from submit to first sign visible)

| Stage | Budget |
|-------|--------|
| ASR (push-to-talk, ≤ 8 s audio, Whisper small int8 on CPU) | 500–1500 ms |
| Planner: phrase bank / LLM | 50 ms / 600–1500 ms |
| Playback plan + first clip start (preloaded/CDN) | 100–300 ms |
| **Total typed: phrase-bank / LLM** | **≈ 0.4 s / ≈ 1.8 s** |

Every `utterances.latency_ms` row stores per-stage timings. Report p50 and
p95, not averages.

---

## 9. Product surfaces and UX architecture

| Surface | Description |
|---------|-------------|
| **Conversation (single device)** | Split screen. The ISL user faces the camera. The hearing user types or speaks. A shared transcript sits in the middle. |
| **Paired devices** | Each party uses their own phone, paired by QR code (6-digit room code). Each device runs only its input direction. This is best for counters and clinics. |
| **Kiosk mode** | Locked domain phrase set (e.g. railway enquiry), auto-reset after idle, no accounts, nothing retained. |
| **Review console** (`/admin`) | ISL reviewers validate signs, assets, phrase-bank entries and feedback items. This is the human-in-the-loop that turns `unverified` into `validated`. |
| **Learn / dictionary** (optional) | Browse lexicon with video/avatar. Cheap to build because it reuses assets. |

**Accessibility requirements:**
- Every action reachable by keyboard and large touch targets.
- No audio-only cues; every sound has a visual.
- Captions always shown alongside signing.
- Adjustable signing speed.
- High-contrast theme.
- Status is never conveyed by colour alone.
- Visual "listening" and "processing" states.

**Disclaimer surface:** a persistent, non-dismissable note in the
healthcare, legal and emergency domains: *"Assistive tool — not a
replacement for a qualified ISL interpreter."*

---

## 10. Offline ML platform

```text
ml/
  datasets/registry.yaml          # dataset id, license, access terms, local path, checksum
  extract/                        # Playwright headless runner using packages/feature-spec/ts
  shards/                         # feature .npz/.parquet per recording (gitignored; synced to Storage)
  splits/                         # signer-disjoint split files (generated, committed)
  models/encoder.py, heads.py     # conv+transformer, classification head, CTC head, NMM head
  train.py  (Hydra/argparse configs)
  eval/
    isolated.py                   # top-1/top-5, per-class P/R, confusion matrix
    continuous.py                 # WER, SER, per-signer breakdown
    semantic.py                   # invariant pass-rate on golden + minimal-pair set
    robustness.py                 # lighting / background / distance / occlusion buckets
    latency.py                    # ONNX per-window ms on target CPU
  export_onnx.py                  # + checksum → model_versions row
```

**Promotion gate** (a script, not a judgement call). A model is promoted
only if **all** of the following hold on the signer-independent test split:
- top-1 (isolated) or WER (continuous) is no worse than the current
  promoted model;
- semantic-invariant pass rate is 100% on the golden set;
- p95 window inference is ≤ 15 ms on the target CPU **[Target]**.

**Compute [Decision]:** training runs on **cloud notebooks**: Kaggle's free
GPU quota first, Google Colab free T4 second, and RunPod/Vast.ai if a paid
GPU is ever needed. The ~1.8M-param model trains in hours. The heavier step
is landmark extraction from video, which is CPU-bound. Run it once in the
cloud and store the feature shards. The RTX 5050 laptop is used only for
quick debugging runs. Blackwell GPUs need a PyTorch build with CUDA 12.8 or
later **[Verify]**.

**Data sources (final selection, 2026-10-19).** The machine-readable source of truth is
`ml/datasets/registry.json`. Per-sign coverage is in `docs/DATASETS.md`, generated by
`npm run gen`. A test keeps both consistent with the lexicon.

| Role | Datasets |
|---|---|
| Train (commercial-OK) | Own consented recordings (**required**). INCLUDE (CC BY 4.0, 29 of our signs, no signer IDs). ISL-CSLTR (CC BY 4.0, sentence videos, needs word segmentation). ISL Common Phrases (CC BY 4.0, Holistic `.npy`, likely 1 signer). ISL Emergency Words (CC BY 4.0, 26 signers, HELP/CALL). |
| Reference only | ISLRTC dictionary: covers 27 of our 29 non-INCLUDE signs, but reuse needs DEPwD permission or a confirmed GODL grant. |
| Pretraining (optional) | PopSign ASL (CC BY 4.0, video only, 1.1 TB). Kaggle `asl-signs` (dataset CC BY 4.0; competition rules not yet read). |
| Excluded | iSign/ISLTranslate (CC BY-NC-SA). CISLR (CC BY-NC). WLASL (C-UDA). ASL Citizen (MSR non-commercial). |

Eight signs have no open training data at all: WAIT, AGAIN, DRINK, STAND, PROBLEM,
QUESTION, LATER, HAVE.

**Licence rule:** weights intended for commercial deployment are trained only
on CC BY data and our own recordings. Non-commercial (NC) datasets are for
experiments and evaluation. Confirm this with legal counsel before any
commercial release.

---

## 11. Security, privacy and safety

| Concern | Control |
|---------|---------|
| Camera video | Never leaves device (landmarks only). Stated in UI. |
| Audio | Sent only on push-to-talk. Processed in memory and discarded. Not stored. |
| Transcripts | Not stored unless `retain_text` opt-in. Kiosk mode never stores. |
| Feedback for training | Separate explicit consent (`consent_train`). |
| Third-party LLM | Placeholders instead of names, numbers, places and times. The Gemini free tier may be reviewed by humans and used for training, so it is limited to demos with scripted or synthetic data. Real-user pilots require a paid tier. |
| Signer data | Pseudonymised. Consent scopes enforced in queries. Revocation removes recordings from future training sets. |
| Auth | Supabase Auth. Anonymous sessions allowed. Short-lived HMAC tickets for WS. |
| Secrets | Server-side only. ML service holds a scoped key. No secrets in client bundles or logs. |
| Logs | Structured, with content fields redacted by default. Log stage timings, model versions and error codes, never utterance text. |
| Abuse | Rate limits per IP/session on ticket minting and LLM paths. Max session duration. |
| Safety | Domain disclaimers. Abstain over guessing. "Unverified" badge on generative output. |

---

## 12. Observability

- **Metrics** (ML service: Prometheus or OpenTelemetry):
  - per-stage latency histograms
  - frames/s received
  - dropped and reordered chunks
  - abstention rate
  - phrase-bank hit rate
  - LLM fallback rate
  - invariant-check failure rate
- **Product analytics** (PostHog): events only, **no content**. Examples:
  `utterance_completed{direction, path, verified, latency_bucket}`,
  `correction_submitted{kind}`, `quality_warning{code}`.
- **Quality loop:** a weekly review of feedback items. Recurring corrections
  become phrase-bank candidates for review, then validated entries, which
  raises the hit rate. **Phrase-bank hit rate is the north-star
  operational metric** for Phases 1–2.

---

## 13. Repository layout (monorepo)

```text
signsetu/
├─ apps/
│  └─ web/                         # Next.js App Router
│     ├─ app/(conversation)/       # single-device, paired, kiosk routes
│     ├─ app/admin/                # review console
│     ├─ app/api/ml/ticket/route.ts
│     ├─ app/api/translate/text/route.ts   # proxies to ML for non-realtime calls
│     ├─ lib/capture/              # worker, landmarker, encoder, rest-pose, quality
│     ├─ lib/ws/                   # typed msgpack client, reconnect, seq
│     └─ lib/render/               # video stitcher, avatar (three.js), playback plan executor
├─ services/
│  └─ ml/                          # FastAPI
│     ├─ app/main.py
│     ├─ app/ws/session_actor.py
│     ├─ app/recognition/          # onnx runtime, windowing, ctc beam search, lm
│     ├─ app/translation/          # phrase bank matcher, llm fallback, invariants
│     ├─ app/planner/              # text→IR retrieval + llm, slots, fingerspell
│     ├─ app/speech/               # asr/tts adapters
│     └─ tests/
├─ packages/
│  ├─ feature-spec/                # feature_spec.v1.json + ts/ + py/ encoders + parity fixtures
│  └─ isl-ir/                      # schema.json → generated zod + pydantic
├─ ml/                             # offline training/eval (see §10)
├─ supabase/migrations/
└─ docs/ (this file, blueprint, ADRs)
```

Tooling: pnpm workspaces + Turborepo for TS, and `uv` for Python with a
lockfile. CI runs on GitHub Actions: typecheck, unit tests, schema codegen
drift check, feature-spec parity test, and invariant tests.

---

## 14. Build order (milestones)

Each milestone ends with a demoable, verifiable result.

| Milestone | Deliverable | Verified by |
|-----------|-------------|-------------|
| **M0 — Contracts** | `feature-spec`, `isl-ir` schemas, DB migrations, WS protocol types; mock ML service returning canned results | Web app runs the full conversation UX against mocks |
| **M1 — Lexicon + phrase bank** | 60–100 signs and 40–60 phrases in 2–3 domains, reviewed by ISL users; video assets recorded with consent | Review console shows all as `validated` |
| **M2 — Text/Speech → ISL (phrase bank path)** | ASR adapter, retrieval planner, slot filling, fingerspelling, video stitcher | Golden set: 100% of phrase-bank inputs render correct validated sequences; p95 typed latency < 600 ms |
| **M3 — Capture + isolated recognition** | Browser extraction, parity test green, own recordings + INCLUDE, isolated classifier, live WS partials | Signer-independent top-1 on MVP vocabulary reported with confusion matrix |
| **M4 — ISL → text (phrase path) + NMM** | Rest-pose segmentation, CTC (synthetic → real), gloss LM, phrase match, polarity/question head, TTS | Phrase-level accuracy on unseen signers; invariant pass rate; p95 end-to-end < 1.5 s |
| **M5 — Constrained generative fallback both ways** | LLM planner/translator with lexicon enum + invariant check + "unverified" badge + abstention UI | Minimal-pair suite 100%; abstention behaves below threshold |
| **M6 — Avatar (Phase 2)** | Motion extraction → retarget → Three.js avatar for reviewed clips | ISL-user intelligibility ratings vs video baseline |

Parallelisation after M0:
- Frontend: M2 renderer, capture UI.
- ML: M3, then M4.
- NLP: M2 planner, then M5.
- Data/eval: M1 and the evaluation harness. This is a continuous role.

---

## 15. Key risks specific to this architecture

| Risk | Mitigation |
|------|------------|
| Browser MediaPipe too slow on low-end Android | Measure in M3 on 2–3 real target devices. Reduced-feature mode. Paired-device mode lets the stronger device take the camera role. |
| Browser vs offline landmark mismatch | Headless-browser extraction for training, plus the parity CI test. |
| Phrase-bank bias suppresses novel utterances | LM weight tuning. Report in-bank vs out-of-bank accuracy separately. Fallback path exists. |
| LLM fallback produces fluent-but-wrong output | Lexicon enum, invariant check, "unverified" badge, abstention. Fallback rate tracked as a metric. |
| Rest-pose segmentation misfires for some signers | Explicit Send control is always available. Hold time is configurable per user. |
| Hosting kills idle WebSockets | Pick a host verified for long-lived WS. 15 s app-level ping. Resumable sessions. |

---

## 16. Open decisions for the team

1. **Target language order:** Hindi-first or English-first for the M2/M4
   demo? This affects which phrase-bank column gets reviewed first.
2. **Domains for M1:** ~~recommend healthcare reception + railway enquiry~~.
   **Decided 2026-10-19: general greetings + basic small questions** for the
   first prototype. It overlaps INCLUDE's Greetings/Pronouns/Places classes and
   the existing reference GIFs. See `docs/VOCABULARY.md`.
3. **ISL reviewers:** identify at least 2 proficient ISL users or linguists
   before M1. M1 cannot complete without them.
4. **Stack override:** **decided 2026-10-19: Next.js + Supabase.** The monorepo
   uses npm workspaces for now (pnpm + Turborepo in §13 can follow).
5. **Gemini tier beyond the demo:** the free tier is demo-only (§0.1).
   Before any pilot with real users, especially in healthcare, decide
   between the paid Gemini tier and a self-hosted open model.
