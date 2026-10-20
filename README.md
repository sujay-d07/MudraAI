# MudraAI — Indian Sign Language ↔ Hindi/English Communication System

> **सेतु (setu) = bridge.** An AI-powered, two-way bridge between Indian Sign
> Language (ISL) users and people who speak or write Hindi and English.

| | |
|---|---|
| **Problem domain** | Accessibility · Assistive AI · Indian languages |
| **Directions** | ISL video → Hindi/English text and speech · Hindi/English speech or text → ISL video/avatar |
| **Project status** | **Design complete, implementation starting.** Everything below marked *MVP* or *Planned* is the build target and is not yet implemented. |
| **Detailed design** | [ARCHITECTURE.md](ARCHITECTURE.md) (system design) · [Blueprint](ISL_Bidirectional_Communication_System_Complete_Blueprint.md) (research and problem analysis) |

---

## Contents

1. [The problem](#1-the-problem)
2. [Our solution](#2-our-solution)
3. [How the solution addresses the problem](#3-how-the-solution-addresses-the-problem)
4. [Features](#4-features)
5. [Unique selling points](#5-unique-selling-points-usps)
6. [MVP scope](#6-mvp-scope)
7. [Technical details](#7-technical-details)
8. [Tech stack](#8-tech-stack)
9. [Impact and benefits](#9-impact-and-benefits)
10. [Challenges and mitigation](#10-challenges-and-mitigation)
11. [Economic viability, commercialisation and scalability](#11-economic-viability-commercialisation-and-scalability)
12. [Future scope](#12-future-scope)
13. [Roadmap](#13-roadmap)
14. [Repository structure](#14-repository-structure)
15. [Responsible use](#15-responsible-use)
16. [Research and references](#16-research-and-references)

---

## 1. The problem

Deaf and hard-of-hearing people in India face a communication barrier every
day in essential public services: hospitals, schools, railway stations,
government offices, banks, workplaces and emergency response. They often
have to rely on handwritten notes, family members or guesswork. Qualified
ISL interpreters exist but are very few relative to need, and they are
rarely present at a hospital reception or a railway enquiry counter.

Existing technology does not close this gap:

- **Most tools recognise isolated gestures or fingerspelling, not
  language.** ISL is a full natural language with its own grammar. Meaning
  depends on handshape, movement, location, facial expression, head
  movement and body posture together.
- **Most tools translate in only one direction**, but a conversation needs
  both.
- **Most tools ignore non-manual signals.** A headshake can turn a
  sentence into its negation, and raised eyebrows can turn it into a
  question. A system that misses these can reverse the meaning.
- **Most tools give no signal of confidence.** They guess silently, which
  is dangerous in a clinic or an emergency.
- **Most tools stream raw camera video to a server**, which raises privacy
  concerns in health and government settings.

**The challenge:** build a bidirectional, real-time, privacy-preserving
system that turns Hindi/English speech or text into meaningful ISL, and
continuous ISL signing into accurate Hindi/English text and speech. It must
work across signers, cameras and lighting, and be accessible enough for
everyday use.

---

## 2. Our solution

MudraAI is a web application, usable on a laptop, phone or kiosk, that
lets an ISL user and a hearing person hold a conversation.

```text
   ISL user                                                  Hearing person
 ┌──────────┐   signs to camera                       ┌───────────────────┐
 │  🧏      │ ─────────────────► Recognise ISL ─────► │ Hindi/English text │
 │          │                    + facial/head cues   │ + optional speech │
 │          │                                         │                   │
 │ Watches  │ ◄───────────────── Plan ISL ◄────────── │ Speaks or types   │
 │ signing  │   validated sign       sequence         │ Hindi/English     │
 │ video /  │   video or avatar                       │                   │
 │ avatar   │                                         │                   │
 └──────────┘                                         └───────────────────┘
               shared, meaning-aware ISL representation
```

**Four design choices define the approach:**

1. **Meaning first, not words first.** Both directions pass through a
   shared *ISL Intermediate Representation* (ISL-IR). It captures who did
   what, whether the sentence is a question or a negation, and any numbers,
   names and time. Gloss labels alone don't carry that.
2. **Verified before generated.** The system first matches against a bank
   of phrases that proficient ISL users have reviewed. AI generation fills
   gaps only under strict constraints, and its output is always labelled
   *unverified*.
3. **Video stays on the device.** Body, hand and face landmarks are
   extracted in the browser. Only these numeric keypoints are sent to the
   server; the camera image is not.
4. **Honest uncertainty.** When the system is unsure, it shows its top
   interpretations and asks, instead of guessing.

---

## 3. How the solution addresses the problem

| Requirement in the problem statement | How MudraAI addresses it |
|---|---|
| Translate Hindi/English **speech or text → ISL** | Speech recognition, then text normalisation, then the ISL planner (phrase bank first, constrained AI second), then validated sign video or 3D avatar |
| Translate **continuous ISL → Hindi/English text and speech** | Browser landmark extraction, then a temporal sequence model (CTC decoding for continuous signing), then sentence translation, then text-to-speech |
| Use **computer vision and hand/body pose estimation** | MediaPipe Holistic landmarker: body pose, 21 points per hand and the face in one pass, normalised relative to the signer's body |
| Use **facial-expression analysis** | Face landmarks and expression blendshapes feed a dedicated non-manual-marker model that detects questions and negation |
| Use **temporal sequence modelling** | 1D-convolution + Transformer encoder over landmark sequences, with a CTC head for continuous recognition |
| Use **multilingual NLP** | Hindi and English produced natively, not by translating one into the other. Handles code-mixed input, numbers and names. |
| Use **sign generation such as 3D avatars** | Phase 1: validated video stitching. Phase 2: 3D avatar driven by motion extracted from those same validated videos. |
| Support **contextual sentence-level communication** | Sentence-level IR, recent conversation turns as context, slot-based phrase templates such as "Platform {number}" |
| **Minimise latency** | On-device feature extraction, a small recognition model (~2M parameters) on CPU, live partial results every ~200 ms. Target: under 1 s end-to-end on the verified path. |
| Handle **diverse signing styles and environments** | Signers kept separate between training and test data, augmentation (scale, speed, occlusion, handedness), live checks for lighting and framing |
| Provide **accessible interfaces** | Large targets, keyboard support, captions always on, adjustable signing speed, high contrast, no audio-only cues |
| **Reduce barriers and promote independence** | Paired-device and kiosk modes for counters and clinics. ISL users can initiate, confirm and correct without a third person. |

---

## 4. Features

### 4.1 For ISL users

- **Sign to text and speech.** Sign naturally in front of the camera. Text
  appears live as you sign, and a final sentence appears when you finish.
- **Two ways to finish an utterance.** Rest your hands, or tap a large
  *Send* button or press Space.
- **Confirm or correct.** When unsure, the system offers its top three
  interpretations as tappable options.
- **Watch replies in ISL.** Spoken or typed replies are shown as validated
  sign video, or later as an avatar, with captions alongside.
- **Speed control and replay.** Slow down, replay or step through signs one
  by one.
- **Camera guidance.** Live prompts such as "Move back so both hands are
  visible" or "Lighting too low".

### 4.2 For hearing users

- **Speak or type** in Hindi, English or a mix of both.
- **Edit the transcript** before it is signed, so recognition errors never
  reach the ISL user unnoticed.
- **Read or listen** to the translated reply, with optional text-to-speech
  in Hindi or English.
- **Clear trust signals.** A *Verified* badge marks reviewed phrases and an
  *Unverified* badge marks AI-assisted output.

### 4.3 Conversation modes

| Mode | Use case |
|---|---|
| **Single device** | Split screen on one laptop or tablet between two people |
| **Paired devices** | Each person uses their own phone, connected by QR or a 6-digit room code. Good for clinics and offices. |
| **Kiosk** | Fixed domain phrase set (for example railway enquiry), no login, nothing stored, auto-reset after idle |

### 4.4 For organisations and reviewers

- **Review console.** Proficient ISL users approve signs, sign videos,
  phrase translations and user-flagged corrections.
- **Domain phrase packs.** Healthcare reception, railway enquiry, government
  counters, banking and education.
- **Quality dashboard.** Verified-path hit rate, latency, abstention rate
  and correction trends. The dashboard shows metrics only, never
  conversation content.

---

## 5. Unique selling points (USPs)

1. **True bidirectional conversation in one product.** Both directions
   share one representation, one lexicon and one conversation transcript.
2. **Non-manual-aware.** Facial and head cues are modelled explicitly, so
   questions and negations are not silently lost. Most prototypes use hand
   landmarks only.
3. **Meaning-preservation guarantee.** A deterministic check blocks any
   output whose negation, question type, numbers, names or time reference
   differ from the input.
4. **Verified-first translation.** Reviewed phrases are used first. AI is a
   constrained, clearly labelled fallback, and it cannot invent signs
   outside the lexicon.
5. **Privacy by architecture.** No camera video leaves the device, no
   recordings are kept by default, and kiosk mode stores nothing.
6. **One capture, two outputs.** Each validated recording of a sign
   produces both the playback video and the avatar's motion data, with
   provenance and consent tracked on every asset.
7. **Runs on ordinary hardware.** Small landmark models run on CPU, so no
   GPU is needed for inference and a phone browser is enough.
8. **Built for Indian public services.** Hindi-first, code-mixed input,
   domain phrase packs, and templates for platform numbers, names, times and
   amounts.
9. **Community in the loop.** ISL users validate the lexicon and phrase
   bank, and corrections improve the system over time.

---

## 6. MVP scope

The MVP is deliberately small and honest. It demonstrates reliable
two-way communication within a defined vocabulary. **It does not claim
unrestricted ISL translation.**

| Area | MVP target |
|---|---|
| Vocabulary | 60–100 signs reviewed by ISL users |
| Phrases | 40–60 validated phrase templates across 2–3 domains (recommended: **healthcare reception** and **railway enquiry**) |
| Text/speech → ISL | Typed and spoken Hindi/English, phrase-bank matching, slot filling (numbers, names), fingerspelling, validated sign-video playback |
| ISL → text/speech | Browser landmark capture, live partial results, recognition of supported signs and short sequences, phrase-level translation, question/negation detection, text-to-speech |
| Trust | Confidence display, Verified/Unverified badges, top-3 alternatives, a "not recognised" state |
| Interface | Web app with single-device and paired-device modes |
| Privacy | No video upload, no recordings stored, transcripts kept only on opt-in |

**MVP success criteria** (measured on signers not seen in training):
- 100% correct ISL output for supported phrase-bank inputs (text → ISL).
- Recognition accuracy for supported signs reported with a full confusion
  matrix.
- 100% pass rate on the meaning-preservation tests (minimal pairs such as
  "in pain / not in pain", "Platform 3 / 8").
- p95 latency targets: under 600 ms from typed input to first sign; under
  1.5 s from end of signing to text.

---

## 7. Technical details

> Full specification, including schemas, protocols, the data model and
> latency budgets: [ARCHITECTURE.md](ARCHITECTURE.md).

### 7.1 System architecture

```text
┌──────────────────────── Browser (user device) ───────────────────────────┐
│ Camera → Web Worker: MediaPipe landmarkers → feature encoder → WebSocket   │
│ Mic / text input ────────────────────────────────────────────→ HTTPS      │
│ Video stitcher / Three.js avatar ← playback plan · transcript UI          │
└───────────────┬──────────────────────────────────────┬───────────────────┘
                │ HTTPS                                │ WSS (signed ticket)
      ┌─────────▼──────────┐                 ┌─────────▼───────────────────┐
      │ Next.js (Vercel)   │ ──────────────► │ ML service (FastAPI)        │
      │ UI · auth · admin  │                 │ recognition (ONNX Runtime)  │
      │ WS ticket minting  │                 │ translation · ISL planner   │
      └─────────┬──────────┘                 │ Whisper ASR · TTS adapter   │
                │                            └─────────┬───────────────────┘
      ┌─────────▼────────────────────────────────────────▼──┐   ┌────────────┐
      │ Supabase: Postgres (lexicon, phrase bank, sessions, │   │ Gemini API,│
      │ models) · Storage + CDN (sign videos, motion, ONNX) │   │ TTS API    │
      └─────────────────────────────────────────────────────┘   └────────────┘
```

Three runtime units: the web app, the ML service and Supabase. A separate
offline training plane covers dataset extraction, training, evaluation and
ONNX export.

### 7.2 Pipeline A: Hindi/English → ISL

1. **Input:** typed text, or push-to-talk speech transcribed by Whisper
   `small` (multilingual, self-hosted, CPU). The transcript is shown for
   editing before signing begins.
2. **Normalisation:** language identification, numerals, punctuation and
   transliteration.
3. **ISL planner:**
   1. **Phrase-bank retrieval.** `multilingual-e5-base` embeddings and
      pgvector similarity find a validated phrase template, and slots
      (numbers, names, places, times) are filled in.
   2. **Constrained AI fallback.** Gemini (Google AI Studio free tier for
      the demo) produces structured output in which each sign ID must come
      from the lexicon. Names, numbers, places and times are sent as
      placeholders, never as real values. Unknown names are fingerspelled.
4. **Meaning check.** The input's meaning frame is compared with the
   output's (negation, question type, numbers, names, time).
5. **Playback planner and renderer.** Validated video clips are trimmed and
   crossfaded with speed control. In Phase 2, the avatar uses pose
   interpolation and facial-expression overlays.

### 7.3 Pipeline B: ISL → Hindi/English

1. **On-device capture.** The MediaPipe Holistic landmarker (pose, both
   hands, face and expression blendshapes) runs at 15–30 fps in a Web
   Worker. Lighting and framing checks also run on the
   device.
2. **Feature encoding.** Coordinates are taken relative to the shoulder
   midpoint and scaled by shoulder width, and the dominant hand is
   standardised. Velocities, hand-to-face and hand-to-chest distances, and
   face blendshapes are added. Each frame is about 350 values, sent as
   compact float16 (about 18 KB/s).
3. **Streaming.** Binary WebSocket messages carry sequence numbers for
   ordering and duplicate removal. Interrupted sessions can resume.
4. **Recognition.** A 1D-convolution + Transformer encoder (~2M
   parameters, ONNX Runtime on CPU) produces partial results every ~200 ms.
   At the end of an utterance, CTC beam search runs, constrained to the
   lexicon and biased toward known phrases.
5. **Non-manual head.** A small side model predicts statement vs yes/no
   question vs wh-question, and affirmative vs negative, from facial and
   head features.
6. **Translation.** The recognised sequence is matched against the phrase
   bank, giving verified Hindi/English. If no match is found, Gemini
   generates the sentence under the same constraints. The meaning check then runs. On failure, the
   system abstains and shows the alternatives.
7. **Output.** Text is shown with confidence and a verification badge.
   Optional text-to-speech is cached for verified phrases.

### 7.4 Shared contracts

| Contract | Purpose |
|---|---|
| **`feature-spec`** | One JSON specification of how landmarks become model input, implemented identically in TypeScript (browser) and Python (training). A CI parity test ensures the model sees the same features in training and live use. |
| **`isl-ir`** | The ISL Intermediate Representation: a meaning frame, ordered sign tokens (lexicon sign, fingerspelling, number), facial/head markers with their spans, timing, confidence and provenance. Defined in JSON Schema, with generated Zod (TS) and Pydantic (Python) types. |

Example ISL-IR (illustrative; the sign order must be validated by ISL
users):

```json
{
  "semantic_frame": { "speech_act": "statement", "polarity": "affirmative",
                      "predicate": "GO", "roles": { "agent": "SELF", "destination": "HOSPITAL" } },
  "tokens": [ { "kind": "sign", "sign_id": "isl_00017", "gloss": "INDEX-1" },
              { "kind": "sign", "sign_id": "isl_00042", "gloss": "HOSPITAL" },
              { "kind": "sign", "sign_id": "isl_00105", "gloss": "GO" } ],
  "nmm": [],
  "provenance": { "source": "phrase_bank", "review_status": "validated" }
}
```

### 7.5 Data model (summary)

| Table | Purpose |
|---|---|
| `signs`, `sign_aliases`, `sign_assets` | Lexicon, Hindi/English lookup terms, videos and motion clips with license and provenance |
| `phrase_bank` | Validated bidirectional phrase templates with embeddings and slots. This is the system's trust anchor. |
| `signers`, `reviewers` | Pseudonymised contributors with consent scopes, and qualified reviewers |
| `sessions`, `utterances`, `feedback` | Runtime records. Text is stored only on opt-in. Per-stage latency is recorded. |
| `datasets`, `recordings`, `model_versions` | ML governance: licenses, signer-separated splits, versioned models and metrics |

### 7.6 Machine-learning approach

- **Model:** a PyTorch port of the 1st-place solution to Google's 2023
  Isolated Sign Language Recognition Kaggle competition (Hoyeol Sohn, MIT
  licence). It uses two stages of three causal depthwise Conv1D blocks
  followed by a Transformer block, at dim 192 (~1.8M parameters). We add
  separate heads for isolated signs, continuous CTC decoding and non-manual
  cues. Full layer spec: [ARCHITECTURE.md §4.3](ARCHITECTURE.md).
- **Compute:** trained on free cloud notebook GPUs (Kaggle, Colab), not on
  a laptop.
- **Training progression:**
  1. Optional pretraining on ASL landmarks (PopSign ASL).
  2. Isolated signs (INCLUDE plus our own recordings).
  3. Synthetic concatenated sequences.
  4. Real continuous recordings (ISL-CSLTR plus our phrase set).
- **Datasets and licences:** INCLUDE, ISL-CSLTR and PopSign are CC BY 4.0.
  CISLR and iSign are non-commercial and are used only for research and
  evaluation. Full table: [ARCHITECTURE.md §10](ARCHITECTURE.md).
- **Augmentation:** 0.5×–1.5× speed changes; left/right flip with hand
  swap; scale, shear, shift and rotation; temporal and spatial masking;
  simulated tracking loss.
- **Evaluation:** test signers never appear in training. Metrics are top-1
  and top-5 accuracy, per-class precision and recall, word error rate
  (WER) and sentence error rate (SER), meaning-preservation pass rate,
  robustness buckets (lighting, background, distance, occlusion) and p50/p95
  latency.
- **Model promotion gate:** a new model is deployed only if it beats the
  current one on unseen signers, passes 100% of the meaning-preservation
  tests and meets the latency budget.

### 7.7 Latency targets

These are design targets that will be measured, not claims.

| Path | Target |
|---|---|
| Typed text → first sign (phrase bank) | ≈ 0.4 s |
| Typed text → first sign (AI fallback) | ≈ 1.8 s |
| End of signing → text (phrase bank) | ≈ 0.8 s |
| End of signing → text (AI fallback) | ≈ 2.2 s |
| Live partial results while signing | every ~200 ms |

---

## 8. Tech stack

| Layer | Technology | Role |
|---|---|---|
| **Frontend** | Next.js (App Router), React, TypeScript, Tailwind CSS, shadcn/ui | Conversation UI, admin/review console, accessibility |
| **Vision (on device)** | MediaPipe Tasks Vision (Holistic Landmarker), Web Workers, WebGL/WebGPU | Real-time landmark extraction without uploading video |
| **3D rendering** | Three.js, glTF/GLB, VRM rigs, Blender (rig preparation) | ISL avatar (Phase 2) |
| **Real-time transport** | WebSocket + MessagePack (binary) | Streaming landmark frames and live results |
| **ML service** | Python 3.11, FastAPI, Uvicorn, ONNX Runtime | Recognition, translation, planning |
| **Training** | PyTorch, NumPy, scikit-learn, Playwright (headless feature extraction); Kaggle / Colab GPU notebooks | Model training and evaluation |
| **Language AI** | Gemini API (Google AI Studio free tier for the demo) through structured outputs, behind a provider adapter; `intfloat/multilingual-e5-base` embeddings | Constrained planning, translation fallback and phrase-bank retrieval |
| **Speech** | ASR: Whisper `small` (multilingual) via faster-whisper on CPU. TTS: ElevenLabs (Hindi and English) with a browser `speechSynthesis` fallback. | Speech in and speech out |
| **Indic NLP** | AI4Bharat IndicTrans2 (optional, for Hindi↔English text normalisation) | Text-language support |
| **Database and auth** | Supabase (PostgreSQL, pgvector, Auth, Row-Level Security, Storage + CDN) | Lexicon, phrase bank, sessions, assets |
| **Hosting** | Vercel (web); container host with persistent WebSockets for the ML service | Deployment |
| **Observability** | OpenTelemetry/Prometheus metrics; PostHog for product analytics (no conversation content) | Latency, quality and usage |
| **Engineering** | pnpm + Turborepo, `uv` (Python lockfile), GitHub Actions CI | Monorepo, reproducible builds |

---

## 9. Impact and benefits

### 9.1 Social impact

- **Independence and dignity.** Deaf and hard-of-hearing people can handle
  routine interactions themselves, such as asking for directions,
  registering at a clinic or making a counter enquiry, without depending on
  family members as intermediaries.
- **Access to essential services.** Better communication at hospital
  reception, pharmacies, railway counters, police help desks and government
  offices lowers the risk of misunderstandings with real consequences.
- **Education and employment.** Teachers, classmates, colleagues and
  employers get a practical way to communicate. That supports inclusive
  classrooms and workplaces.
- **Recognition of ISL as a language.** Treating ISL grammar, facial
  expression and community validation as first-class reinforces ISL as a
  language, not a set of gestures.
- **Learning and awareness.** The validated lexicon and replayable signing
  double as a learning tool for hearing people.
- **Community participation.** ISL users are reviewers and data
  contributors, not just end users. Their consent and credit are tracked on
  every asset.

### 9.2 Governmental benefits

- **Supports legal accessibility obligations.** The Rights of Persons with
  Disabilities Act, 2016 requires accessible services and information. The
  system helps public bodies provide a first level of accessibility at
  scale.
- **Aligned with national programmes:**
  - The Accessible India Campaign (Sugamya Bharat Abhiyan).
  - The ISL standardisation and promotion work of ISLRTC.
  - NEP 2020's emphasis on ISL in education.
  - Digital India / Bhashini's goal of language-inclusive digital services.
- **Deployable at government touchpoints:** railway and metro stations,
  hospitals, Common Service Centres, passport and Aadhaar centres,
  emergency help desks and courts' facilitation counters. In
  high-stakes settings it complements interpreters and does not replace
  them.
- **Privacy-preserving by design.** No video upload and no recording
  retention make adoption easier in public institutions handling sensitive
  citizen interactions.
- **Builds national language infrastructure.** A validated, consented,
  provenance-tracked ISL lexicon and phrase bank is a reusable public asset
  that could be shared with ISLRTC and the research community, subject to
  licensing.

### 9.3 Environmental benefits

These are modest but real:
- **Low compute footprint.** Small CPU-based landmark models replace
  GPU-heavy video models for inference. Verified-phrase lookups need no
  large-model call at all.
- **Minimal data transfer.** Streaming ~18 KB/s of landmarks instead of
  video cuts network and data-centre load by orders of magnitude.
- **Fewer trips.** Remote and paired-device use can reduce repeat visits
  and travel caused by failed communication at service counters.
- **Runs on existing hardware.** Phones, laptops and existing kiosks are
  enough, so no specialised devices (sensor gloves, depth cameras) need to
  be manufactured.

### 9.4 Benefits by stakeholder

| Stakeholder | Benefit |
|---|---|
| ISL users | Independence, faster service, fewer misunderstandings, privacy |
| Hearing staff (clinic, counter, teacher) | A practical way to communicate without prior ISL knowledge |
| Interpreters | Routine interactions are handled, which frees their time for high-stakes and complex sessions |
| Institutions | Accessibility compliance, better service quality, low deployment cost |
| Researchers | Contract-driven, reproducible pipelines, and a consented, provenance-tracked dataset |

---

## 10. Challenges and mitigation

| Challenge | Why it matters | Mitigation |
|---|---|---|
| **Scarce continuous ISL data** | Isolated sign datasets cannot teach sentence-level behaviour | Use INCLUDE, CISLR and ISLTranslate after license checks. Record our own consented phrase-set data in deployment conditions. Correction loop from users who opt in. |
| **ISL grammar is more than glosses** | Word-for-word mapping produces wrong or unnatural ISL | Meaning-level IR with facial/head markers. Validated phrase bank. Review by ISL users and linguists. |
| **Loss of meaning (negation, questions, numbers)** | Fluent but reversed output is dangerous | Dedicated non-manual model, deterministic meaning-preservation check, abstention, minimal-pair test suite |
| **AI hallucination** | An LLM may invent signs or facts | Closed lexicon enforced through structured output, temperature 0, Unverified badge, meaning check, fallback-rate monitoring |
| **Different signers and regional variation** | Models overfit to familiar signers | Signers kept separate between training and test, diverse recruitment, augmentation, regional variants in the lexicon, per-signer reporting |
| **Lighting, background, occlusion** | Landmark tracking fails | On-device quality checks with guidance, missing-data masks, robustness testing by condition |
| **Low-end devices** | Browser landmark extraction may be slow | Reduced-feature mode (blendshapes only, 15 fps). In paired mode the stronger device takes the camera role. Benchmark on real target phones. |
| **Mismatch between training and live features** | Browser and Python MediaPipe can differ | A shared feature-spec package, headless-browser extraction for training data, CI parity test |
| **Rigid stitched-video signing** | Clip boundaries look unnatural | Trimmed in/out points and crossfades now. Avatar with pose interpolation and facial overlays in Phase 2, each clip reviewed by ISL users. |
| **Utterance boundaries** | Continuous signing has no natural "enter key" | Rest-pose detection plus an explicit Send control. Hold time adjustable per user. |
| **Latency** | Slow translation breaks conversation | On-device features, small CPU models, live partial results, phrase-bank fast path, per-stage p95 monitoring |
| **Privacy** | Camera, audio and health conversations are sensitive | No video upload, audio processed in memory only, opt-in text retention, pseudonymised signers, Row-Level Security, logs without content |
| **Free-tier AI terms** | Google may have humans review and train on free-tier Gemini prompts, and the terms forbid sensitive data and clinical use | Free tier used only for the demo with scripted data. Placeholders replace names, numbers, places and times. Real-user pilots move to a paid tier through the provider adapter. |
| **Dataset licensing** | Assets may not be reusable | A dataset registry records license and terms. Production weights use only CC BY data (INCLUDE, ISL-CSLTR, PopSign) and our own recordings. Non-commercial sets (CISLR, iSign) are for research only. ISLRTC material is used only as a validation reference unless its terms allow more. |
| **Overclaiming** | Users may trust it beyond its scope | Published vocabulary scope, Verified/Unverified badges, domain disclaimers ("not a replacement for an interpreter") |
| **Hosting limits** | Free tiers may drop WebSockets or sleep | A host verified for long-lived WebSockets, app-level keepalive, resumable sessions |

---

## 11. Economic viability, commercialisation and scalability

### 11.1 Cost structure

| Cost driver | Why it stays low |
|---|---|
| Video processing | Runs on the user's device at zero server cost |
| Recognition inference | A ~2M-parameter model on CPU. No GPU servers needed. |
| Speech input | Self-hosted Whisper `small` on CPU. No per-call cost. |
| Translation | The phrase-bank path is a database lookup. LLM calls happen only on fallback: free tier for the demo, paid tier for real deployments. Phrase-bank coverage grows over time. |
| Speech output | TTS for verified phrases is generated once, cached and reused |
| Bandwidth | Landmarks (~18 KB/s) instead of video streams |
| Infrastructure | Managed services (Vercel, Supabase) and one small container for the ML service at MVP scale |

The **unit economics improve with use.** Each reviewed correction moves
traffic from the paid AI fallback onto the near-free verified path.

### 11.2 Revenue and deployment models

| Segment | Offering | Model |
|---|---|---|
| **Government and PSUs** (railways, hospitals, CSCs, municipal offices) | Kiosk and counter deployments with domain phrase packs | Per-site annual licence or tender; deployment and support contracts |
| **Hospitals and clinics** | Reception and pharmacy packs, paired-device mode | Per-location subscription |
| **Enterprises** (banks, telecom, retail, BPO) | Customer-facing counters, workplace inclusion for Deaf employees | Per-seat or per-branch subscription; tied to accessibility and DEI compliance |
| **Education** | Classroom and school-office use, learning mode | Institutional licence; free tier for special schools |
| **Individuals** | Personal app | Free core use; optional premium features |
| **Developers and partners** | Recognition and planning APIs, embeddable widget | Usage-based API pricing |
| **CSR and grants** | Sponsored deployments in underserved areas | CSR funding (Companies Act Schedule VII covers disability-related initiatives) and accessibility grants |

**Principle:** basic communication for individual ISL users stays free.
Institutions that are required, or want, to provide accessibility pay for
deployment, domain packs and support.

### 11.3 Scalability

- **Technical:**
  - The ML service is stateless apart from one in-memory actor per session,
    so it scales horizontally behind a load balancer with sticky
    WebSockets.
  - Inference cost grows only with active signing sessions, not with video
    resolution.
  - Static assets are served from a CDN.
- **Vocabulary:** new domains are added as **phrase packs** (signs, assets
  and validated templates) through the review console. Adding one needs no
  code changes.
- **Linguistic:** regional sign variants are first-class lexicon entries.
  The same architecture can extend to other Indian languages (Marathi,
  Tamil, Bengali and so on) on the spoken side by adding ASR, TTS and phrase
  columns.
- **Geographic:** the contracts (feature spec, IR) are language-agnostic.
  Other sign languages could use the same platform with their own lexicons
  and models.
- **Operational:** a promotion gate, model registry and per-stage metrics
  allow safe, measurable updates as usage grows.

---

## 12. Future scope

- **Open-vocabulary continuous translation** trained on larger,
  naturally signed sentence corpora.
- **Learned sign-motion generation** for natural, co-articulated avatar
  signing, introduced only after it passes intelligibility review.
- **Richer non-manual and spatial grammar:** role shift, spatial
  references, classifier constructions and mouthing.
- **On-device inference** via ONNX Runtime Web or WebGPU for full offline
  operation in low-connectivity areas.
- **More spoken languages** (Marathi, Tamil, Telugu, Bengali and others)
  through Indic ASR/TTS and Bhashini integration.
- **Fingerspelling recognition** for names and terms outside the
  vocabulary.
- **Emergency mode:** a pre-validated phrase set for 112, ambulance and
  police interactions, built and validated with emergency services.
- **AR and wearables:** captions and avatar overlays on smart glasses.
- **Video-call integration:** live ISL captions and avatar replies in Meet,
  Teams and Zoom.
- **Learning platform:** ISL courses for hearing people built from the
  validated lexicon.
- **Open dataset contribution:** release consented, licensed data and
  benchmarks to the ISL research community in partnership with ISLRTC and
  academic labs.
- **Multi-party and group settings:** classrooms and meetings with several
  signers.

---

## 13. Roadmap

| Milestone | Deliverable | Verified by |
|---|---|---|
| **M0: Contracts** | Feature spec, ISL-IR schema, DB migrations, WebSocket protocol, mock ML service | Full conversation UI runs end-to-end on mocks |
| **M1: Lexicon and phrase bank** | 60–100 signs and 40–60 phrases, reviewed, with consented video assets | All entries `validated` in the review console |
| **M2: Text/speech → ISL** | ASR, phrase-bank planner, slots, fingerspelling, video stitcher | Golden-set correctness 100%; p95 latency under 600 ms |
| **M3: Capture and isolated recognition** | Browser extraction, parity test, isolated-sign classifier, live partial results | Accuracy on unseen signers with a confusion matrix |
| **M4: ISL → text/speech** | Utterance segmentation, CTC, question/negation detection, phrase translation, TTS | Phrase accuracy on unseen signers; p95 under 1.5 s |
| **M5: Constrained AI fallback** | LLM planner and translator, meaning check, abstention UI | Minimal-pair suite 100% |
| **M6: 3D avatar** | Motion extraction → retargeting → Three.js avatar | Intelligibility ratings by ISL users vs the video baseline |

---

## 14. Repository structure

This is the planned layout. See [ARCHITECTURE.md §13](ARCHITECTURE.md).

```text
MudraAI/
├─ apps/web/            # Next.js app: conversation modes, admin console, capture, renderer
├─ services/ml/         # FastAPI: WebSocket sessions, recognition, translation, planner, speech
├─ packages/
│  ├─ feature-spec/     # landmark → feature contract (TS + Python) + parity fixtures
│  └─ isl-ir/           # ISL Intermediate Representation schema → Zod + Pydantic
├─ ml/                  # offline extraction, training, evaluation, ONNX export
├─ supabase/migrations/ # database schema and RLS policies
└─ docs/                # architecture, blueprint, decision records
```

---

## 15. Responsible use

- MudraAI is an **assistive communication tool**. In healthcare, legal
  and emergency settings it **does not replace a qualified ISL
  interpreter**, and the app says so in those domains.
- The supported vocabulary and phrase set are published. Results outside
  that scope are marked *Unverified*.
- Sign content is validated by proficient ISL users. Contributors give
  informed consent, and they can revoke it.
- Reported metrics always state the dataset, the signer split and the test
  conditions.

---

## 16. Research and references

> Repository and dataset descriptions summarise their authors' public
> claims. Licenses, access terms and reported metrics must be confirmed
> before use. See the [Blueprint](ISL_Bidirectional_Communication_System_Complete_Blueprint.md)
> §8 for a detailed audit of each project.

### Datasets and corpora

- **ISLTranslate**: continuous ISL–English translation dataset (~31k
  sentence/phrase pairs reported). Paper:
  https://aclanthology.org/2023.findings-acl.665/ · Repo:
  https://github.com/Exploration-Lab/ISLTranslate
- **CISLR**: word-level ISL recognition corpus (~4.7k words). Paper:
  https://aclanthology.org/2022.emnlp-main.707/ · Repo:
  https://github.com/Exploration-Lab/CISLR
- **INCLUDE (AI4Bharat)**: isolated ISL sign dataset. Repo:
  https://github.com/AI4Bharat/INCLUDE
- **ISL-CSLTR**: continuous ISL dataset, 100 sentences, 700 videos, 7
  signers, CC BY 4.0: https://data.mendeley.com/datasets/kcmpdxky7p/1
- **iSign**: ISL benchmark (includes ISLTranslate), 100k+ video–sentence
  pairs with poses, CC BY-NC-SA 4.0:
  https://huggingface.co/datasets/Exploration-Lab/iSign
- **PopSign ASL v1.0**: isolated ASL signs, CC BY 4.0 (pretraining only)
- **Google ISLR (`asl-signs`)**: ASL landmark sequences from MediaPipe
  Holistic, Kaggle competition data (licence to be confirmed):
  https://www.kaggle.com/competitions/asl-signs/data
- **ISH-NEWS**: continuous ISL sentence dataset with a Transformer baseline
  (2026): https://www.nature.com/articles/s41598-026-60893-0
- **ISLRTC dictionary**: official ISL dictionary (Indian Sign Language
  Research and Training Centre): https://divyangjan.depwd.gov.in/islrtc/ ·
  Usage terms: https://islrtc.nic.in/faq/

### Related systems studied

- Ishaara: https://github.com/chetx27/ishaara-isl
- Continuous ISL Translator (ST-GCN + Transformer + CTC): https://github.com/Sid-V5/isl-translator
- VOXIS: https://github.com/Swayamjain1240/Voxis
- Bidirectional ISL translator: https://github.com/Kshubh01/indian-sign-language-translator
- BiLSTM + LLM ISL translation: https://github.com/reubenjrouse/indian-sign-language-translation
- ISL Bridge (fingerspelling): https://github.com/ShridaliSingh/ISL_Bridge
- ISL detection with LSTM: https://github.com/sanskreate/ISL-detection-with-LSTM
- Ishaara AI: https://github.com/Viv696969/Ishaara_Ai-ISL-Translator
- ISL-Translator: https://github.com/avinash064/ISL-Translator
- HWGATE translator: https://github.com/nav-in27/sign-language-translator-using-HWGATE
- Bidirectional ISL Translator: https://github.com/rakshitad22/Bidirectional-ISL-Translator
- AI4Bharat ASSIST / sign-language project: https://github.com/AI4Bharat/sign-language.ai4bharat.org

### Tools and models

- Google ISLR 1st-place solution (base of our recognition model, MIT):
  https://github.com/hoyso48/Google---Isolated-Sign-Language-Recognition-1st-place-solution
- OpenAI Whisper / faster-whisper: https://github.com/openai/whisper ·
  https://github.com/SYSTRAN/faster-whisper
- multilingual-e5-base: https://huggingface.co/intfloat/multilingual-e5-base
- Gemini API terms (free vs paid data use): https://ai.google.dev/gemini-api/terms
- AI4Bharat IndicTrans2: https://github.com/AI4Bharat/IndicTrans2
- MediaPipe (Google AI Edge): https://ai.google.dev/edge/mediapipe/solutions/guide
- ONNX Runtime: https://onnxruntime.ai/
- Three.js: https://threejs.org/
- Supabase: https://supabase.com/docs
- Bhashini (National Language Translation Mission): https://bhashini.gov.in/

### Policy context

- Rights of Persons with Disabilities Act, 2016 (India)
- Accessible India Campaign (Sugamya Bharat Abhiyan)
- National Education Policy 2020 (provisions on ISL standardisation and use)
- Indian Sign Language Research and Training Centre (ISLRTC)

### Background techniques

- Connectionist Temporal Classification (CTC): Graves et al., ICML 2006
- Spatial-Temporal Graph Convolutional Networks (ST-GCN): Yan et al., AAAI 2018
- Transformer: Vaswani et al., NeurIPS 2017
- Landmark-based sign recognition with lightweight Conv/Transformer models
  (for example the top solutions in Google's 2023 Isolated Sign Language
  Recognition Kaggle competition)

---

<p align="center"><i>Built so that every conversation at every counter can include everyone.</i></p>
