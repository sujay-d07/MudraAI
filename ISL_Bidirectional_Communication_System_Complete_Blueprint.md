# Indian Sign Language (ISL) ↔ English/Hindi Intelligent Communication System

## Complete Project Research, High-Level Architecture, Technical Design, Existing Projects, Datasets, and Implementation Plan

**Document purpose:** A consolidated technical planning document for a
bidirectional Indian Sign Language (ISL) communication system. It
combines the project problem statement, architecture, proposed stack,
technical pipelines, existing open-source projects, datasets,
evaluation, deployment, risks, and implementation roadmap.

**Status:** Research and design blueprint. Repository descriptions and
reported metrics are claims made by their authors unless independently
reproduced. Verify current code, model weights, licenses, dataset
access, and performance before adoption.

------------------------------------------------------------------------

# 1. Executive Summary

The project aims to reduce communication barriers between people who use
Indian Sign Language (ISL) and people who primarily communicate through
spoken or written Hindi and English. The intended system supports two
directions:

1.  **Hindi/English → ISL:** Accept typed text or speech, infer the
    intended meaning, produce an ISL-oriented representation, and render
    a validated sign sequence using video clips or a 3D avatar.
2.  **ISL → Hindi/English:** Capture continuous signing using a camera,
    analyze hand configurations and movement, body pose, facial/head
    cues and temporal context, infer a signed utterance, translate it
    into natural Hindi or English, and optionally synthesize speech.

The project must not be reduced to static hand-gesture classification.
ISL is a natural language, and meaning can depend on coordinated manual
and non-manual signals, spatial relationships, movement, discourse
context and grammar. A classifier that maps one frame to a label is not
a general ISL translator.

## Recommended core strategy

-   Build two translation pipelines around a **shared but linguistically
    appropriate intermediate representation**.
-   Begin with a tightly defined vocabulary and validated phrases so the
    team can deliver a credible working MVP.
-   Use pretrained landmark extraction and a lightweight temporal
    recognition baseline before attempting larger end-to-end video
    models.
-   Begin sign generation with validated video or curated avatar clips;
    retain a generic motion-generation interface for future upgrades.
-   Keep the application backend separate from Python ML inference.
-   Validate linguistic correctness with proficient ISL users and/or
    qualified ISL linguists.
-   Evaluate signer-independent performance, sentence meaning, latency,
    robustness and user experience---not only frame accuracy.

## Main technical risk

The hardest part is obtaining and using suitable, licensed,
linguistically reliable ISL data---especially aligned continuous video
and sentence-level translations---and ensuring that the system preserves
intended meaning in both directions.

------------------------------------------------------------------------

# 2. Problem Statement

**Indian Sign Language ↔ English/Hindi Intelligent Communication
System**

Communication between individuals who use Indian Sign Language (ISL) and
people who primarily communicate through spoken Hindi or English remains
a significant accessibility challenge across essential public services,
including healthcare, education, railway stations, government offices,
workplaces, and emergency response. Existing solutions often focus on
isolated gesture recognition, limited vocabularies, or one-way
translation, failing to capture the linguistic complexity of continuous
sign language communication. ISL conveys meaning through coordinated
hand configurations, movement trajectories, spatial positioning, facial
expressions, and body posture, requiring more sophisticated
interpretation than conventional gesture classification. The challenge
is to develop an AI-powered, bidirectional communication system that
translates Hindi/English speech or text into meaningful ISL
representations and converts continuous ISL signing captured through a
camera into accurate Hindi/English text and speech. The system should
integrate computer vision, hand and body pose estimation,
facial-expression analysis, temporal sequence modelling, sign-language
recognition, multilingual natural language processing, and
sign-generation mechanisms such as animated 3D avatars. It should
support contextual sentence-level communication, minimize translation
latency, accommodate diverse signing styles and environmental
conditions, and provide accessible interfaces for everyday use. The
ultimate objective is to reduce communication barriers, promote
independence, and enable more inclusive, reliable interactions between
ISL users and the wider hearing population.

## 2.1 Project goals

-   Support two-way communication between ISL users and Hindi/English
    speakers.
-   Recognize supported signs and, progressively, continuous
    sentence-level signing.
-   Preserve meaning, negation, questions, quantities, names, temporal
    relationships and relevant non-manual information.
-   Generate readable Hindi/English text and optional speech.
-   Render supported ISL sequences using validated video assets or an
    animated avatar.
-   Minimize interaction latency and provide partial/final result
    states.
-   Work across different signers, camera positions, lighting and
    backgrounds.
-   Provide accessible controls and correction mechanisms.
-   Protect user privacy and minimize retention of camera/audio
    recordings.

## 2.2 Non-goals for the first version

-   Claiming unrestricted translation of arbitrary ISL sentences.
-   Claiming that a gloss sequence is equivalent to a complete ISL
    grammatical representation.
-   Generating arbitrary natural ISL animation without validated data.
-   Using the system as a replacement for qualified interpreters in
    high-stakes healthcare, legal or emergency situations.
-   Treating an LLM-generated sequence of sign labels as linguistically
    correct without review.

------------------------------------------------------------------------

# 3. Scope and Phased Product Definition

## Phase 1 --- Functional MVP

Proposed scope: - A defined inventory of approximately 50--100 carefully
selected signs and useful phrases. - Typed Hindi/English input. - Speech
input with speech-to-text. - Curated video or avatar output for
supported phrases. - Camera-based recognition of supported signs and
short sequences. - Hindi/English text output and optional
text-to-speech. - Confidence indicators, replay, correction and graceful
"not recognized" states. - A simple web interface.

This vocabulary size is an engineering target, not a claim of general
language coverage.

## Phase 2 --- Contextual and continuous translation

-   Continuous video rather than only isolated sign clips.
-   Temporal models that account for transitions and sign boundaries.
-   Sentence-level translation into natural Hindi or English.
-   Better handling of facial/head/body cues.
-   Signer-independent testing.
-   Better sign ordering, transitions and grammatical representation.

## Phase 3 --- Advanced system

-   Broader vocabulary and more open-ended sentence handling.
-   Improved generalization across signers and regional variation.
-   Natural connected avatar signing.
-   Domain-specific phrase sets for healthcare, education, railways and
    public services.
-   On-device or hybrid inference.
-   Expanded robustness, accessibility and privacy evaluation.

**Important distinction:** a fixed-vocabulary recognizer is not an
open-vocabulary continuous ISL translator. State the implemented scope
honestly in the demo and report.

------------------------------------------------------------------------

# 4. High-Level Architecture

``` text
                         ┌────────────────────────────┐
                         │ React + Vite Web Client    │
                         │ Camera / Mic / Text / UI   │
                         │ Transcript / Avatar        │
                         └─────────────┬──────────────┘
                                       │ REST + WebSocket
                         ┌─────────────▼──────────────┐
                         │ Node.js + Express API      │
                         │ Auth / Sessions / Routing  │
                         │ Validation / Orchestration │
                         └─────────────┬──────────────┘
                                       │ Internal API
                         ┌─────────────▼──────────────┐
                         │ Python + FastAPI ML Layer  │
                         └─────────────┬──────────────┘
                                       │
                 ┌─────────────────────┴─────────────────────┐
                 │                                           │
    ┌────────────▼───────────┐                 ┌─────────────▼──────────┐
    │ A. Hindi/English → ISL  │                 │ B. ISL → Hindi/English│
    │ ASR / text input       │                 │ Video preprocessing   │
    │ NLP / meaning planner  │                 │ Hand/body/face cues   │
    │ ISL sequence planner   │                 │ Temporal recognition  │
    │ Motion/video resolver  │                 │ Sentence translation  │
    └────────────┬───────────┘                 └─────────────┬──────────┘
                 │                                           │
                 └─────────────────────┬─────────────────────┘
                                       │
                         ┌─────────────▼──────────────┐
                         │ Shared ISL Language &      │
                         │ Motion Representation      │
                         │ Sign lexicon / semantics   │
                         │ Gloss / non-manual cues    │
                         │ Timing / confidence        │
                         └─────────────┬──────────────┘
                                       │
          ┌────────────────────────────┼─────────────────────────────┐
          │                            │                             │
 ┌────────▼────────┐        ┌──────────▼──────────┐       ┌──────────▼─────────┐
 │ PostgreSQL      │        │ Model / Asset Store │       │ Speech Services    │
 │ Metadata        │        │ Weights / Videos    │       │ ASR / TTS           │
 │ Sessions        │        │ Avatar / Motion     │       │ Hindi / English     │
 └─────────────────┘        └─────────────────────┘       └────────────────────┘
```

## 4.1 Component responsibilities

  -----------------------------------------------------------------------
  Component                           Responsibility
  ----------------------------------- -----------------------------------
  React + Vite frontend               Camera/microphone capture, text
                                      input, language selection,
                                      transcript, confidence display,
                                      avatar/video output, corrections

  Node.js + Express                   Application APIs, sessions,
                                      authentication, validation,
                                      WebSocket coordination and service
                                      orchestration

  Python + FastAPI                    Landmark extraction, preprocessing,
                                      model inference, sequence decoding,
                                      translation and confidence
                                      estimates

  ISL language layer                  Sign metadata, semantic
                                      representation, gloss/sequence
                                      representation, non-manual cues and
                                      generation instructions

  Motion renderer                     Resolves sign sequence into
                                      validated clips or avatar motion

  PostgreSQL                          Structured metadata, lexicon,
                                      sessions, utterances, feedback and
                                      model version metadata

  Object/model storage                Video assets, motion assets, model
                                      weights and dataset artifacts

  ASR/TTS services                    Spoken input transcription and
                                      spoken output

  Evaluation tooling                  Metrics, confusion matrices,
                                      latency and robustness tests
  -----------------------------------------------------------------------

## 4.2 Architecture style

For a hackathon, use a **modular monolith plus one ML service**, not
many microservices: - One frontend. - One Node/Express API. - One
Python/FastAPI inference service with internal modules. - One PostgreSQL
instance. - Object storage only where needed.

Split services only if performance, scaling or team ownership justifies
it.

------------------------------------------------------------------------

# 5. Pipeline A --- Hindi/English Speech or Text → ISL

## 5.1 End-to-end pipeline

``` text
Text or microphone audio
          ↓
If audio: ASR transcription
          ↓
Language identification and normalization
          ↓
Intent / entity / context analysis
          ↓
Source-language semantic representation
          ↓
ISL translation planner
          ↓
ISL sequence + non-manual cues + timing
          ↓
Sign asset resolver / motion planner
          ↓
Video clips or 3D avatar
          ↓
Playback controls and optional text
```

## 5.2 Speech recognition

-   Typed text bypasses ASR.
-   Evaluate Whisper or another multilingual ASR model for English and
    Hindi.
-   Compare Hindi performance against Indic-focused ASR alternatives
    using actual recordings.
-   Return transcript and quality/confidence indicators when supported.
-   Do not confuse transcription with translation into ISL.

Example: `Audio → "मुझे अस्पताल जाना है"`

ASR identifies the words; it does not decide how the sentence should be
expressed in ISL.

## 5.3 Language understanding

Potential tasks: - Language identification: Hindi or English. - Text
normalization and punctuation recovery. - Named entity extraction:
person, location, date, quantity. - Intent identification and contextual
disambiguation. - Handling of negation, questions, tense, time and
references to earlier turns. - Mapping to a structured semantic
representation.

Illustrative schema:

``` json
{
  "language": "hi",
  "text": "मुझे अस्पताल जाना है",
  "intent": "request_destination",
  "entities": {
    "destination": "hospital"
  }
}
```

`request_destination` is an application-defined label, not a linguistic
standard.

## 5.4 ISL translation planner

This is a critical component. Do not translate by deleting Hindi/English
function words and rearranging remaining words.

The intermediate representation may contain: - Sign identifiers and/or
glosses. - Semantic roles and relationships. - Temporal and spatial
relationships. - Non-manual markers such as relevant facial expressions
and head movements. - Question, negation and emphasis markers. - Sign
timing and transition constraints. - Context carried from previous
utterances when appropriate.

Illustrative schema:

``` json
{
  "meaning": {
    "action": "GO",
    "destination": "HOSPITAL",
    "person": "SELF"
  },
  "sign_sequence": ["SELF", "HOSPITAL", "GO"],
  "non_manual": [],
  "source_language": "hi"
}
```

The sequence is a placeholder, not a claim that it is a correct ISL
translation. Actual sequences and grammar must be validated by
proficient ISL users/linguists and appropriate examples.

## 5.5 Sign selection and generation options

### Option A --- Curated sign-video retrieval

-   Retrieve validated recordings for supported signs or whole phrases.
-   Fastest way to create a working MVP.
-   Requires licensing, consent and careful phrase selection.
-   Naive clip concatenation can look unnatural and lose grammar or
    transitions.

### Option B --- 3D avatar with a validated animation library

-   Use Blender to create/import a rigged character.
-   Export GLB/glTF assets.
-   Render in the browser with Three.js.
-   Maintain clips for hand articulation, body motion, head and facial
    cues where relevant.
-   Requires sign-aware transition and timing logic; generic hand
    movements are not sufficient.

### Option C --- Learned sign-motion generation

-   Predict time-varying hand/body/face motion from an ISL-oriented
    representation.
-   Requires aligned language-to-motion data and careful evaluation.
-   More research-intensive; do not make it a dependency for the first
    demo.

**Recommendation:** begin with validated video or curated avatar clips,
while defining a generic sign sequence/motion API so the renderer can be
upgraded later.

------------------------------------------------------------------------

# 6. Pipeline B --- Continuous ISL Video → Hindi/English

## 6.1 End-to-end pipeline

``` text
Webcam video
     ↓
Frame sampling / timestamps / quality checks
     ↓
Hand + body + face/head feature extraction
     ↓
Landmark normalization and motion features
     ↓
Temporal sequence encoder
     ↓
Sign/sequence recognition and boundary inference
     ↓
Contextual sentence representation
     ↓
Hindi/English translation
     ↓
Text output and optional TTS
```

## 6.2 Camera capture and preprocessing

Suggested starting configuration: - 720p webcam input. - Benchmark
15--30 FPS processing, rather than assuming the hardware can sustain
it. - Preserve timestamps and chronological order. - Keep left/right
hand labels consistent if the preview is mirrored. - Detect poor
lighting, hands outside the frame and tracking failures. - Use short
rolling buffers instead of retaining complete recordings by default. -
Consider browser-side landmark extraction to reduce bandwidth and
latency.

The client can send sampled frames or short video chunks, while the
backend maintains session-specific temporal state.

## 6.3 Hand/body/face features

Start by evaluating MediaPipe Holistic or the current MediaPipe
hand/pose/face task APIs. Confirm the exact model version, landmark
counts and output schema against the version actually installed;
landmark counts and APIs can vary across products/releases.

Feature groups:

  -----------------------------------------------------------------------
  Group                               Information
  ----------------------------------- -----------------------------------
  Hands                               Finger joints, hand shape,
                                      orientation, position and movement

  Arms/body                           Shoulder, elbow, wrist, torso and
                                      spatial relationships

  Face/head                           Facial geometry, head motion and
                                      selected expression-related cues

  Temporal motion                     Velocity, acceleration and changes
                                      over time
  -----------------------------------------------------------------------

Important caveats: - Facial landmarks do not automatically give semantic
labels for grammatical facial expressions. - Hand landmarks may miss
fine detail, occluded fingers and orientation cues. - Do not assume
landmarks alone capture all distinctions in ISL. - Consider a later
RGB-video branch if landmark-only recognition loses important
information.

## 6.4 Model-ready sequence

For frame `t`, construct:

`x_t = [H_left_t, H_right_t, P_t, F_t]`

Where: - `H_left_t`: left-hand features. - `H_right_t`: right-hand
features. - `P_t`: body pose. - `F_t`: facial/head features.

Sequence: `X = (x_1, x_2, ..., x_T)`

Preprocessing: 1. Normalize coordinates relative to a stable body
reference (e.g. shoulder midpoint/torso). 2. Preserve hand-to-body
relationships and useful depth information. 3. Add velocity/acceleration
features where helpful. 4. Use masks for missing/occluded landmarks
instead of silently treating every missing value as zero. 5. Use
identical feature scaling during training and inference. 6. Pad/mask
variable-length sequences consistently. 7. Record preprocessing version
with model checkpoints.

Do not discard source video permanently during experimentation; sparse
landmarks can lose fine articulation and visual information.

## 6.5 Temporal model choices

  -----------------------------------------------------------------------
  Model                   Role                    Use
  ----------------------- ----------------------- -----------------------
  LSTM/GRU                Sequential motion       Small-data baseline
                          modelling               

  Temporal CNN / TCN      Local motion patterns   Efficient real-time
                          over windows            candidate

  ST-GCN                  Spatial-temporal graph  Useful research
                          modelling of body/hand  baseline
                          skeletons               

  Transformer encoder     Long-range temporal     Consider when data and
                          relationships           compute support it

  RGB video encoder       Fine visual and         Advanced option if
                          articulation            landmarks are
                          information             insufficient
  -----------------------------------------------------------------------

Recommended progression: 1. Train an isolated-sign classifier. 2. Test
short known sequences. 3. Train/evaluate continuous signing with
sentence-level labels. 4. Add boundary annotations where available. 5.
Evaluate full-sentence translation and signer-independent
generalization.

## 6.6 Continuous recognition and segmentation

Continuous signing requires more than classifying isolated clips. The
model must learn: - Sign boundaries and transitions. - Co-articulation
across adjacent signs. - Context-dependent meaning. - Simultaneous
manual and non-manual cues.

Possible approaches: - Sliding temporal windows for the MVP. - CTC for
alignment-free sequence decoding where the label setup supports it. -
Encoder-decoder Transformer or joint recognition/translation models for
research work. - Explicit boundary labels when high-quality annotations
are available.

CTC does not remove the need for good data or solve the full linguistic
translation problem by itself.

## 6.7 Sentence translation

Recommended flow:

``` text
Landmark/video sequence
        ↓
Recognized sign sequence / representation
        ↓
Contextual sentence representation
        ↓
Hindi/English translation model
        ↓
Natural text + uncertainty indicators
        ↓
Optional TTS
```

Initially use a constrained translation layer over supported
signs/phrases. Later, train/fine-tune a sequence-to-sequence model on
appropriate aligned continuous ISL video and spoken-language sentences.

Do not directly map predicted glosses through a dictionary and assume
the output is grammatical Hindi/English. Translation should account for
context and uncertainty.

------------------------------------------------------------------------

# 7. ISL Lexicon, Intermediate Representation and Dataset Design

## 7.1 Canonical sign record

Create a canonical record per sign or phrase. Do not store only a
word-to-video mapping.

Illustrative JSON:

``` json
{
  "sign_id": "isl_00042",
  "gloss": "HOSPITAL",
  "meaning": "hospital or medical facility",
  "language": "ISL",
  "video_asset": "validated_hospital_sign.mp4",
  "motion_asset": null,
  "handedness": "both",
  "annotation_status": "reviewed",
  "source": "approved_dataset",
  "license": "recorded_in_metadata"
}
```

The identifiers and asset name are illustrative.

Useful fields: - Canonical ID and meaning. - Multiple examples from
different signers. - Start/end boundaries for isolated signs when
available. - Hand configuration, orientation and movement. - Relevant
facial/body cues. - Context, grammatical function and usage notes. -
Source, consent, license and provenance. - Annotation/reviewer status. -
Dataset/model version. - Asset URI and checksum.

## 7.2 Dataset resources to investigate

### ISLTranslate

-   Research dataset for continuous ISL-to-English translation.
-   A 2023 ACL Findings paper reports approximately 31,000 ISL-English
    sentence/phrase pairs.
-   Repository: https://github.com/Exploration-Lab/ISLTranslate
-   Paper: https://aclanthology.org/2023.findings-acl.665/
-   Verify the exact available assets, labels, licenses, access
    conditions and permitted reuse.

### CISLR

-   Corpus for Indian Sign Language Recognition.
-   The cited research describes a word-level corpus covering roughly
    4,700 words across multiple topics/domains and explores few-shot
    recognition.
-   Repository: https://github.com/Exploration-Lab/CISLR
-   Paper: https://aclanthology.org/2022.emnlp-main.707/
-   Useful for vocabulary expansion and limited-example recognition
    research; not automatically a sentence-level translation dataset.

### INCLUDE --- AI4Bharat

-   Isolated ISL sign-recognition dataset/codebase.
-   Repository: https://github.com/AI4Bharat/INCLUDE
-   Useful for an initial recognition baseline and studying
    preprocessing/training.
-   Isolated sign data is not equivalent to continuous sentence-level
    data.

### ISLRTC dictionary

-   Official Indian Sign Language Research and Training Centre resource.
-   Website: https://divyangjan.depwd.gov.in/islrtc/
-   FAQ/usage guidance: https://islrtc.nic.in/faq/
-   The dictionary includes sign videos and Hindi/English equivalents;
    the institution describes more than 10,000 terms across everyday,
    medical, legal, academic and technical vocabulary.
-   Use it to guide vocabulary selection and validate sign meanings.
-   Review terms before incorporating assets. ISLRTC usage guidance says
    dictionary data must not be resold or used for profiteering and
    requires acknowledgment; verify exact current terms.

### ISH-NEWS

-   A 2026 research paper describes a dataset with 4,222 sentence videos
    and more than 6,500 words, plus a Transformer-based continuous
    translation baseline.
-   Paper: https://www.nature.com/articles/s41598-026-60893-0
-   Investigate availability, licensing and fit before planning around
    it.

## 7.3 Data collection plan

For a first MVP: - Choose 50--100 signs and practical phrases. - Record
multiple examples per class. - Recruit multiple consenting signers where
possible. - Standardize recording guidance and camera framing. -
Annotate sentence boundaries and translations. - Keep a
signer-independent test set where sample size permits. - Have proficient
ISL users/linguists review intended meanings and generated output.

**Avoid data leakage:** do not put the same signer or near-identical
recording in both train and test sets. Randomly splitting frames from
the same video will inflate performance.

## 7.4 Dataset licensing and consent

Before use, verify: - Research/commercial license. - Whether videos may
be downloaded and redistributed. - Consent for model training and
derivative assets. - Attribution requirements. - Privacy/identifiability
implications. - Whether pretrained checkpoints have separate licenses. -
Whether the dataset actually contains video, gloss, sentence
translations, boundaries and signer metadata required by the proposed
model.

A paper describing a dataset does not automatically mean every asset is
freely downloadable or reusable.

------------------------------------------------------------------------

# 8. Existing Projects and Repositories

**Evidence note:** The summaries below reflect publicly visible
repository descriptions/README material discovered during research. They
are starting points for an audit, not independent verification that all
claimed features work or that the reported results generalize.

## 8.1 Closest architecture matches

### 1. Ishaara --- `chetx27/ishaara-isl`

Repository: https://github.com/chetx27/ishaara-isl

**Description** - Research-grade real-time ISL recognition/translation
prototype. - Python, PyTorch, FastAPI and React. - MediaPipe
landmarks. - BiLSTM/Transformer and CTC for continuous recognition. -
Sequence-to-sequence gloss-to-English translation. - Reverse text-to-ISL
via video clip retrieval/stitching.

**Why study it** - Closely resembles the desired full-stack
architecture. - Useful reference for module separation, data audits,
error states and transparent limitations.

**Reported limitations in its README** - Synthetic concatenation of
isolated clips for continuous-sign training; this lacks natural
co-articulation. - Synthetic grammar data generated from English
sentences using programmed rules. - Reverse generation is deterministic
clip retrieval/stitching, not learned pose synthesis. - The 115 signers
in INCLUDE are acknowledged as insufficient to cover all regional ISL
variation.

**Recommendation:** use it for architecture inspiration and an
implementation audit, not as proof of general ISL translation.

### 2. ISL Continuous Sign Language Translator --- `Sid-V5/isl-translator`

Repository: https://github.com/Sid-V5/isl-translator

**Description from repository** - ST-GCN spatial graph encoder. -
Transformer temporal encoder. - CTC gloss decoder. - MediaPipe Holistic
keypoints. - Optional IndicTrans2 for gloss-to-Hindi/English
translation. - Repository reports training on INCLUDE (263 word-level
sign classes, 4,287 videos) and a 30.77% WER result on its
continuous-recognition setup. - README says local inference was tested
on an RTX 4060 with at least 8 GB VRAM. - License shown in repository:
MIT.

**Why study it** - Strong reference for the recognition research
direction, preprocessing, configs, notebooks, model code and sequence
decoding.

**Caveats** - A 30.77% WER still indicates substantial recognition
errors. - Verify the exact evaluation protocol, split, dataset
composition and whether the metric is reproducible. - WER values are
only comparable when dataset and evaluation setup match.

### 3. VOXIS --- `Swayamjain1240/Voxis`

Repository: https://github.com/Swayamjain1240/Voxis

**Description in prior research** - Bidirectional communication
prototype. - MediaPipe Holistic and sequence recognition. - LLM language
layer. - Speech-to-text and text-to-speech. - 3D avatar driven by a
sign-animation lookup system.

**Why study it** - Useful reference for product-level integration and
the speech-to-avatar experience.

**Caveats** - Audit whether each module runs end-to-end. - Check how
animations are sourced and validated. - LLM-generated sign labels do not
automatically guarantee grammatical ISL.

### 4. Bidirectional ISL Translator --- `Kshubh01/indian-sign-language-translator`

Repository: https://github.com/Kshubh01/indian-sign-language-translator

**Description in prior research** - OpenCV, MediaPipe, LSTM and
Flask-style application flow. - Sign-to-text/speech and text-to-sign
using a predefined gesture/animation library. - Useful example of
camera, classifier, API and asset integration.

**Caveat:** predefined gestures and fixed assets are not demonstrated
open-vocabulary continuous translation.

### 5. ISL translation using BiLSTM + LLM --- `reubenjrouse/indian-sign-language-translation`

Repository:
https://github.com/reubenjrouse/indian-sign-language-translation

**Description in prior research** - Webcam recognition. - Word/sentence
modes. - LLM-assisted conversion of predicted signs into English
sentences. - Repository describes a limited vocabulary of around 30
signs.

**Why study it:** smaller-scale MVP reference.

**Caveat:** small-vocabulary results should not be described as general
ISL translation accuracy.

## 8.2 Additional recognition projects

### 6. ISL Bridge --- `ShridaliSingh/ISL_Bridge`

Repository: https://github.com/ShridaliSingh/ISL_Bridge

**Description in prior research** - ISL fingerspelling recognition for
letters/digits. - Combines letters into words. - Multilingual text and
optional speech output.

**Use:** spelling names, places and out-of-vocabulary words. It does not
solve continuous sentence recognition.

### 7. ISL Detection with LSTM --- `sanskreate/ISL-detection-with-LSTM`

Repository: https://github.com/sanskreate/ISL-detection-with-LSTM

**Description in prior research** - MediaPipe keypoints/pose and LSTM
classification. - Video input and simple inference API. - Common
greetings/expressions and fixed classes.

**Use:** learn frame sampling, fixed-length sequences, classifier
training and inference API design.

### 8. Another Ishaara AI project --- `Viv696969/Ishaara_Ai-ISL-Translator`

Repository: https://github.com/Viv696969/Ishaara_Ai-ISL-Translator

**Description** - Contains 3D convolution, ConvLSTM, GRU+MediaPipe and
object-detection-based approaches. - Project describes an ISL
recognition/translation prototype developed as a student project.

**Use:** compare model approaches and project structure.

**Caveat:** inspect current status, data, licenses and reproducibility
before adopting any model.

### 9. `avinash064/ISL-Translator`

Repository: https://github.com/avinash064/ISL-Translator

**Description from search result** - Keypoint sequence input. -
BiLSTM/Transformer encoder. - Classification head. - Training options
involving cross-entropy, CTC and optional attention alignment. -
Real-time inference pipeline and optional TTS.

**Use:** inspect the modular training/inference code as an additional
baseline. Verify implementation and metrics yourself.

### 10. `nav-in27/sign-language-translator-using-HWGATE`

Repository:
https://github.com/nav-in27/sign-language-translator-using-HWGATE

**Description from search result** - Reports benchmark results across
CNN, LSTM, GRU, ST-GCN and a CWA-HWGATE model. - Repository reports
41.22% accuracy and macro F1 0.373 for its best model on a 45-class
setup.

**Use:** compare model baselines and evaluation code.

**Caveat:** the reported numbers are dataset/setup-specific and should
not be compared directly with other projects without matching protocols.

### 11. `rakshitad22/Bidirectional-ISL-Translator`

Repository: https://github.com/rakshitad22/Bidirectional-ISL-Translator

**Description from search result** - Bidirectional web app. - CNN-based
sign recognition. - Speech-to-text and text-to-speech. - ISL
dictionary/sign-video retrieval. - WebSocket chat.

**Use:** inspect real-time application wiring and bidirectional UI flow.

**Caveat:** the repository description alone does not establish
continuous sentence-level linguistic translation.

### 12. `CYBERCONQUEROR/Indian-Sign-Language-Translator`

Repository:
https://github.com/CYBERCONQUEROR/Indian-Sign-Language-Translator

**Description from search result** - ISL recognition prototype with deep
learning and translation integrations.

**Use:** secondary comparison for prototype features.

**Caveat:** search result indicates a fresh repository/limited history;
inspect code and evidence before relying on claims.

## 8.3 Institutional research direction

### ASSIST Project --- AI4Bharat

Project information:
https://github.com/AI4Bharat/sign-language.ai4bharat.org

The project describes an AI-powered ISL translator intended to support
Deaf and Hard of Hearing people, particularly in workplaces. It
emphasizes involving the DHH community in design decisions.

**Use:** study community-centered problem framing and user research, not
just model architecture.

### Smart Samvada --- IIT Mandi iHub

A prior project listing described a proposed bidirectional ISL
communication platform with sign-to-text/speech, text-to-sign via 3D
avatar and possible AR/VR learning.

**Caveat:** public listing information did not establish that a complete
public source-code implementation is available. Treat it as an
institutional research direction unless verified otherwise.

## 8.4 General multilingual NLP resource

### AI4Bharat IndicTrans2

Repository: https://github.com/AI4Bharat/IndicTrans2

-   Open-source multilingual NMT for the 22 scheduled Indian languages,
    including Hindi and English.
-   MIT license shown in repository.
-   Useful for Hindi↔English text translation or other Indic-language
    text components.

**Important limitation:** IndicTrans2 is a text translation model, not
an ISL translation model. It does not convert ISL grammar, video or sign
sequences directly into Hindi/English. It can be one component in the
text-language layer, but should not be treated as the core ISL
translator.

## 8.5 Which should the team inspect first?

  ----------------------------------------------------------------------------
                      Priority Resource                  Main reason
  ---------------------------- ------------------------- ---------------------
                             1 Ishaara                   Closest end-to-end
                                                         architecture

                             2 `Sid-V5/isl-translator`   Continuous
                                                         recognition, ST-GCN,
                                                         Transformer, CTC

                             3 ISLTranslate              Continuous
                                                         translation dataset
                                                         and research

                             4 AI4Bharat INCLUDE         Isolated recognition
                                                         baseline

                             5 VOXIS                     Speech/avatar
                                                         application flow

                             6 CISLR                     Broader vocabulary
                                                         research

                             7 ISLRTC dictionary         Vocabulary and sign
                                                         validation

                             8 IndicTrans2               Hindi/English text
                                                         translation component

                             9 ISL Bridge                Fingerspelling for
                                                         names/OOV support
  ----------------------------------------------------------------------------

No single project in this list has been verified to meet the entire
problem statement, including natural continuous translation in both
directions, Hindi and English, validated 3D generation, low latency,
signer robustness and broad independent user evaluation.

------------------------------------------------------------------------

# 9. Detailed Technology Stack

## Frontend

-   React + Vite + TypeScript.
-   Browser camera/microphone permissions.
-   WebSocket client for streaming events.
-   Accessible transcript and confidence panels.
-   Three.js for browser-based 3D avatar rendering.
-   Media/video player for validated sign clips.

## Application backend

-   Node.js + Express.
-   REST APIs for sessions, text input, metadata and feedback.
-   WebSockets for real-time events.
-   Authentication and authorization.
-   Request validation, rate limits and session state.
-   Internal HTTP calls to the Python ML service.

## ML backend

-   Python + FastAPI.
-   OpenCV for image/video processing where needed.
-   MediaPipe for landmarks.
-   PyTorch for training/inference.
-   NumPy for feature arrays.
-   scikit-learn for baseline utilities and metrics.
-   CTC decoder or sequence decoder.
-   Model checkpoints with explicit versions.

## Database and storage

-   PostgreSQL, optionally managed through Supabase.
-   Supabase Auth for accounts where required.
-   Object storage for large video/motion/model assets.
-   Keep model weights out of Git.
-   Store structured metadata in PostgreSQL; do not use the database as
    the primary storage for large video files.

## Speech

-   Evaluate multilingual ASR for Hindi and English.
-   Evaluate TTS voices for both languages.
-   Typed text should bypass ASR.
-   Ensure the output voice language matches the selected target
    language.

## Development

-   Git/GitHub.
-   Reproducible Python environment and lockfile.
-   Dataset manifests and preprocessing versioning.
-   Unit tests for normalization, sequence ordering, API validation and
    decoding.
-   Benchmark scripts for FPS, latency, memory and accuracy.

------------------------------------------------------------------------

# 10. API and Service Contracts

Define contracts before training finishes so frontend and ML work can
proceed in parallel.

## Proposed routes

  -------------------------------------------------------------------------------------
  Method                  Route                                 Purpose
  ----------------------- ------------------------------------- -----------------------
  POST                    `/api/v1/sessions`                    Create communication
                                                                session

  GET                     `/api/v1/sessions/{sessionId}`        Fetch session
                                                                metadata/status

  POST                    `/api/v1/translate/text`              Translate typed
                                                                Hindi/English into
                                                                sign-generation
                                                                instructions

  POST                    `/api/v1/translate/speech`            Transcribe speech and
                                                                prepare target
                                                                translation

  WS                      `/ws/v1/sessions/{sessionId}/signs`   Stream ordered frame
                                                                chunks/landmarks and
                                                                recognition events

  POST                    `/ml/v1/recognize`                    Internal recognition
                                                                endpoint

  POST                    `/ml/v1/translate`                    Internal sentence
                                                                translation endpoint

  POST                    `/ml/v1/generate-signs`               Resolve structured
                                                                meaning/sign sequence
                                                                to motion/video
                                                                instructions

  POST                    `/api/v1/feedback`                    Store
                                                                correction/feedback
                                                                when consented
  -------------------------------------------------------------------------------------

These are proposed names, not existing endpoints.

## Example recognition response

``` json
{
  "session_id": "session_123",
  "status": "partial",
  "recognized_units": [
    {
      "sign_id": "isl_00042",
      "start_ms": 400,
      "end_ms": 1100,
      "confidence": 0.91
    }
  ],
  "translation": null
}
```

The confidence is illustrative, not a measured result.

## Production-like protocol considerations

-   Sequence number per chunk.
-   Timestamps.
-   Partial vs final result status.
-   Explicit utterance-end event.
-   Cancellation and timeout behavior.
-   Reconnection/resume behavior.
-   Model/preprocessing version.
-   Per-session state isolation.
-   Handling duplicate/out-of-order chunks.
-   Clear distinction between recognized glosses and final translated
    sentence.

------------------------------------------------------------------------

# 11. Suggested PostgreSQL Schema

  -----------------------------------------------------------------------
  Table                               Example fields
  ----------------------------------- -----------------------------------
  `users`                             `id`, `auth_ref`, `preferences`,
                                      `created_at`

  `signs`                             `id`, `gloss`, `meaning`,
                                      `language`, `metadata`

  `sign_assets`                       `id`, `sign_id`, `asset_uri`,
                                      `format`, `provenance`, `license`

  `sign_annotations`                  `id`, `sign_id`, `signer_id`,
                                      `start_ms`, `end_ms`,
                                      `annotation_json`

  `translation_examples`              `id`, `source_text`,
                                      `source_language`,
                                      `target_sequence`, `review_status`

  `sessions`                          `id`, `user_id`, `language_pair`,
                                      `started_at`, `ended_at`

  `utterances`                        `id`, `session_id`, `direction`,
                                      `transcript`, `translation`,
                                      `confidence`

  `feedback`                          `id`, `utterance_id`, `correction`,
                                      `review_status`, `created_at`

  `model_versions`                    `id`, `model_type`, `version`,
                                      `dataset_ref`, `metrics`,
                                      `created_at`
  -----------------------------------------------------------------------

## Privacy notes

-   Raw recordings should be ephemeral by default.
-   Store recordings only with explicit consent and a clear purpose.
-   Anonymous sessions should be possible for a basic demo if account
    features are not necessary.
-   Use role-based access and secure service-to-service credentials.
-   Avoid placing sensitive health/legal/emergency conversations in
    logs.
-   Provide deletion mechanisms for user data.
-   Check storage retention and dataset reuse permissions.

------------------------------------------------------------------------

# 12. Avatar and Motion-Generation Architecture

``` text
ISL-oriented sign sequence
        ↓
Sign asset resolver
        ↓
Clip/animation IDs + timing + non-manual cues
        ↓
Video renderer OR 3D renderer
        ↓
Playback speed / pause / replay / sentence controls
```

## Tools

-   Blender for character rigging and animation creation.
-   GLB/glTF for browser-delivered 3D assets.
-   Three.js for browser rendering.
-   Validated sign-motion library.
-   Motion controller for transitions and timing.

## Engineering requirements

-   Preserve hand articulation.
-   Include body movement and spatial relationships.
-   Add facial/head cues where relevant.
-   Ensure transitions do not distort signs.
-   Allow users to replay and adjust speed.
-   Validate generated signing with proficient ISL users.

A visually plausible animation can still be linguistically wrong. Do not
describe generic hand animation as complete ISL generation.

------------------------------------------------------------------------

# 13. Real-Time Performance Plan

The following are proposed engineering targets to measure, not
guarantees.

  -----------------------------------------------------------------------
  Metric                              Initial target
  ----------------------------------- -----------------------------------
  Landmark processing                 Aim to benchmark 15--30 FPS on a
                                      suitable device

  Partial recognition                 Update while signing, if stable
                                      enough

  Final translation                   Aim for roughly 1--2 seconds after
                                      a short utterance ends, once models
                                      are ready

  UI responsiveness                   Show capture/processing status
                                      immediately

  Uncertainty handling                Return "not confident" rather than
                                      silently guessing

  Resource use                        Benchmark CPU, RAM, GPU memory,
                                      network bandwidth
  -----------------------------------------------------------------------

End-to-end latency includes capture, feature extraction, upload, model
inference, decoding, translation and rendering.

## Optimization ideas

1.  Run landmark extraction near the camera when hardware allows.
2.  Use sliding windows rather than repeatedly processing the full
    conversation.
3.  Use small models for first-stage inference.
4.  Escalate uncertain predictions only when useful and fast enough.
5.  Keep short rolling buffers.
6.  Maintain state per session.
7.  Measure partial and final latency separately.
8.  Track dropped frames and model failures.
9.  Benchmark on target devices, not only a powerful development
    machine.
10. Test WebSocket behavior on the actual hosting platform.

The developer's Acer Nitro laptop with an RTX 5050 Laptop GPU and 16 GB
RAM is a reasonable starting point for lightweight experiments. Actual
training capacity depends on available GPU memory, sequence length,
model size and software compatibility. Do not assume large Transformers
can be trained comfortably on it.

------------------------------------------------------------------------

# 14. Deployment Architecture

Suggested low-cost setup:

``` text
React/Vite frontend
   │
   ├── Static hosting suitable for Vite
   │
Node.js/Express API
   │
   ├── REST + WebSocket
   │
Python/FastAPI ML service
   │
   ├── CPU or GPU inference host
   │
PostgreSQL/Supabase
   │
Object storage for model/sign assets
```

For local development, run all services locally first.

Before choosing free hosting, verify: - Whether the host supports
persistent WebSockets. - Cold-start/sleep behavior. - RAM and
request-duration limits. - GPU availability and cost. - Persistent disk
and model file limits. - Cross-origin and secure WebSocket
configuration. - Data processing and retention terms.

Free tiers can sleep, limit connections or lack GPU support. A hybrid
setup---static frontend, modest API host, managed database, and
local/limited GPU inference during development---may be more realistic
than assuming all components can run free in production.

------------------------------------------------------------------------

# 15. Evaluation and Testing

Do not evaluate the system using a single accuracy score.

  -----------------------------------------------------------------------
  Component                           Suggested evaluation
  ----------------------------------- -----------------------------------
  Isolated-sign recognition           Top-1 accuracy, per-class
                                      precision/recall, confusion matrix

  Continuous recognition              WER/SER where appropriate, sequence
                                      alignment, boundary quality

  Sentence translation                BLEU/chrF as supplementary metrics
                                      plus human review

  Semantic preservation               Intent, negation, quantities,
                                      names, questions, temporal
                                      relationships

  Sign generation                     Linguistic correctness,
                                      intelligibility and naturalness
                                      ratings by ISL users

  Real-time behavior                  End-to-end latency, FPS, dropped
                                      frames, failure rate

  Robustness                          Different signers, lighting,
                                      backgrounds, camera positions,
                                      clothing and occlusions

  Accessibility                       Task completion, usability,
                                      correction success and user
                                      feedback
  -----------------------------------------------------------------------

## Evaluation principles

-   Keep a signer-independent test split.
-   Avoid near-duplicate leakage.
-   Report class balance and sample counts.
-   Report exact preprocessing and model versions.
-   Separate isolated-sign and continuous-sentence metrics.
-   Compare only metrics computed with matching protocols.
-   Test uncertainty thresholds and abstention behavior.
-   Involve proficient ISL users in assessing linguistic validity.

Word-level metrics alone are insufficient. Similar sentences can differ
critically in negation or intent, and different wordings can preserve
the same meaning.

For healthcare, emergency or legal contexts, the prototype must not be
presented as a replacement for a qualified interpreter or as a validated
high-stakes translation service.

------------------------------------------------------------------------

# 16. Implementation Roadmap

## Workstream 1 --- Frontend and integration

Build: - Language selector. - Camera/mic input. - Text input. -
Transcript and translation panels. - Avatar/video renderer. - Session
controls and accessible error states.

Deliverable: end-to-end application shell using mocked responses.

## Workstream 2 --- ISL recognition

Build: - Landmark extraction. - Dataset loader. - Preprocessing
pipeline. - Isolated-sign baseline. - Training/validation split. -
Inference API.

Deliverable: webcam → supported sign predictions.

## Workstream 3 --- Translation layer

Build: - Sign lexicon. - Supported phrase mapping. - Hindi/English text
normalization. - Sentence/meaning representation. - Confidence and
correction flow.

Deliverable: recognized supported signs → meaningful Hindi/English text.

## Workstream 4 --- Sign generation

Build: - Validated sign assets. - Sequence-to-asset resolver. - Video or
avatar renderer. - Timing and transition rules.

Deliverable: typed/spoken input → visible ISL output for supported
phrases.

## Workstream 5 --- Real-time integration

Build: - WebSocket events. - Ordered frame chunks. - Session state. -
Partial/final events. - Latency and resource measurements.

Deliverable: integrated bidirectional conversation flow.

## Workstream 6 --- Validation and reliability

Build: - Signer-independent tests. - ISL-user review. - Robustness
tests. - Privacy controls. - Reproducible benchmark report.

Deliverable: credible demo and documented limitations.

## Suggested order

1.  Freeze the MVP phrase inventory and API contracts.
2.  Build the frontend against mocked responses.
3.  Build Hindi/English text-to-sign using curated validated assets.
4.  Build an isolated-sign recognition baseline.
5.  Connect recognition to sentence output and TTS.
6.  Add continuous signing and improve linguistic representation.
7.  Evaluate with ISL users and test robustness.

------------------------------------------------------------------------

# 17. Team Work Split

A team can divide ownership while agreeing on API contracts first.

  -----------------------------------------------------------------------
  Role/workstream                     Main ownership
  ----------------------------------- -----------------------------------
  Frontend engineer                   React/Vite, camera/mic, transcript,
                                      avatar/video player, accessible UX

  Backend engineer                    Express APIs, WebSocket, session
                                      handling, database integration

  CV/ML engineer                      MediaPipe, preprocessing, landmark
                                      representation, model training

  NLP/translation engineer            ASR/TTS integration, semantic
                                      representation, sentence
                                      translation

  Avatar/animation engineer           Sign asset library,
                                      Blender/Three.js, animation
                                      playback and transitions

  Data/evaluation lead                Dataset licenses, annotation
                                      protocol, signer-independent
                                      splits, metrics and user review
  -----------------------------------------------------------------------

For a smaller team, combine roles. Do not split people into independent
model implementations without shared data formats and contracts.

------------------------------------------------------------------------

# 18. Risks and Mitigations

  -----------------------------------------------------------------------
  Risk                    Why it matters          Mitigation
  ----------------------- ----------------------- -----------------------
  Limited continuous ISL  Isolated sign data      Investigate
  data                    cannot teach all        ISLTranslate and other
                          sentence-level behavior corpora; collect
                                                  consented, reviewed
                                                  data

  Synthetic data          Synthetic concatenation Test on genuine
  overstates performance  misses natural          continuous recordings
                          co-articulation         

  Glosses oversimplify    A gloss list is not a   Add semantics and
  grammar                 full language           non-manual/spatial
                          representation          cues; involve ISL
                                                  experts

  LLM hallucination       May invent signs or     Constrain output,
                          produce fluent but      preserve uncertainty,
                          incorrect text          validate with users

  Weak sign generation    Clips may not           Use validated phrases,
                          transition naturally    carefully designed
                                                  transitions and user
                                                  review

  Signer overfitting      Model fails on          Signer-independent
                          unfamiliar people       split and varied
                                                  recordings

  Lighting/occlusion      Landmark tracking fails Quality checks,
                                                  feedback and robust
                                                  training

  Latency                 Full video upload and   Local features,
                          sequential models slow  streaming, smaller
                          conversation            models, profiling

  Dataset/license         Assets may not be       Record provenance and
  restrictions            reusable                verify licenses before
                                                  integration

  Privacy                 Camera/audio can be     Ephemeral processing,
                          sensitive               consent, limited logs
                                                  and deletion

  Overclaiming            Fixed vocabulary may be State vocabulary, test
                          described as universal  conditions and
                          translation             limitations clearly
  -----------------------------------------------------------------------

------------------------------------------------------------------------

# 19. Recommended First Sprint Checklist

## Scope

-   [ ] Choose the initial set of signs and phrases.
-   [ ] Choose supported Hindi/English input/output modes.
-   [ ] Decide whether the first sign renderer is video or 3D avatar.
-   [ ] Write clear success criteria.

## Research/data

-   [ ] Read Ishaara README and data audit.
-   [ ] Inspect `Sid-V5/isl-translator` model and preprocessing code.
-   [ ] Review ISLTranslate access/license and annotation format.
-   [ ] Review INCLUDE and CISLR.
-   [ ] Review ISLRTC usage terms.
-   [ ] Identify ISL users/experts for output validation.

## Engineering

-   [ ] Define API contracts.
-   [ ] Set up React/Vite, Express and FastAPI.
-   [ ] Create a reproducible Python environment.
-   [ ] Implement mock recognition and generation endpoints.
-   [ ] Create the first sign lexicon schema.
-   [ ] Add confidence and "not recognized" states.
-   [ ] Establish a benchmark script.

## Quality/privacy

-   [ ] Keep raw video ephemeral by default.
-   [ ] Keep train/validation/test signers separate where feasible.
-   [ ] Record dataset/model provenance.
-   [ ] Plan a basic latency and accuracy report.

------------------------------------------------------------------------

# 20. Final Recommendation

The project should combine research components rather than clone a
single repository.

**Recommended technical starting point:** 1. **Architecture
inspiration:** [Ishaara](https://github.com/chetx27/ishaara-isl) 2.
**Continuous recognition:**
[Sid-V5/isl-translator](https://github.com/Sid-V5/isl-translator) 3.
**Sentence-level data:**
[ISLTranslate](https://github.com/Exploration-Lab/ISLTranslate) 4.
**Isolated recognition baseline:** [AI4Bharat
INCLUDE](https://github.com/AI4Bharat/INCLUDE) 5.
**Vocabulary/validation:** [ISLRTC
dictionary](https://divyangjan.depwd.gov.in/islrtc/) 6. **Broader
vocabulary research:** [CISLR](https://github.com/Exploration-Lab/CISLR)
7. **Hindi/English text translation component:**
[IndicTrans2](https://github.com/AI4Bharat/IndicTrans2) 8. **Avatar/UI
reference:** [VOXIS](https://github.com/Swayamjain1240/Voxis), subject
to code audit.

The core differentiation should be: - Linguistically grounded
bidirectional translation. - Continuous, contextual recognition rather
than isolated gestures alone. - Explicit treatment of non-manual and
spatial cues. - Validated sign generation. - Honest confidence and
failure handling. - Real evaluation with ISL users and unseen signers. -
Low-latency, privacy-conscious design.

The biggest risk is not the web stack or avatar renderer. It is
obtaining appropriate data and reliably preserving ISL meaning across
both translation directions.

------------------------------------------------------------------------

# 21. Research References and Links

## Core projects

-   Ishaara: https://github.com/chetx27/ishaara-isl
-   Continuous ISL Translator (ST-GCN + Transformer + CTC):
    https://github.com/Sid-V5/isl-translator
-   VOXIS: https://github.com/Swayamjain1240/Voxis
-   Bidirectional translator:
    https://github.com/Kshubh01/indian-sign-language-translator
-   BiLSTM + LLM ISL translation:
    https://github.com/reubenjrouse/indian-sign-language-translation
-   ISL Bridge: https://github.com/ShridaliSingh/ISL_Bridge
-   ISL LSTM detection:
    https://github.com/sanskreate/ISL-detection-with-LSTM
-   Ishaara AI: https://github.com/Viv696969/Ishaara_Ai-ISL-Translator
-   Additional ISL Translator:
    https://github.com/avinash064/ISL-Translator
-   HWGATE translator:
    https://github.com/nav-in27/sign-language-translator-using-HWGATE
-   Bidirectional ISL Translator:
    https://github.com/rakshitad22/Bidirectional-ISL-Translator
-   Another ISL prototype:
    https://github.com/CYBERCONQUEROR/Indian-Sign-Language-Translator

## Data and research

-   ISLTranslate repo: https://github.com/Exploration-Lab/ISLTranslate
-   ISLTranslate ACL paper:
    https://aclanthology.org/2023.findings-acl.665/
-   CISLR repo: https://github.com/Exploration-Lab/CISLR
-   CISLR EMNLP paper: https://aclanthology.org/2022.emnlp-main.707/
-   AI4Bharat INCLUDE: https://github.com/AI4Bharat/INCLUDE
-   ISLRTC: https://divyangjan.depwd.gov.in/islrtc/
-   ISLRTC FAQ/usage: https://islrtc.nic.in/faq/
-   ISH-NEWS paper: https://www.nature.com/articles/s41598-026-60893-0
-   ASSIST project information:
    https://github.com/AI4Bharat/sign-language.ai4bharat.org

## Language tools

-   IndicTrans2: https://github.com/AI4Bharat/IndicTrans2

## Notes on source verification

-   Repository descriptions can change.
-   Reported performance belongs to the author's stated dataset and
    evaluation protocol.
-   Confirm current default branch, commits, requirements, checkpoints,
    licenses and data access before relying on a repository.
-   Verify that the license covers both source code and the specific
    model/data assets you plan to use.
-   Do not assume a text translation model is an ISL translator.
-   Do not assume a demo that concatenates sign clips is a natural
    continuous sign-generation model.
