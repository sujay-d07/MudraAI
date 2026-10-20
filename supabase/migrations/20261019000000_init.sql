-- MudraAI initial schema (ARCHITECTURE.md §3).
-- Differences from §3: tables reordered so FKs resolve; signs gain tier/include_class;
-- phrase_assets added (whole-phrase reference clips); user_roles + has_role() back the reviewer/admin RLS.

create extension if not exists vector;

-- ===== Roles =====
create table user_roles (
  user_id uuid not null references auth.users on delete cascade,
  role    text not null check (role in ('reviewer','admin')),
  primary key (user_id, role)
);

create function has_role(r text) returns boolean
  language sql stable security definer set search_path = public
  as $$ select exists (select 1 from user_roles where user_id = auth.uid() and role in (r, 'admin')) $$;

-- ===== People & consent =====
create table signers (
  id            uuid primary key default gen_random_uuid(),
  pseudonym     text not null,
  region        text,
  dominant_hand text check (dominant_hand in ('left','right')),
  consent_scope text[] not null,
  consent_doc   text not null,
  revoked_at    timestamptz
);
create table reviewers (
  id            uuid primary key default gen_random_uuid(),
  user_id       uuid references auth.users,
  qualification text
);

-- ===== Lexicon & language assets =====
create table signs (
  id            text primary key,
  gloss         text not null unique,
  meaning_en    text not null,
  meaning_hi    text not null,
  category      text,
  tier          smallint not null default 2 check (tier in (1,2)),
  include_class text,
  handedness    text check (handedness in ('one','two','either')),
  nmm_required  jsonb not null default '[]',
  regional_note text,
  review_status text not null default 'draft' check (review_status in ('draft','reviewed','validated')),
  created_at    timestamptz not null default now()
);

create table sign_aliases (
  sign_id text references signs(id) on delete cascade,
  lang    text check (lang in ('en','hi')),
  term    text not null,
  primary key (sign_id, lang, term)
);

create table sign_assets (
  id          uuid primary key default gen_random_uuid(),
  sign_id     text not null references signs(id) on delete cascade,
  kind        text not null check (kind in ('video','gif','motion_clip','thumbnail')),
  uri         text not null,
  checksum    text not null,
  duration_ms int,
  signer_id   uuid references signers(id),
  license     text not null,
  provenance  text not null,
  is_primary  boolean not null default false
);

create table phrase_bank (
  id            text primary key,
  domain        text not null,
  text_en       text,
  text_hi       text,
  isl_ir        jsonb not null,
  gloss_key     text not null,
  embedding_en  vector(768),
  embedding_hi  vector(768),
  slots         jsonb not null default '[]',
  review_status text not null check (review_status in ('draft','validated')),
  reviewed_by   uuid references reviewers(id),
  reviewed_at   timestamptz
);
create index phrase_bank_gloss_key on phrase_bank (gloss_key);

create table phrase_aliases (
  phrase_id text references phrase_bank(id) on delete cascade,
  lang      text check (lang in ('en','hi')),
  term      text not null,
  primary key (phrase_id, lang, term)
);

create table phrase_assets (
  id         uuid primary key default gen_random_uuid(),
  phrase_id  text not null references phrase_bank(id) on delete cascade,
  kind       text not null check (kind in ('video','gif','motion_clip')),
  uri        text not null,
  checksum   text not null,
  license    text not null,
  provenance text not null,
  is_primary boolean not null default false
);

-- ===== Runtime =====
create table sessions (
  id          uuid primary key default gen_random_uuid(),
  user_id     uuid references auth.users,
  mode        text check (mode in ('single_device','paired','kiosk')),
  domain      text,
  retain_text boolean not null default false,
  started_at  timestamptz not null default now(),
  ended_at    timestamptz
);
create table utterances (
  id            uuid primary key default gen_random_uuid(),
  session_id    uuid not null references sessions(id) on delete cascade,
  direction     text check (direction in ('isl_to_text','text_to_isl')),
  source_lang   text,
  target_lang   text,
  source_text   text,
  output_text   text,
  isl_ir        jsonb,
  path          text check (path in ('phrase_bank','constrained_llm','compositional','abstained')),
  confidence    real,
  latency_ms    jsonb,
  model_version text,
  created_at    timestamptz not null default now()
);
create table feedback (
  id            uuid primary key default gen_random_uuid(),
  utterance_id  uuid not null references utterances(id) on delete cascade,
  kind          text check (kind in ('correct','wrong_sign','wrong_translation','missing_sign','unnatural')),
  correction    jsonb,
  consent_train boolean not null default false,
  triage_status text not null default 'new'
);

-- ===== ML governance =====
create table datasets (id text primary key, name text, license text, access_terms text, url text, notes text);
create table recordings (
  id           uuid primary key default gen_random_uuid(),
  dataset_id   text references datasets(id),
  signer_id    uuid references signers(id),
  uri          text,
  feature_uri  text,
  feature_spec text,
  label_kind   text,
  labels       jsonb,
  split        text check (split in ('train','val','test'))
);
create table model_versions (
  id                 text primary key,
  kind               text check (kind in ('isolated','continuous','translator')),
  feature_spec       text not null,
  artifact_uri       text not null,
  train_dataset_refs text[],
  metrics            jsonb,
  promoted           boolean not null default false,
  created_at         timestamptz not null default now()
);

-- ===== RLS =====
alter table user_roles     enable row level security;
alter table signers        enable row level security;
alter table reviewers      enable row level security;
alter table signs          enable row level security;
alter table sign_aliases   enable row level security;
alter table sign_assets    enable row level security;
alter table phrase_bank    enable row level security;
alter table phrase_aliases enable row level security;
alter table phrase_assets  enable row level security;
alter table sessions       enable row level security;
alter table utterances     enable row level security;
alter table feedback       enable row level security;
alter table datasets       enable row level security;
alter table recordings     enable row level security;
alter table model_versions enable row level security;

create policy "own roles readable" on user_roles for select using (user_id = auth.uid());

-- Lexicon and assets: public read. Demo deviation from §3: draft phrase-bank rows are readable too
-- (the UI labels them "pending ISL review"); restrict phrase_bank to review_status = 'validated' before any pilot.
create policy "public read" on signs          for select using (true);
create policy "public read" on sign_aliases   for select using (true);
create policy "public read" on sign_assets    for select using (true);
create policy "public read" on phrase_bank    for select using (true);
create policy "public read" on phrase_aliases for select using (true);
create policy "public read" on phrase_assets  for select using (true);

create policy "reviewers write" on signs          for all using (has_role('reviewer')) with check (has_role('reviewer'));
create policy "reviewers write" on sign_aliases   for all using (has_role('reviewer')) with check (has_role('reviewer'));
create policy "reviewers write" on sign_assets    for all using (has_role('reviewer')) with check (has_role('reviewer'));
create policy "reviewers write" on phrase_bank    for all using (has_role('reviewer')) with check (has_role('reviewer'));
create policy "reviewers write" on phrase_aliases for all using (has_role('reviewer')) with check (has_role('reviewer'));
create policy "reviewers write" on phrase_assets  for all using (has_role('reviewer')) with check (has_role('reviewer'));
create policy "reviewers read" on reviewers for select using (has_role('reviewer'));

-- Runtime data: users see and create only their own.
create policy "own sessions" on sessions for all using (user_id = auth.uid()) with check (user_id = auth.uid());
create policy "own utterances" on utterances for all
  using (exists (select 1 from sessions s where s.id = session_id and s.user_id = auth.uid()))
  with check (exists (select 1 from sessions s where s.id = session_id and s.user_id = auth.uid()));
create policy "own feedback" on feedback for all
  using (exists (select 1 from utterances u join sessions s on s.id = u.session_id where u.id = utterance_id and s.user_id = auth.uid()))
  with check (exists (select 1 from utterances u join sessions s on s.id = u.session_id where u.id = utterance_id and s.user_id = auth.uid()));
create policy "reviewers triage feedback" on feedback for select using (has_role('reviewer'));

-- signers, datasets, recordings, model_versions: no client policies; service role only.
