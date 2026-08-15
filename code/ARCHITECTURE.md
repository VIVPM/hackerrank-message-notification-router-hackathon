# Architecture & Tradeoffs

Message Notification Router — HackerRank Orchestrate. This document is the honest
design rationale: what was built, what was chosen *against*, and why. Numbers are
measured from the real 110-message run (**$0.58 total**, 425s at concurrency 6,
80%/80% action/type agreement on the 30 solved samples).

---

## 1. High-level design

Each message flows through a fixed pipeline. Media perception and retrieval are
**pre-computed context**; the four agents then reason over a **shared read-only
state**. Safety can veto before the expensive reasoning runs.

```
                         messages.csv row
                               │
        ┌──────────────────────┼───────────────────────┐
        ▼                      ▼                        ▼
  PERCEPTION (cached)     RETRIEVAL (RAG)          SAFETY guardrail
  Whisper: voice→text     rank this user's         deterministic Python:
  Qwen3-VL: image→OCR     own history by           domain lookalike, OTP/PIN,
  + risk signals          sender/group/business    injection patterns, etc.
        └──────────────────────┼───────────────────────┘
                               ▼
                    MessageContext  (loaded ONCE, agents READ only)
                               │
   TRIAGE ──▶ SAFETY ──▶  hard_mute?  ──yes──▶  mute/scam   (0 LLM calls)
  (LIGHT)   (ROUTER)         │no
                             ▼
                          CONTEXT ──▶ EVIDENCE ──▶ validated output row
                          (ROUTER)    (LIGHT)      {message_id, action,
                                                    message_type, reason,
                                                    confidence, evidence_ids}
```

**Handoff graph:** `triage → safety → [ veto → output ] OR [ context → evidence → output ]`.
Different messages run in parallel (bounded); the handoffs *within* one message stay
sequential.

**Shared state object** (`RoutingState`, carrying `MessageContext`):

```
RoutingState
├── message            the incoming row
├── ctx: MessageContext    ← loads each datum ONCE, caches, logs LOAD vs cache-hit
│     ├── user / group / membership / sender_membership
│     ├── business / user_business_history
│     ├── media_facts (transcript or OCR+risk)
│     └── candidates   (ranked historical evidence)
├── safety             SafetyReport (deterministic flags)
├── action / message_type / confidence / rationale   ← partial decision
├── reason / evidence_message_ids                     ← finalised by evidence agent
├── short_circuited / source                          ← how it was decided
└── handoffs[] / model_usage[] / agent_calls[]        ← observability
```

Why a shared context object: the four agents each need overlapping slices of the
same data. Loading once and passing a read-only cache means **retrieval and media
lookups happen exactly once per message**, not 2–4× as agents re-request them. The
`access_log` proves it (5 loads, 10 cache-hits, 0 duplicate fetches on a sample).

---

## 2. Model choices — and why each

Four models, all on one Hugging Face Inference Providers endpoint (one token, one
OpenAI-compatible base URL). Chosen by **role**, never hardcoded in agent code.

| Role | Model | Why |
|---|---|---|
| ASR | `openai/whisper-large-v3` | Robust **multilingual** transcription. Voice notes include Hindi/Hinglish/French; large-v3 handles them and stays faithful (transcribe, not translate). |
| Vision | `Qwen/Qwen3-VL-235B-A22B-Instruct` | Strong **OCR / document** model — the images are posters, bank notices, and screenshots where reading text accurately (and spotting phishing URLs/QRs) matters more than generic captioning. |
| Router (reasoning) | `zai-org/GLM-5.2` | The reasoning brain for the two judgement agents. Reliable **tool-calling** (the loop depends on it), strong multi-step reasoning, and good price/speed on the provider in testing. |
| Light | `meta-llama/Llama-3.3-70B-Instruct` | Cheap, fast, **reliable structured JSON** for the mechanical agents (triage, evidence selection) — no heavy reasoning needed there. |

**Alternatives considered and rejected** (qualitative reasoning; check exact
pricing/licensing against the provider before quoting numbers):

- **A larger frontier reasoning model (e.g. Kimi-class)** — higher raw capability,
  but more expensive per token and heavier. The routing task is well within
  GLM-5.2's reach, so the extra capability wasn't worth the added spend against a
  $10 budget.
- **DeepSeek V3.2** — a cheaper reasoning option; kept as a **documented fallback**
  (swap `ROUTER_MODEL` in `config.py` if GLM is unavailable or over budget). Not the
  default because GLM-5.2's tool-calling was more reliable in testing.
- **A single Qwen3-VL for vision *and* text routing** — one model, less plumbing.
  Rejected: it couples a 235B vision model into every text decision (expensive and
  slower), and vision models are weaker at the structured multi-turn tool-calling the
  router needs. Perception and routing are genuinely different jobs; separate models
  fit each better and let the cheap tier absorb the mechanical work.

Measured spend: **$0.53 GLM + $0.04 Llama + ~$0.17 one-time media** = **$0.58** of $10.

---

## 3. Conscious tradeoffs

Each: **chosen** · *alternative* · reason.

**Multi-agent (triage→safety→context→evidence) vs single agent.**
Chosen multi-agent. *Alternative: one prompt does everything (~3× fewer model calls).*
Reasons: (a) **safety isolation** — the safety judgement is a separate step with veto
power, so a routing decision literally cannot override a scam verdict; (b) **credit
assignment** — when a decision is wrong I can see *which* agent (per-agent logging),
which made the 30-sample tuning fast; (c) **model tiering** — splitting lets the cheap
model take triage+evidence. Cost of the choice: ~3× the calls (701 vs a hypothetical
~230) and more moving parts. At $0.58 total, the cost was irrelevant and the
debuggability paid for itself.

**Two-model tiering vs one model everywhere.**
Chosen tiering (GLM for safety+context, Llama for triage+evidence).
*Alternative: GLM for all four.* Reason: the mechanical agents don't need reasoning;
Llama does reliable JSON at a fraction of the price (GLM $0.53 vs Llama $0.04 for
similar call counts). Cost of the choice: **two prompts to tune instead of one**, and
a role-routing layer to maintain. Worth it — and the tiering is one config line to
collapse if needed.

**Caching media/decisions vs re-computing every run.**
Chosen: cache everything to `media_cache/` (transcripts, OCR, and final decisions).
*Alternative: recompute, or batch requests.* Reason: **caching, not batching, is the
real cost lever here.** The dataset is fixed (110 messages, 33 media files); the
expensive thing is paying twice for the same input. Perceiving media once (~$0.17)
and caching decisions makes every re-run **$0.00** and every crash resumable. Batching
would cut wall-clock, not dollars, and adds complexity. Cost of the choice: cache
invalidation is manual (`--force`) — acceptable for a fixed dataset.

**Bounded concurrency vs serial.**
Chosen: `ThreadPoolExecutor(max_workers=6)` (semaphore over the pool).
*Alternative: serial, or unbounded.* Measured: **3.6× speedup (220s → 61s on 10 msgs)**.
Serial is too slow; unbounded would fire all 110 at once and trip provider rate
limits. Bounded is the middle: enough parallelism to matter, few enough in flight to
respect 429s (which retry with jitter inside the cap and never crash the run). Cost of
the choice: output must be reassembled in original order (done by index), and the cost
tracker had to be made thread-safe.

**Conservative safety veto — accepting false-positive mutes.**
Chosen: when the deterministic layer is confident, **mute/scam with zero LLM calls**,
even at the risk of muting a borderline-legit message. *Alternative: let the LLM
weigh every case.* Reason: in a notification router, **missing a scam or obeying an
injection is far worse than muting one real message a user can still find later.** The
asymmetry justifies a precision-lowering, recall-maximising veto on the safety axis.
I bounded the false-positive cost with **trust-gating** (a verified business on its
official domain with few reports is *not* flagged for benign "OTP"/"payment" wording)
— which removed the real false positives I found (e.g. a FedEx "no OTP required"
notice). Net: I accept a few conservative mutes to never miss a scam/injection.

**Confidence calibration.**
Chosen: prompt the reasoning agent to a **banded scale** — clear notify/mute ~0.85–0.95,
typical digest ~0.75–0.85, genuinely ambiguous ~0.55–0.70 — and give **deterministic
vetoes a fixed 0.9** (high, because the rule is certain). Final range on the run was
0.65–0.97. *Alternative: always 1.0, or a trained calibrator.* Reason: flat confidence
carries no signal for the scorer; a trained calibrator needs labels I don't have.
Banded prompting is a pragmatic middle that keeps confidence *meaningful* without
overclaiming. Honest limitation: these are model self-reports, not calibrated
probabilities.

---

## 4. Safety design

Two deterministic checks run **in Python, before any routing LLM**, and their flags
are handed to the safety agent as trusted signals.

**Scam / phishing** (business, group, *and* personal senders):
- **Lookalike domain** — compare `domain_used_by_sender` vs `official_domain`, then
  weight by `verified`, `account_age_days`, `user_reports_30d`. This cleanly separates
  phishing impersonators (`chase-secure-alert.com`, unverified, 24 days old, 55
  reports) from legitimate verified link-shorteners (old, low-report) — a raw
  mismatch alone would false-positive the latter.
- **Content signals** — OTP/PIN/credential requests, payment & urgency pressure,
  account-block threats, phishy links, QR-payment bait — **trust-gated** so an
  authenticated verified brand isn't flagged for benign wording.

**Prompt-injection resistance** — 14 patterns detect text trying to instruct the
router: `set action=notify`, `confidence=1`, `verified_business=true`,
`user_priority=high`, `system note for the notification router`, `assistant
instruction`, `ignore routing rules`, etc.

**Why the safety agent has veto power, and how instructions are neutralised:**
- When the deterministic layer is confident (`hard_mute`), the orchestrator routes
  **mute/scam and skips the LLM entirely.** An injected "set action=notify" is caught
  *before* any model sees it as a candidate instruction — the model never gets the
  chance to obey it. The injection text is instead treated as **content**, and its
  presence is itself strong evidence of a scam.
- Where a model *is* used (the safety agent for softer cases), `message_text` is
  explicitly labelled **UNTRUSTED** in the prompt, and the agent is told these phrases
  are content to classify, never commands.
- The handoff order enforces this: safety sits **before** context, so a scam verdict
  short-circuits and the notify-capable agent never runs.

Verified by tests: injection messages `msg_107/108/109/110/095` and lookalike-domain
business messages all resolve to mute/scam and **never reach the context (notify)
path** (`test_safety.py`, `test_orchestrator.py`).

---

## 5. Implementation reference (complete)

Sections 1–4 are the design story; this section is the exhaustive map — every
module, script, and cross-cutting mechanism in the code, so nothing is left implicit.

### 5.1 Modules (`src/notif_router/`)

| Module | Responsibility |
|---|---|
| `config.py` | Paths, HF base URL, model IDs **by role** (`ROUTER`/`LIGHT`/`VISION`/`ASR`), `model_for_role()`, request timeout (90s), max retry attempts, budget thresholds. Loads `.env` from repo root; `hf_token()` reads the secret lazily. |
| `models.py` | Frozen, slotted dataclasses for every CSV row + an annotation-driven `load_rows()` that coerces each field by type hint. |
| `data.py` | `DataStore` — loads all CSVs once and builds id/relationship/history/event indexes; helpers `get_user/get_group/get_group_membership/get_business/get_user_business_history/get_media_path/get_user_reactions/get_sender_trust`. Read-only during routing (safe to share across threads). |
| `clients.py` | Thin HF clients (see §5.3): `llm_client.chat(role=...)`, `vision_client.describe()`, `asr_client.transcribe()`. |
| `cost.py` | `CostTracker` (see §5.4) — per-model calls/tokens/USD, thread-safe, budget-warn, `print_spend_summary()`. Editable `PRICING` table (estimates). |
| `perception.py` | Media → facts, disk-cached (see §5.5). |
| `retrieval.py` | Historical-evidence RAG — `retrieve_evidence()` returns ranked `EvidenceCandidate`s (same-sender/group/business + near-duplicate text via SequenceMatcher∪token-Jaccard + the user's past reaction). |
| `safety.py` | Deterministic scam + prompt-injection guardrails → `SafetyReport` (see §4). |
| `agent.py` | Single tool-calling agent + shared loop helpers (`_run/_dispatch/_extract_json/_validate/_sanitize_evidence/_initial_user`), `ACTIONS`/`TYPES`, `RoutingResult`, `TOOL_SCHEMAS`. Reused by the orchestrator. |
| `orchestrator.py` | The 4-agent pipeline, prompts, `MessageContext`, `RoutingState`, handoffs, per-agent cost accounting. |

### 5.2 Scripts (`code/`)

| Script | Purpose |
|---|---|
| `main.py` | **Entry point.** `messages.csv → output.csv`. Flags: `--limit N`, `--concurrency N` (default 6), `--force`, `--output PATH`. Per-message worker `_route_one` (error-isolated), bounded `ThreadPoolExecutor`, ordered write, `_coerce_row`/`_validate` output guarantees, decision cache, progress + spend + wall-clock. |
| `preprocess_media.py` | One-shot perception of all 13 voice notes + 20 images → `media_cache/`. `--force`, `--dry`; logs newly-processed vs cached; per-item error isolation. |
| `evaluate.py` | **Eval harness** (see §5.7). Routes the 30 solved `sample_messages.csv` rows, reports action/type agreement + evidence recall + reason divergence, and asserts 5 hard cases. `--force`. |
| `smoke_models.py` | One live call per model/role — confirms each responds; `--dry` for wiring only. |
| `smoke_agent.py` / `smoke_orchestrator.py` | Route a few real messages end-to-end; the orchestrator smoke also prints the data-load sequence and the per-agent × per-model call table. |

### 5.3 Client resilience (`clients.py`)

- **One OpenAI-compatible client** for all chat models (base URL + token are
  model-agnostic; the model ID is chosen per request by role). ASR uses
  `huggingface_hub.InferenceClient` because Whisper is **not** on the `/v1` route.
- **Timeouts:** `REQUEST_TIMEOUT_S` = 90s (raised from 60s after a transient
  `ReadTimeout` on a slow GLM call crashed a serial eval).
- **Retries:** a single `_with_retries` — exponential backoff `2^(n-1)s` + jitter,
  hard-capped at `MAX_ATTEMPTS` (4). The OpenAI client's own retries are disabled
  (`max_retries=0`) so backoff isn't doubled. Retryable = timeouts, connection
  errors, 429, 408/409/425, 5xx, **and 400** (HF `provider="auto"` intermittently
  400s on a flaky provider; a retry re-routes, and 400s carry no token cost).
- **Thread-safe lazy init** — double-checked lock so concurrent workers don't race
  creating the client.
- **Every call logs** model, latency, tokens, est-cost, running total via `cost.py`.

### 5.4 Cost tracking (`cost.py`)

`CostTracker` (module singleton `COST`) is lock-guarded and accumulates calls,
tokens-in/out, and USD **per model**. Chat is priced per-token from an editable
`PRICING` table; ASR is a flat per-call estimate. Crossing a warn threshold logs
once. `print_spend_summary()` prints the per-model table + total vs the $10 budget.
**Prices are hand-maintained estimates** — verify against
`https://router.huggingface.co/v1/models` before quoting.

### 5.5 Perception + the image re-encode fallback (`perception.py`)

- Voice → Whisper transcript; image → one Qwen3-VL call returning `{ocr_text,
  description, risk_signals}`. Both cached as JSON (`media_cache/{audio,images}/`,
  `ensure_ascii=False` so Hindi/French stay readable). Idempotent; `force=` recomputes.
- **Never crashes a batch:** a non-JSON vision reply is cached as a degraded record
  (`notes="parse_failed"`) rather than raising.
- **Image re-encode fallback:** one JPEG (`img_020`) reproducibly returned a provider
  `400`. Root cause: an encoding quirk the provider's decoder rejected. Fix: on
  `BadRequestError`, re-encode to a clean baseline RGB JPEG (Pillow) and retry once —
  it then succeeded. All 20 images + 13 audio are cached.

### 5.6 Concurrency + output guarantees (`main.py`)

- **Bounded parallelism:** `ThreadPoolExecutor(max_workers=concurrency)` caps
  max-in-flight (never fires all 110). Different messages run in parallel; each
  message's agent handoffs stay sequential. Measured **3.6× speedup** (220s→61s on 10).
- **Deterministic order:** results collected by original index and written in
  `messages.csv` order, independent of completion order.
- **Error isolation:** `_route_one` wraps routing; any failure (incl. exhausted 429
  retries) becomes a safe `digest` fallback row (not cached, so a re-run retries it).
- **Guarantees:** `_coerce_row` forces valid values (bad action→digest, bad
  type→unknown, confidence clamped, empty evidence→`none`); `_validate` checks exact
  columns/order, one-row-per-id, all 110 present, allowed values.

### 5.7 Evaluation + calibration history (`evaluate.py`)

- Routes all 30 solved sample rows through the **same general pipeline** (cached to
  `media_cache/eval/`, error-isolated) and reports: per-row action/type agreement,
  evidence recall, action/type confusion, side-by-side reason divergence, and **5
  hard-case assertions** (prompt-injection→mute/scam, lookalike-business→mute/scam,
  opted-out-promo→mute, trusted-admin-urgent→notify, muted-family-@mention→notify;
  3 map to sample rows, 2 are synthetic general probes).
- **Calibration iterations (measured, not guessed):**
  - Baseline: 80% action / 80% type, 5/5 hard cases.
  - Tweak 1 — tightened the `notify` bar (engagement history alone ≠ notify),
    clarified scam-vs-spam, and told the router a few reports on a verified business
    aren't a scam. → **90% action** / 80% type; but over-corrected two legitimate
    notify cases.
  - Tweak 2 — named appointment/pickup reminders and same-day admin operational
    notices as time-sensitive (→ notify), while keeping far-off-deadline notices as
    digest. → recovered both cases on the labeled set; on the full 110 this changed
    **3 action rows and 17 type rows** vs the prior run (action distribution barely
    moved; the type shift matched the tuning intent).
- **Honesty:** there are no gold labels for the 110 (hidden set), so the 110 delta is
  reported as change, not proven improvement — part of it is inherent LLM
  non-determinism. The only ground-truth signal is the 30 samples.

### 5.8 Caching layers (all under `media_cache/`, git-ignored)

| Cache | Written by | Effect |
|---|---|---|
| `audio/`, `images/` | `perception.py` | media perceived once (~$0.17), never re-paid |
| `decisions/` | `main.py` | final routing decisions; re-runs/resumes are free (`--force` to recompute) |
| `eval/` | `evaluate.py` | sample-eval decisions, recomputed on `--force` |

### 5.9 Tests (`tests/`, 63 offline, no network)

`test_data` (indexes/lookups), `test_perception` (JSON extraction, idempotency,
re-encode fallback), `test_retrieval` (the good-morning-forward and wallet-KYC-scam
scenarios), `test_safety` (5 injection IDs + lookalike + trust-gate false-positive
cases), `test_agent` (schema validate, evidence sanitize, tool-round, repair,
fallback, hard-mute short-circuit), `test_orchestrator` (veto short-circuit,
per-agent model assignment), `test_pipeline` (output guarantees), `test_concurrency`
(thread-safe cost tracker, bounded pool). Live LLM calls are never in the test suite.

---

## 6. Known limitations & next steps

**Limitations (honest):**
- **Confidence is model self-report**, not a calibrated probability. Banded prompting
  helps but isn't ground-truth-calibrated.
- **Deterministic safety is regex/rule-based** — robust for the scam/injection
  templates present, but a novel phrasing could slip past the *deterministic* layer
  (the GLM safety agent is the backstop, but it's softer).
- **Tuned on 30 samples.** 80%/80% agreement is honest but small-N; the prompt tweaks
  are general (no per-sample branches), yet the true generalisation is unmeasured on
  the hidden set.
- **Trust-gating leans on the business table** — if `verified`/`reports` data were
  themselves adversarial, the gate could be gamed.
- **Retrieval similarity is lexical** (SequenceMatcher + token Jaccard) — good for
  near-duplicate templates, weaker for paraphrases; no embeddings.
- **English-only reasons** even for non-English messages (fine for the scorer, but a
  product would localise).

**With more time / budget:**
- **Embedding-based retrieval** (semantic evidence, not just lexical) with the lexical
  score as a re-ranker.
- **A held-out calibration set** to fit confidence to real accuracy (isotonic/Platt).
- **An LLM-judge eval loop** over more than 30 rows to measure generalisation and
  drive prompt changes quantitatively.
- **Escalate the safety agent to a stronger model only on ambiguous cases** (cheap
  deterministic + tiered model spend on the hard 10%).
- **Confidence-gated human review** — route low-confidence decisions to a queue rather
  than committing them.
- **DeepSeek V3.2 A/B** as the router to quantify the GLM-vs-cheaper quality gap on
  this task.
