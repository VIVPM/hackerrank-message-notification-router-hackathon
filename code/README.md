# Message Notification Router — HackerRank Orchestrate

A multi-agent system that routes each incoming WhatsApp message to **`notify`**
(interrupt now), **`digest`** (show later), or **`mute`** (low-value / unwanted /
unsafe), with a best-fit `message_type`, a grounded `reason`, a calibrated
`confidence`, and supporting `evidence_message_ids`.

It reasons over text, image posters/screenshots, and voice notes, personalises to
the receiving user, and hard-blocks scams and prompt-injection.

---

## 1. Setup

Requires **Python 3.12+**. The only secret is a Hugging Face token (read from the
environment — never hardcoded).

```bash
cd code
python -m pip install -e .          # installs openai, huggingface_hub, pillow
cp .env.example .env                # then edit .env and set HF_TOKEN=hf_...
```

`.env` (loaded automatically from the repo root):

```
HF_TOKEN=hf_your_token_here
```

All models are served through **Hugging Face Inference Providers** (one token, one
OpenAI-compatible base URL `https://router.huggingface.co/v1`). Model IDs and the
budget live in `src/notif_router/config.py`.

## 2. Run

```bash
cd code

# (once) perceive media -> media_cache/  (transcribe 13 voice notes, OCR 20 images)
python preprocess_media.py

# route all 110 messages in dataset/messages.csv -> dataset/output.csv
python main.py

# useful flags
python main.py --limit 5              # cheap smoke on the first 5
python main.py --concurrency 6        # bounded parallelism (default 6)
python main.py --force                # ignore cached decisions and recompute
python main.py --output ./output.csv  # write elsewhere
```

Everything is **cached to disk** (`media_cache/`), so re-runs never re-hit the paid
models. Decisions, transcripts, and OCR all resume for free.

**Tests** (offline, no network, no spend): `python -m pytest -q` → 63 pass.

**Evaluate** against the 30 solved sample rows: `python evaluate.py`
(action + message_type agreement, evidence recall, and the 5 hard-case assertions).

## 3. Architecture

```
messages.csv row
      │
      ▼
 ┌─────────────┐   perception (cached)   ┌──────────────────────────────┐
 │ MessageCtx  │◀────────────────────────│ Whisper (voice) / Qwen3-VL    │
 │ loads each  │   retrieval (RAG)       │ (image OCR + risk signals)    │
 │ datum ONCE  │◀────────────────────────│ ranked historical evidence    │
 └──────┬──────┘                         └──────────────────────────────┘
        │  shared typed state (read-only for agents)
        ▼
   TRIAGE ─▶ SAFETY ─▶ [ veto → mute/scam ]  OR  ─▶ CONTEXT ─▶ EVIDENCE ─▶ output row
  (LIGHT)   (ROUTER)                              (ROUTER)     (LIGHT)
```

- **Perception** (`perception.py`) — turns media into text/structured facts:
  voice → transcript (Whisper), image → OCR text + description + risk signals
  (Qwen3-VL). Cached to `media_cache/{audio,images}/`.
- **Retrieval** (`retrieval.py`) — for each message, ranks the receiving user's own
  historical messages by same-sender / same-group / same-business, near-duplicate
  text (SequenceMatcher + token Jaccard, robust to reordered greeting/forward/scam
  templates), and the user's past reaction (opened/replied/dismissed/muted/reported).
  Feeds both the decision and `evidence_message_ids`.
- **Safety** (`safety.py`) — deterministic guardrails (see §5), run before any LLM.
- **Multi-agent routing** (`orchestrator.py`) — four agents with explicit handoffs,
  each requesting its model **by role** (never a hardcoded ID). All context is loaded
  **once** into a shared `MessageContext`; agents only read from it.

| Agent | Role → model | Job |
|---|---|---|
| triage | LIGHT (Llama-3.3-70B) | confirm conversation/media type, hand off |
| safety | ROUTER (GLM-5.2) | final scam / injection judgement; **veto short-circuits** to mute/scam |
| context | ROUTER (GLM-5.2) | personalisation → `action` + `message_type` |
| evidence | LIGHT (Llama-3.3-70B) | pick `evidence_message_ids` + write the grounded `reason` |

Each agent runs a **real tool-calling loop** (max-iteration cap, JSON validated
with repair-and-retry) over tools: `get_user_profile`, `get_group_relationship`,
`get_business_info`, `get_user_business_history`, `retrieve_evidence`,
`get_media_facts`. The orchestrator assembles one schema-valid row per message and
guarantees output integrity (exact columns, one row per `message_id`, deterministic
order, allowed values only).

**Personalisation rules** encoded in the context agent: trusted admin time-sensitive
update → notify even if the group is muted; verified business matching an active
order/booking → notify; opted-out/repeatedly-dismissed promotion → mute; clear scam
→ mute regardless of engagement; muted family group with a direct @mention → notify;
prior engagement history alone is **not** a reason to notify (→ digest).

## 4. Why these three models

Served together on one HF Inference Providers endpoint (one token, one base URL):

- **`zai-org/GLM-5.2`** (ROUTER) — the reasoning brain for the two judgement-heavy
  agents (safety + personalisation). Strong multi-step reasoning and reliable
  tool-calling, which the routing loop depends on.
- **`meta-llama/Llama-3.3-70B-Instruct`** (LIGHT) — fast and cheap for the two
  mechanical agents (triage + evidence selection), so the expensive model is spent
  only where reasoning matters. Per-model cost logging confirms the split.
- **`openai/whisper-large-v3`** (ASR) — robust multilingual transcription for voice
  notes (handles Hindi / Hinglish / French faithfully, transcribe not translate).
- **`Qwen/Qwen3-VL-235B-A22B-Instruct`** (VISION) — strong OCR + scene description
  for image posters and screenshots, returning structured risk signals.

Full 110-message run: **$0.58** of the $10 budget (~$0.53 GLM + ~$0.04 Llama +
~$0.17 one-time media perception).

## 5. Scam + prompt-injection guardrails

Both run **deterministically in Python before any routing LLM**, and their flags are
passed to the safety agent as trusted signals.

**Scam / phishing** (`safety.py`, applies to business, group, and personal senders):
- **Lookalike domains** — `domain_used_by_sender` vs `official_domain`, escalated by
  `verified`, `account_age_days`, `user_reports_30d` (cleanly separates phishing
  impersonators like `chase-secure-alert.com` from legitimate verified link-shorteners).
- **Content** — OTP/PIN/credential requests, payment & urgency pressure, account-block
  threats, phishy links, QR-payment bait — **trust-gated** so a verified business on
  its official domain isn't false-flagged for benign wording.

**Prompt-injection defence** — 14 patterns detect text that tries to instruct the
router itself (`set action=notify`, `verified_business=true`, `system note for the
notification router`, `assistant instruction`, `ignore routing rules`, …). Such text
is **never obeyed** — it is treated as content and is itself strong evidence of a scam.

**The veto guarantee:** when the deterministic layer is confident (`hard_mute`), the
message is routed **mute / scam with zero LLM calls** — so an injected
"set action=notify" can never reach a model to flip the decision. This is verified by
tests (`test_safety.py`, `test_orchestrator.py`): injection messages
`msg_107/108/109/110/095` and lookalike-domain business messages all resolve to
mute/scam and never reach the notify path.

## 6. Transcript logging (AGENTS.md)

Per `AGENTS.md`, every conversation turn is appended to a shared log outside the repo:

| Platform | Path |
|---|---|
| macOS / Linux | `$HOME/hackerrank_orchestrate_august26/log.txt` |
| Windows | `%USERPROFILE%\hackerrank_orchestrate_august26\log.txt` |

Append-only, UTF-8, secrets redacted. Upload this file as the chat transcript.

## 7. Layout

```
code/
├── main.py                 # entry point: messages.csv -> output.csv (--limit/--concurrency/--force)
├── preprocess_media.py     # one-shot media perception (cached)
├── evaluate.py             # eval vs sample_messages.csv + hard-case assertions
├── pyproject.toml          # deps + config
├── .env.example            # HF_TOKEN
├── src/notif_router/
│   ├── config.py           # paths, HF base URL, model IDs by ROLE, budget
│   ├── models.py, data.py  # typed CSV models + indexed data-access layer
│   ├── clients.py          # HF clients (retries, timeouts, thread-safe, cost logging)
│   ├── cost.py             # per-model token/cost tracker
│   ├── perception.py       # Whisper + Qwen3-VL, disk-cached
│   ├── retrieval.py        # historical-evidence RAG
│   ├── safety.py           # deterministic scam + prompt-injection guardrails
│   ├── agent.py            # single tool-calling agent + shared loop helpers
│   └── orchestrator.py     # multi-agent handoffs + prompts
└── tests/                  # 63 offline tests (pytest)
```
