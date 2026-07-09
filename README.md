# Weekly LinkedIn Engagement → ICP Classifier

**Goodera GTM Engineer assignment — Part 1.**

Pulls everyone who engaged with Goodera's LinkedIn posts in the last 30 days
(comments + reactions), enriches each unique person and their company, and scores
them against Goodera's ICP. Built to run **every week** on GitHub Actions and drop a
deduplicated, reasoned CSV that's ready for a sheet or HubSpot.

---

## The ICP (from the assignment)

A profile is **in-ICP** only if it clears all three hard gates; industry then *tiers* it:

| # | Rule | How it's decided |
|---|------|------------------|
| 1 | **Company size ≥ 1,000 employees** | deterministic — from the company scrape |
| 2 | **US-based** | deterministic — HQ in the US **or** a US office location |
| 4 | **Persona leads/influences volunteering** | **LLM** — Social Impact / CSR / Philanthropy / Community Impact / Foundation / Employee Engagement / ESG, **with CSR-false-positive handling** (CSR ≠ Customer Success Rep) |
| 3 | **Industry — Prime / Non-Prime** | **LLM** — *tiering, not a gate*. Prime → **Priority 1**, Non-Prime → **Priority 2**. P2s are kept. |

```
IN-ICP = size_pass AND geo_pass AND persona_pass
Priority = P1 (Prime industry) | P2 (Non-Prime)
```

**Why the split between deterministic and LLM?** Size and geography are lookups —
no judgment needed. Prime/Non-Prime and persona are exactly the fuzzy calls an LLM
should make: the carve-outs ("Technology *excluding large IT-services firms*",
"Healthcare *excluding hospital chains*", "CSR *≠ Customer Success Rep*") are judgment,
not string matching. The LLM gets the LinkedIn industry label **plus** the industry
hierarchy, specialities, and description, because the raw label is often wrong (an AI
lab shows up as "Research").

---

## Pipeline

```
[1] company-posts ─────────────────► Goodera post IDs (last 30 days)
[2] post-comment-reaction-extractor ► engagers {name, headline, profile_url}
        └─ dedup by profile URL
        └─ [2.5] drop self-identified Goodera insiders (headline contains "goodera")
[3] linkedin-profile-scraper ───────► title / about + current company URL
        └─ dedup company URLs
[4] linkedin-company-scraper ───────► employees, industry, specialities, HQ + offices
[5] classify ───────────────────────► size+geo gates (free) → persona (LLM) → industry P1/P2 (LLM)
                                       → deduplicated, reasoned CSV
```

Stages [1]–[4] are Apify actors; stage [5] is the product. **Stage [1] is a pluggable
input** — with LinkedIn page-admin access you'd export engagers natively; without it we
scrape. The classifier doesn't care where the engager list comes from.

**Cost-smart ordering:** the two *free* deterministic gates run first, then the LLM ICP
check happens only on survivors — persona on people who pass size+geo, and the industry
bucket only on people who are already IN (cached per company). No wasted LLM spend.

Each Apify actor / model is one config constant at the top of `icp_classifier.py`.

---

## The seam: Python scrapes, the LLM does the ICP check

The CLI splits cleanly at the deterministic/LLM boundary, so **the ICP judgment can be
done by an API *or* by Claude Code** — the scraping and gates are identical either way.

```
python icp_classifier.py scrape     # [1-4] Apify + size/geo gates -> runs/scrape_<date>.json
python icp_classifier.py classify --scrape runs/scrape_<date>.json   # LLM check via API -> CSV
python icp_classifier.py finalize --scrape ... --decisions ...       # apply Claude-Code decisions -> CSV
python icp_classifier.py run         # all-in-one (scrape + API ICP check) — used by the weekly cron
```

### Path A — automated (API key)  ·  used by the weekly cron
```bash
pip install -r requirements.txt
cp .env.example .env            # APIFY_TOKEN + an LLM key (default: ANTHROPIC_API_KEY)
python icp_classifier.py run
```

### Path B — Claude Code does the ICP check (no LLM key)
Python does the scraping + deterministic filters; **Claude Code** does the persona/industry
judgment. Open this repo in Claude Code and:
```bash
python icp_classifier.py scrape         # produces runs/scrape_<date>.json
```
```
/icp-classify                            # Claude reads the bundle, applies the same prompts,
                                         # writes runs/decisions_<date>.json, runs `finalize`
```
`/icp-classify` is a project slash command (`.claude/commands/icp-classify.md`). It uses
Claude Code's own reasoning instead of a metered API call — handy for a one-off run when you
don't want to wire up a key. (The weekly cron still uses Path A, since a scheduled job can't
invoke interactive Claude Code.)

**Output** (both paths) → `runs/icp_engagers_YYYY-MM-DD.csv`, sorted IN-first (P1 before P2),
one row per unique person with a **reason per rule**:

`name · profile_url · engagement · company · company_url · employees · hq_country ·
industry · in_icp · priority · reason_size · reason_geo · reason_persona · reason_industry · status`

### Weekly automation

`.github/workflows/weekly-run.yml` runs `run` every Monday 06:00 UTC (and on-demand via
*Run workflow*). Set repo secrets `APIFY_TOKEN` and `ANTHROPIC_API_KEY`. Each run commits
that week's CSV to `runs/`, so **week-over-week deltas are versioned in git** — and also
uploads it as a downloadable artifact.

---

## Bring your own LLM (plug-and-play, no code changes)

The two classification prompts and their Pydantic schemas are **provider-agnostic and
live in one place** (`icp_classifier.py`). Only the API transport differs, and that's
isolated in `llm.py`. Switching provider is a **config change, never a code change** —
set a few env vars (or GitHub repo variables/secrets) and go.

| Provider | `LLM_PROVIDER` | `LLM_MODEL` (example) | `LLM_BASE_URL` | Key var |
|----------|---------------|-----------------------|----------------|---------|
| **Anthropic** (default) | `anthropic` | `claude-opus-4-8` | — | `ANTHROPIC_API_KEY` |
| OpenAI | `openai` | `gpt-4.1-mini` | — | `OPENAI_API_KEY` |
| Google Gemini | `openai` | `gemini-2.0-flash` | `https://generativelanguage.googleapis.com/v1beta/openai/` | `LLM_API_KEY` |
| OpenRouter | `openai` | any routed model | `https://openrouter.ai/api/v1` | `LLM_API_KEY` |
| Groq | `openai` | `llama-3.3-70b-versatile` | `https://api.groq.com/openai/v1` | `LLM_API_KEY` |
| Local (Ollama / LM Studio) | `openai` | `llama3.1` | `http://localhost:11434/v1` | `LLM_API_KEY` (any value) |

*Model IDs above are examples — use whatever your provider currently offers.*

**How it works:** the `openai` backend is the OpenAI SDK, which speaks to **any
OpenAI-compatible endpoint** via `LLM_BASE_URL` — so one backend covers OpenAI, Gemini,
OpenRouter, Groq, Together, Fireworks, LiteLLM, and local models. It uses native
structured outputs where the provider supports JSON-schema, and transparently falls back
to JSON-mode + Pydantic validation where it doesn't. Anthropic stays on its **native SDK**
(`messages.parse`) because that's where structured-output support is strongest. Either
way, every call returns a validated `{decision, reason}` object.

```bash
# e.g. run the whole thing on Groq instead of Claude — no code edits:
LLM_PROVIDER=openai LLM_MODEL=llama-3.3-70b-versatile \
LLM_BASE_URL=https://api.groq.com/openai/v1 LLM_API_KEY=gsk_... \
python icp_classifier.py
```

**Model cost note:** on the default Anthropic path, `claude-haiku-4-5` is ~5× cheaper
than `claude-opus-4-8` for the weekly run and plenty capable for this bucketing —
`LLM_MODEL=claude-haiku-4-5`.

---

## Where it breaks at scale (and the honest limitations)

- **Follows aren't obtainable.** LinkedIn exposes no way to list who *followed* a page
  without page-admin. Scope here is **likes + comments + reposts**; follows would come
  from the native page-analytics export in the admin path.
- **Insider filter is best-effort.** [2.5] only removes people who put "goodera" in their
  headline. Someone who doesn't self-identify won't be caught — full suppression needs an
  employee list (e.g. an Apify LinkedIn people-search on the Goodera company page, diffed
  each run).
- **Company-URL resolution is the fragile join.** A person with no resolvable current
  company (freelancer, stealth, missing company page) can't be firmographically scored —
  those rows are flagged `UNRESOLVED` rather than silently dropped.
- **Cost/rate-limits at volume.** At a few hundred engagers/week the profile + company
  scrapes and LLM calls are cheap. At 10k+/week, the per-profile scrape and the
  company-URL lookups dominate — the fix is the **Message Batches API** (50% cheaper LLM,
  used for the persona + industry passes) and a persistent company cache so a company is
  scraped/classified once, not every week.
- **Scraper fragility.** Cookie-less LinkedIn scrapers degrade when LinkedIn changes
  markup; the actors are swappable (one constant each) precisely so a broken source can be
  replaced without touching the classifier.

---

## Last mile (documented, not built)

The CSV is the deliverable format the assignment names. The obvious next hops:
- **Google Sheets** — a `gspread` service-account writer appends each run to a live tab.
- **HubSpot** — map the columns to a custom object / contact properties via the HubSpot
  API, upserting on `profile_url`, and set `icp_priority` (P1/P2) + the per-rule reasons
  as properties so a sequence can route on them.
