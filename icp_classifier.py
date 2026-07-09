"""
Goodera GTM — Weekly LinkedIn Engagement -> ICP Classifier (Assignment Part 1)

Pulls everyone who engaged with Goodera's LinkedIn posts in the last 30 days
(comments + reactions), then classifies each unique person against Goodera's ICP:

    Rule 1  Company size   >= 1,000 employees          (deterministic, from company scrape)
    Rule 2  Geography      US-based company            (deterministic: HQ in US OR a US office)
    Rule 3  Industry       Prime (P1) / Non-Prime (P2) (LLM — tiering, never a gate)
    Rule 4  Persona        leads/influences volunteering (LLM — with CSR-false-positive handling)

    IN-ICP  = size_pass AND geo_pass AND persona_pass
    Priority = P1 (Prime industry) or P2 (Non-Prime) — P2 is kept, not dropped.

Pipeline (each Apify actor is a pluggable input; the classifier doesn't care about the source):

    [1] company-posts                      -> post ids from the last 30 days
    [2] post-comment-reaction-extractor    -> engagers {name, headline, profile_url}
          -> dedup by profile_url
          -> drop self-identified Goodera insiders (headline contains "goodera")
    [3] linkedin-profile-scraper           -> title / about + current company URL
          -> dedup company urls
    [4] linkedin-company-scraper           -> employees, industry, specialities, HQ/offices
    [5] classify (deterministic gates first, LLM only on survivors) -> scored CSV

Designed to run weekly (see .github/workflows/weekly-run.yml). Every run writes a
timestamped CSV to runs/ so week-over-week deltas are versioned in git.

Run:  python icp_classifier.py            (reads .env / environment)
Env:  APIFY_TOKEN + an LLM key. LLM is pluggable (bring your own provider/key) — see
      llm.py and the README "Bring your own LLM" section.
      Optional: GOODERA_COMPANY_URL, POST_LOOKBACK, LLM_PROVIDER, LLM_MODEL, LLM_BASE_URL.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import datetime, timezone
from typing import Any, Iterable, Literal, Optional

from apify_client import ApifyClient
from pydantic import BaseModel

from llm import get_llm  # pluggable LLM transport (bring your own provider/key)

try:  # optional: load a local .env for convenient local runs
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


# ============================================================
# CONFIG
# ============================================================
APIFY_TOKEN = os.environ.get("APIFY_TOKEN", "")

GOODERA_COMPANY_URL = os.environ.get(
    "GOODERA_COMPANY_URL", "https://www.linkedin.com/company/goodera/"
)
POST_LOOKBACK = os.environ.get("POST_LOOKBACK", "month")  # 1h|24h|week|month|3months|...

# LLM provider/model/key are configured via env and resolved in llm.py (bring your own
# key). Default = anthropic + claude-opus-4-8. See README "Bring your own LLM".

# Apify actor IDs (username/name form is accepted by the client)
POSTS_ACTOR = "unseenuser/company-posts"
ENGAGE_ACTOR = "unseenuser/linkedin-post-comment-reaction-extractor-no-cookies"
PROFILE_ACTOR = "harvestapi/linkedin-profile-scraper"
COMPANY_ACTOR = "unseenuser/linkedin-company-scraper"

MIN_EMPLOYEES = 1000
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")


def log(msg: str) -> None:
    print(f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] {msg}", flush=True)


# ============================================================
# APIFY HELPER
# ============================================================
def run_actor(client: ApifyClient, actor_id: str, run_input: dict) -> list[dict]:
    """Run an actor to completion and return all dataset items."""
    log(f"  -> actor {actor_id} ...")
    run = client.actor(actor_id).call(run_input=run_input)
    if not run or not run.get("defaultDatasetId"):
        log(f"     actor {actor_id} returned no dataset")
        return []
    items = list(client.dataset(run["defaultDatasetId"]).iterate_items())
    log(f"     {len(items)} items")
    return items


# ============================================================
# [1] POSTS
# ============================================================
def get_post_ids(client: ApifyClient) -> list[str]:
    items = run_actor(
        client,
        POSTS_ACTOR,
        {"companyUrls": [GOODERA_COMPANY_URL], "max_posts": 0, "date_filter": POST_LOOKBACK},
    )
    # prefer the full post URL (the extractor accepts it unambiguously); fall back to the URN id
    post_ids = [it.get("post_url") or it.get("post_id") for it in items if it.get("post_url") or it.get("post_id")]
    log(f"[1] {len(post_ids)} posts in last '{POST_LOOKBACK}'")
    return post_ids


# ============================================================
# [2] ENGAGERS  (+ dedup, + Goodera-insider filter)
# ============================================================
def get_engagers(client: ApifyClient, post_ids: list[str]) -> list[dict]:
    if not post_ids:
        return []
    items = run_actor(
        client,
        ENGAGE_ACTOR,
        {
            "posts": post_ids,
            "sortBy": "recent",
            "includeComments": True,
            "includeReactions": True,
            "reactionType": "ALL",
            "commentsLimit": 0,
            "reactionsLimit": 0,
        },
    )

    # Merge comments + reactions into one person record, deduped by profile_url.
    by_url: dict[str, dict] = {}
    for it in items:
        dt = it.get("data_type")
        if dt == "comment":
            person, kind = it.get("author") or {}, "comment"
        elif dt == "reaction":
            person, kind = it.get("reactor") or {}, "reaction"
        else:
            continue
        url = (person.get("profile_url") or "").split("?")[0].rstrip("/")
        if not url:
            continue
        rec = by_url.setdefault(
            url,
            {
                "name": person.get("name", ""),
                "headline": person.get("headline", ""),
                "profile_url": url,
                "engagement": set(),
            },
        )
        rec["engagement"].add(kind)
        if not rec["headline"] and person.get("headline"):
            rec["headline"] = person["headline"]

    engagers = list(by_url.values())
    log(f"[2] {len(engagers)} unique engagers (deduped by profile)")

    # [2.5] drop self-identified Goodera insiders (bio mentions Goodera) — cheap
    # pre-filter before the paid profile scrape. Best-effort: only catches people
    # who put "goodera" in their headline.
    survivors, dropped = [], []
    for r in engagers:
        (dropped if "goodera" in (r["headline"] or "").lower() else survivors).append(r)
    log(f"[2.5] dropped {len(dropped)} Goodera insiders -> {len(survivors)} to enrich")
    return survivors


# ============================================================
# [3] PROFILES  -> persona fields + current company URL
# ============================================================
def _first(seq: Optional[list], default=None):
    return seq[0] if seq else default


def enrich_profiles(client: ApifyClient, engagers: list[dict]) -> None:
    """Mutates each engager in place with: title, about, company_name, company_url."""
    urls = [e["profile_url"] for e in engagers]
    if not urls:
        return
    items = run_actor(
        client,
        PROFILE_ACTOR,
        {"profileScraperMode": "Profile details no email ($4 per 1k)", "urls": urls},
    )

    # Index scraped profiles. The reliable join key is originalQuery.url — the exact URL
    # we passed in (the engager's URN-form /in/ACoAA... URL). linkedinUrl/publicIdentifier
    # are the resolved *vanity* slug and won't match the URN form, so key on all three.
    idx: dict[str, dict] = {}
    for p in items:
        oq = (p.get("originalQuery") or {}).get("url")
        for key in (oq, p.get("linkedinUrl"), p.get("publicIdentifier")):
            if key:
                idx[key.split("?")[0].rstrip("/")] = p

    for e in engagers:
        p = idx.get(e["profile_url"]) or idx.get(e["profile_url"].rsplit("/", 1)[-1])
        if not p:
            e["status"] = "UNRESOLVED_PROFILE"
            continue
        cur = _first(p.get("currentPosition")) or {}
        exp = _first(p.get("experience")) or {}
        company_url = cur.get("companyLinkedinUrl") or exp.get("companyLinkedinUrl")
        e["title"] = cur.get("position") or exp.get("position") or p.get("headline", "")
        e["about"] = (p.get("about") or "")[:1500]
        e["company_name"] = cur.get("companyName") or exp.get("companyName") or ""
        e["company_url"] = (company_url or "").split("?")[0].rstrip("/")
        if not e["company_url"]:
            e["status"] = "UNRESOLVED_COMPANY"


# ============================================================
# [4] COMPANIES  -> firmographics
# ============================================================
def enrich_companies(client: ApifyClient, engagers: list[dict]) -> dict[str, dict]:
    company_urls = sorted({e.get("company_url") for e in engagers if e.get("company_url")})
    if not company_urls:
        return {}
    log(f"[4] {len(company_urls)} unique companies to scrape")
    items = run_actor(
        client, COMPANY_ACTOR, {"mode": "get_company", "profileCompanies": company_urls}
    )

    companies: dict[str, dict] = {}
    for c in items:
        key = (c.get("inputQuery") or c.get("linkedinUrl") or "").split("?")[0].rstrip("/")
        if not key:
            continue
        emp = c.get("employeeCount")
        if not emp:
            emp = (c.get("employeeCountRange") or {}).get("start")
        hq = ((c.get("headquarter") or {}).get("parsed") or {}).get("countryCode")
        locs = c.get("locations") or []
        us_office = hq == "US" or any(
            ((l.get("parsed") or {}).get("countryCode")) == "US" for l in locs
        )
        companies[key] = {
            "name": c.get("name", ""),
            "employees": emp,
            "hq_country": hq,
            "us_office": bool(us_office),
            "industries": [i.get("name") for i in (c.get("industries") or []) if i.get("name")],
            "hierarchy": [i.get("hierarchy") for i in (c.get("industries") or []) if i.get("hierarchy")],
            "specialities": c.get("specialities") or [],
            "description": (c.get("description") or "")[:1200],
            "tagline": c.get("tagline", ""),
        }
    return companies


# ============================================================
# [5] CLASSIFY  — deterministic gates first, LLM only on survivors
# ============================================================
class PersonaResult(BaseModel):
    in_persona: bool
    matched_signal: str  # e.g. "CSR", "ESG", "Social Impact", or "none"
    is_false_positive: bool  # true if it looked like a match but isn't (e.g. CSR = Customer Success Rep)
    reasoning: str


class IndustryResult(BaseModel):
    bucket: Literal["Prime", "Non-Prime"]
    category: str  # which Prime bucket, or the real-world industry if Non-Prime
    reasoning: str


PERSONA_SYS = """You classify whether a LinkedIn profile belongs to someone who LEADS or \
INFLUENCES corporate employee-volunteering / CSR / social-impact programs — the buyer or \
champion for a managed corporate-volunteering service.

IN-PERSONA signals (title or role clearly about one of these): Social Impact, CSR / Corporate \
Social Responsibility, Corporate Citizenship, Philanthropy, Community Impact / Community \
Engagement / Community Affairs, Foundation / Head of Foundation, Employee Engagement, Employee \
Giving / Workplace Giving, Sustainability, ESG, Corporate Responsibility, Volunteering programs.

EXCLUDE false positives — return in_persona=false and is_false_positive=true when the acronym or \
word matches but the role does not:
- "CSR" meaning Customer Success/Service Representative (sales/support), not Corporate Social Responsibility
- "Community" meaning developer-community, community management/marketing, or real-estate/property community
- "Engagement" meaning customer engagement, marketing engagement, or HR employee-engagement-survey tooling
- generic HR, recruiting, marketing, sales, or comms roles with no volunteering/CSR/social-impact mandate

Only return in_persona=true when the person plausibly owns or drives a CSR / social-impact / \
employee-volunteering program. When unsure, prefer false."""

INDUSTRY_SYS = """You bucket a company as "Prime" (Priority 1) or "Non-Prime" (Priority 2) for a \
corporate-volunteering vendor selling to large US enterprises.

PRIME (Priority 1):
- Technology / Software — BUT NOT large IT-services / outsourcing firms (e.g. Infosys, TCS, Wipro, \
  Cognizant, Accenture, Capgemini, Genpact, HCL, Tech Mahindra style body-shops)
- Financial Services (banks, insurance, asset management, fintech, payments)
- Professional Services (consulting, law, accounting, advertising/marketing agencies, research)
- Healthcare — BUT NOT hospital chains / direct-care providers (exclude hospital systems, clinics)

NON-PRIME (Priority 2): everything else (retail, manufacturing, energy, logistics, telecom, media, \
FMCG, hospitality, education, government, nonprofit, large IT-services, hospital chains, etc.)

Use the industry labels, the LinkedIn industry hierarchy, the specialities, and the description \
together — the raw LinkedIn industry label is often wrong (e.g. an AI lab labelled "Research"). \
Non-Prime is NOT a rejection; it is a lower-priority bucket."""


def classify_persona(llm, e: dict) -> PersonaResult:
    content = (
        f"Name: {e.get('name','')}\n"
        f"Headline: {e.get('headline','')}\n"
        f"Current title: {e.get('title','')}\n"
        f"About (excerpt): {e.get('about','')}"
    )
    return llm.structured(PERSONA_SYS, content, PersonaResult)


def classify_industry(llm, comp: dict) -> IndustryResult:
    content = (
        f"Company: {comp.get('name','')}\n"
        f"LinkedIn industries: {', '.join(comp.get('industries') or []) or 'n/a'}\n"
        f"Industry hierarchy: {', '.join(comp.get('hierarchy') or []) or 'n/a'}\n"
        f"Specialities: {', '.join(comp.get('specialities') or []) or 'n/a'}\n"
        f"Tagline: {comp.get('tagline','')}\n"
        f"Description (excerpt): {comp.get('description','')}"
    )
    return llm.structured(INDUSTRY_SYS, content, IndustryResult)


def _format_persona(p: PersonaResult) -> str:
    return (
        f"{'MATCH' if p.in_persona else 'no match'} [{p.matched_signal}]"
        f"{' (false-positive filtered)' if p.is_false_positive else ''}: {p.reasoning}"
    )


def _format_industry(i: IndustryResult) -> str:
    return f"{i.bucket} ({i.category}): {i.reasoning}"


def _base_row(e: dict) -> dict:
    return {
        "name": e.get("name", ""),
        "profile_url": e.get("profile_url", ""),
        "engagement": "+".join(sorted(e.get("engagement", []))),
        "company_name": e.get("company_name", ""),
        "company_url": e.get("company_url", ""),
        "employees": "",
        "hq_country": "",
        "industry": "",
        "in_icp": "NO",
        "priority": "",
        "reason_size": "",
        "reason_geo": "",
        "reason_persona": "",
        "reason_industry": "",
        "status": e.get("status", "OK"),
    }


def apply_gates(e: dict, companies: dict[str, dict]) -> tuple[dict, str]:
    """Deterministic Rules 1 & 2. Returns (row, verdict).
    verdict in {"UNRESOLVED", "OUT_GATE", "NEEDS_ICP"} — NEEDS_ICP rows still need the LLM."""
    row = _base_row(e)
    comp = companies.get(e.get("company_url", ""))
    if e.get("status", "OK") != "OK" or not comp:
        row["in_icp"] = "UNRESOLVED"
        row["reason_size"] = row["reason_geo"] = "no resolvable company"
        return row, "UNRESOLVED"

    row["company_name"] = comp["name"] or row["company_name"]
    row["employees"] = comp["employees"] or ""
    row["hq_country"] = comp["hq_country"] or ""
    row["industry"] = ", ".join(comp["industries"]) or ""

    size_pass = bool(comp["employees"]) and comp["employees"] >= MIN_EMPLOYEES
    row["reason_size"] = (
        f"{comp['employees']} employees {'>=' if size_pass else '<'} {MIN_EMPLOYEES}"
        if comp["employees"]
        else "employee count unknown"
    )
    geo_pass = comp["us_office"]
    row["reason_geo"] = (
        f"US {'HQ' if comp['hq_country'] == 'US' else 'office'} present"
        if geo_pass
        else f"no US presence (HQ={comp['hq_country'] or '?'})"
    )
    if not (size_pass and geo_pass):
        row["reason_persona"] = "skipped (failed size/geo gate)"
        return row, "OUT_GATE"
    return row, "NEEDS_ICP"


def gate_records(engagers: list[dict], companies: dict[str, dict]) -> tuple[list[dict], list[dict]]:
    """Split engagers into finalized `decided` rows and `pending` items awaiting the LLM ICP check."""
    decided, pending = [], []
    for e in engagers:
        row, verdict = apply_gates(e, companies)
        if verdict == "NEEDS_ICP":
            pending.append({"engager": {**e, "engagement": sorted(e.get("engagement", []))}, "row": row})
        else:
            decided.append(row)
    return decided, pending


def apply_icp_verdict(row: dict, persona: PersonaResult, industry: Optional[IndustryResult]) -> None:
    """Rule 4 (persona gate) + Rule 3 (industry tiering) applied to a NEEDS_ICP row."""
    row["reason_persona"] = _format_persona(persona)
    if not persona.in_persona:
        return
    row["in_icp"] = "YES"
    if industry is not None:
        row["priority"] = "P1" if industry.bucket == "Prime" else "P2"
        row["reason_industry"] = _format_industry(industry)


def classify_pending_api(pending: list[dict], companies: dict[str, dict]) -> None:
    """LLM ICP check via the pluggable provider (needs a key). Cost-smart: industry only on IN rows."""
    llm = get_llm()
    industry_cache: dict[str, IndustryResult] = {}
    for i, item in enumerate(pending, 1):
        e, row = item["engager"], item["row"]
        persona = classify_persona(llm, e)
        industry = None
        if persona.in_persona:
            cu = e["company_url"]
            if cu not in industry_cache:
                industry_cache[cu] = classify_industry(llm, companies[cu])
            industry = industry_cache[cu]
        apply_icp_verdict(row, persona, industry)
        log(f"  [{i}/{len(pending)}] {e.get('name','?')} -> {row['in_icp']} {row['priority']}")


def classify_from_decisions(pending: list[dict], decisions: dict) -> None:
    """Apply ICP decisions produced by Claude Code (no API key). `decisions` keyed by profile_url."""
    for item in pending:
        e, row = item["engager"], item["row"]
        d = decisions.get(e["profile_url"]) or {}
        if not d.get("persona"):
            row["reason_persona"] = "no decision provided for this profile"
            continue
        persona = PersonaResult(**d["persona"])
        industry = IndustryResult(**d["industry"]) if d.get("industry") else None
        apply_icp_verdict(row, persona, industry)


# ============================================================
# OUTPUT
# ============================================================
COLUMNS = [
    "name", "profile_url", "engagement", "company_name", "company_url",
    "employees", "hq_country", "industry", "in_icp", "priority",
    "reason_size", "reason_geo", "reason_persona", "reason_industry", "status",
]


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def write_scrape_bundle(decided: list[dict], pending: list[dict], companies: dict[str, dict]) -> str:
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"scrape_{_stamp()}.json")
    bundle = {
        "meta": {"created": datetime.now(timezone.utc).isoformat(), "min_employees": MIN_EMPLOYEES},
        "decided": decided,   # rows already final (failed size/geo gate, or unresolved)
        "pending": pending,   # passed size+geo; each needs persona (+industry) — the LLM ICP check
        "companies": companies,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2, default=str)
    return path


def load_bundle(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_csv(rows: list[dict]) -> str:
    os.makedirs(OUT_DIR, exist_ok=True)
    order = {"YES": 0, "NO": 1, "UNRESOLVED": 2}
    rows.sort(key=lambda r: (order.get(r["in_icp"], 3), r.get("priority") or "z", r.get("company_name", "")))
    path = os.path.join(OUT_DIR, f"icp_engagers_{_stamp()}.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in COLUMNS})
    return path


def _finish(decided: list[dict], pending: list[dict]) -> None:
    rows = decided + [p["row"] for p in pending]
    path = write_csv(rows)
    n_in = sum(1 for r in rows if r["in_icp"] == "YES")
    n_p1 = sum(1 for r in rows if r.get("priority") == "P1")
    n_p2 = sum(1 for r in rows if r.get("priority") == "P2")
    log("=== DONE ===")
    log(f"  rows        : {len(rows)}")
    log(f"  in-ICP      : {n_in}  (P1={n_p1}, P2={n_p2})")
    log(f"  output      : {path}")


# ============================================================
# STAGES 1-4 (Apify scraping — needs APIFY_TOKEN)
# ============================================================
def scrape_stage(client: ApifyClient) -> tuple[list[dict], dict[str, dict]]:
    post_ids = get_post_ids(client)
    if not post_ids:
        sys.exit("No posts found for the lookback window — nothing to do.")
    engagers = get_engagers(client, post_ids)
    if not engagers:
        sys.exit("No engagers found.")
    enrich_profiles(client, engagers)
    companies = enrich_companies(client, engagers)
    return engagers, companies


# ============================================================
# CLI
# ============================================================
def main() -> None:
    ap = argparse.ArgumentParser(
        description="Goodera weekly LinkedIn-engagement -> ICP classifier. "
        "Python scrapes (Apify) + runs the deterministic size/geo gates; the LLM ICP check "
        "(persona + industry) is done by the API (`run`/`classify`) OR by Claude Code "
        "(`scrape` -> /icp-classify -> `finalize`)."
    )
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("run", help="full pipeline incl. LLM ICP check via API key -> CSV (used by the weekly cron)")
    sub.add_parser("scrape", help="scrape + deterministic gates only -> runs/scrape_<date>.json (LLM step left pending)")
    p_c = sub.add_parser("classify", help="run the LLM ICP check on a scrape bundle via API -> CSV")
    p_c.add_argument("--scrape", required=True, help="path to runs/scrape_<date>.json")
    p_f = sub.add_parser("finalize", help="apply Claude-Code ICP decisions to a scrape bundle -> CSV (no key)")
    p_f.add_argument("--scrape", required=True, help="path to runs/scrape_<date>.json")
    p_f.add_argument("--decisions", required=True, help="path to the decisions JSON produced by Claude Code")
    args = ap.parse_args()
    cmd = args.cmd or "run"

    if cmd in ("run", "scrape"):
        if not APIFY_TOKEN:
            sys.exit("APIFY_TOKEN not set (env or .env).")
        client = ApifyClient(APIFY_TOKEN)
        log(f"=== Goodera LinkedIn -> ICP classifier ({cmd}) ===")
        engagers, companies = scrape_stage(client)
        decided, pending = gate_records(engagers, companies)
        log(f"[gates] {len(pending)} passed size+geo (need ICP check), {len(decided)} decided")
        if cmd == "scrape":
            path = write_scrape_bundle(decided, pending, companies)
            log("=== SCRAPE DONE (LLM ICP check pending) ===")
            log(f"  pending ICP : {len(pending)}")
            log(f"  bundle      : {path}")
            log("  next: `/icp-classify` in Claude Code, or "
                "`python icp_classifier.py classify --scrape <bundle>`")
        else:
            classify_pending_api(pending, companies)
            _finish(decided, pending)

    elif cmd == "classify":
        b = load_bundle(args.scrape)
        log(f"=== ICP check via API on {args.scrape} ({len(b['pending'])} pending) ===")
        classify_pending_api(b["pending"], b["companies"])
        _finish(b["decided"], b["pending"])

    elif cmd == "finalize":
        b = load_bundle(args.scrape)
        with open(args.decisions, encoding="utf-8") as f:
            decisions = json.load(f)
        log(f"=== finalizing {args.scrape} with {len(decisions)} Claude decisions ===")
        classify_from_decisions(b["pending"], decisions)
        _finish(b["decided"], b["pending"])


if __name__ == "__main__":
    main()
