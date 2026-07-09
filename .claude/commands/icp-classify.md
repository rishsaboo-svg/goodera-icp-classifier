---
description: Run the ICP check (persona + industry) on the latest scrape bundle using Claude Code — no LLM API key needed
---

You are the ICP-check step of the Goodera LinkedIn→ICP classifier. Python has already
done the scraping (Apify) and the deterministic size/geo gates. Your job is the LLM
judgment step — persona + industry — on the profiles that passed those gates.

Do this:

1. Find the newest `runs/scrape_*.json` in this repo (unless a path was given in $ARGUMENTS).
   Read its `pending` array (each item = `{engager, row}`) and its `companies` map.

2. Read the exact classification criteria from `icp_classifier.py` — the `PERSONA_SYS`
   and `INDUSTRY_SYS` strings. Apply them verbatim so your judgment matches the API path.
   In short:
   - **Persona (Rule 4):** does this person LEAD or INFLUENCE corporate volunteering / CSR /
     social-impact? Match on Social Impact, CSR, Philanthropy, Community Impact, Foundation,
     Employee Engagement, ESG, Sustainability, Corporate Citizenship, etc. **Exclude false
     positives** — CSR = Customer Success/Service Rep, "community" = dev-community/property,
     generic HR/marketing/sales. When unsure, prefer `in_persona: false`.
   - **Industry (Rule 3, only if in_persona):** bucket the person's company (look it up in
     `companies` by `engager.company_url`) as **Prime** or **Non-Prime**. Prime = Technology
     (NOT large IT-services bodyshops), Financial Services, Professional Services, Healthcare
     (NOT hospital chains). Everything else Non-Prime. Use the industries + hierarchy +
     specialities + description together — the raw LinkedIn label is often wrong.

3. For each `pending` engager, decide persona; if `in_persona`, also decide the company's
   industry bucket. Write a decisions file `runs/decisions_<same-date>.json` keyed by
   `engager.profile_url`, in exactly this shape:

   ```json
   {
     "https://www.linkedin.com/in/jane-doe": {
       "persona":  {"in_persona": true, "matched_signal": "CSR", "is_false_positive": false, "reasoning": "Director of Corporate Social Responsibility"},
       "industry": {"bucket": "Prime", "category": "Financial Services", "reasoning": "global bank"}
     },
     "https://www.linkedin.com/in/john-smith": {
       "persona":  {"in_persona": false, "matched_signal": "none", "is_false_positive": true, "reasoning": "CSR here = Customer Success Rep"},
       "industry": null
     }
   }
   ```

4. Run: `python icp_classifier.py finalize --scrape <bundle> --decisions <decisions>`
   and report the summary (rows, in-ICP, P1/P2, output CSV path).

Be decisive and terse per profile. This is the same judgment the API path makes — you are
just doing it with Claude Code's own reasoning instead of a metered API call.
