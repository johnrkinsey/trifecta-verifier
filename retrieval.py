"""
Trifecta V4.2 — Real Retrieval Module (R2)
==========================================
Drop-in replacement for the simulated R2 in trifecta_v4_2.py.

Sources (all free, no API key required):
  - Wikipedia API        → factual claims, entities, dates, science
  - GDELT Project API    → recent news events, corporate actions
  - Google Fact Check    → known misinformation (requires free API key)
  - DuckDuckGo Instant   → quick entity lookups (no key)
  - US .gov lookup       → cabinet/officers (state.gov, whitehouse.gov),
                           corporate filings (sec.gov), FDA approvals,
                           NASA mission science (ntrs.nasa.gov)
  - WHO API              → pandemic declarations, ICD classifications (who.int)

Usage:
  from retrieval import retrieve_and_ground

  result = retrieve_and_ground(claim, scores)
  # result matches the dict schema expected by trifecta_v4_2.regime2_grounded_correction()

To wire into trifecta_v4_2.py, replace the call:
  r2 = regime2_grounded_correction(client, claim, scores, anchor_override, adversarial)
with:
  from retrieval import retrieve_and_ground
  r2 = retrieve_and_ground(claim, scores, client=client)

Requirements:
  pip install anthropic requests
"""

from __future__ import annotations

import re
import json
import time
import urllib.parse
from typing import Optional
import datetime
import requests

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

WIKIPEDIA_API  = "https://en.wikipedia.org/api/rest_v1/page/summary/{title}"
WIKIPEDIA_SRCH = "https://en.wikipedia.org/w/api.php"
GDELT_API      = "https://api.gdeltproject.org/api/v2/doc/doc"
DDG_INSTANT    = "https://api.duckduckgo.com/"

# Optional: set to enable Google Fact Check API
# Get free key at https://developers.google.com/fact-check/tools/api
GOOGLE_FACTCHECK_API_KEY = None
GOOGLE_FACTCHECK_URL     = "https://factchecktools.googleapis.com/v1alpha1/claims:search"

REQUEST_TIMEOUT = 8   # seconds
MAX_SNIPPET_LEN = 400

# US .gov endpoints (all public, no API key)
GOV_STATE_SECRETARY  = "https://www.state.gov/secretary/"
GOV_WH_CABINET       = "https://www.whitehouse.gov/administration/"
GOV_FDA_APPROVALS    = "https://api.fda.gov/drug/drugsfda.json?search=openfda.brand_name:{drug}&limit=3"
GOV_NASA_SEARCH      = "https://images-api.nasa.gov/search?q={query}&media_type=image,video&page_size=5"
GOV_NASA_NTRS        = "https://ntrs.nasa.gov/api/citations/search?q={query}&page[size]=3"

# WHO endpoints (public, no API key)
WHO_DISEASE_OUTBREAK = "https://www.who.int/api/news/newsitems?$filter=datacategory+eq+'QANDA'+or+datacategory+eq+'NEWSRELEASE'&$orderby=publishdate+desc&$top=10"
WHO_ICD_SEARCH       = "https://id.who.int/icd/release/11/2024-01/mms/search?q={query}&useFlexisearch=true&flatResults=true"

# ---------------------------------------------------------------------------
# Individual retrieval functions
# ---------------------------------------------------------------------------

def wikipedia_search(query: str, max_results: int = 3) -> list[dict]:
    """
    Search Wikipedia and return page summaries.
    Returns list of {"title", "snippet", "url", "source"}.
    """
    try:
        params = {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": max_results,
            "format": "json",
            "utf8": 1,
        }
        resp = requests.get(WIKIPEDIA_SRCH, params=params, timeout=REQUEST_TIMEOUT,
                           headers={"User-Agent": "Trifecta/3.0 (fact-verification)"})
        resp.raise_for_status()
        data = resp.json()
        results = []
        for item in data.get("query", {}).get("search", []):
            title = item["title"]
            snippet = re.sub(r"<[^>]+>", "", item.get("snippet", ""))
            results.append({
                "title": title,
                "snippet": snippet[:MAX_SNIPPET_LEN],
                "url": f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title)}",
                "source": "Wikipedia",
            })
        return results
    except Exception as e:
        return [{"error": str(e), "source": "Wikipedia"}]

def wikipedia_summary(title: str) -> dict:
    """
    Fetch the full summary for a specific Wikipedia article.
    Not called by retrieve_and_ground() but available for direct use.
    """
    try:
        url = WIKIPEDIA_API.format(title=urllib.parse.quote(title))
        resp = requests.get(url, timeout=REQUEST_TIMEOUT,
                           headers={"User-Agent": "Trifecta/3.0"})
        if resp.status_code == 404:
            return {"error": "Article not found", "source": "Wikipedia"}
        resp.raise_for_status()
        data = resp.json()
        return {
            "title": data.get("title", title),
            "snippet": data.get("extract", "")[:MAX_SNIPPET_LEN],
            "url": data.get("content_urls", {}).get("desktop", {}).get("page", ""),
            "source": "Wikipedia",
        }
    except Exception as e:
        return {"error": str(e), "source": "Wikipedia"}

def gdelt_search(query: str, max_results: int = 5, days_back: int = 365) -> list[dict]:
    """
    Search GDELT for news articles matching the query.
    GDELT covers global news in near-real-time.
    Returns list of {"title", "snippet", "url", "date", "source"}.
    """
    try:
        params = {
            "query": query,
            "mode": "artlist",
            "maxrecords": max_results,
            "format": "json",
            "timespan": f"{days_back}d",
            "sort": "relevance",
        }
        resp = requests.get(GDELT_API, params=params, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
        results = []
        for art in data.get("articles", []):
            results.append({
                "title": art.get("title", ""),
                "snippet": art.get("seendate", "") + " — " + art.get("title", ""),
                "url": art.get("url", ""),
                "date": art.get("seendate", ""),
                "source": f"GDELT ({art.get('domain', 'news')})",
            })
        return results
    except Exception as e:
        return [{"error": str(e), "source": "GDELT"}]

def duckduckgo_instant(query: str) -> dict:
    """
    DuckDuckGo Instant Answer API — quick entity/fact lookup.
    Good for well-known facts, definitions, and entity disambiguation.
    """
    try:
        params = {
            "q": query,
            "format": "json",
            "no_html": 1,
            "skip_disambig": 1,
        }
        resp = requests.get(DDG_INSTANT, params=params, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
        abstract = data.get("Abstract", "")
        answer   = data.get("Answer", "")
        return {
            "abstract": abstract[:MAX_SNIPPET_LEN] if abstract else "",
            "answer":   answer[:MAX_SNIPPET_LEN]   if answer   else "",
            "url":      data.get("AbstractURL", ""),
            "source":   data.get("AbstractSource", "DuckDuckGo"),
        }
    except Exception as e:
        return {"error": str(e), "source": "DuckDuckGo"}

def google_factcheck(query: str) -> list[dict]:
    """
    Google Fact Check Tools API.
    Requires GOOGLE_FACTCHECK_API_KEY to be set (free, ~1000 queries/day).
    Returns known fact-check verdicts for claims matching the query.
    """
    if not GOOGLE_FACTCHECK_API_KEY:
        return [{"error": "No API key set — skipping Google Fact Check", "source": "GoogleFactCheck"}]
    try:
        params = {
            "query": query,
            "key": GOOGLE_FACTCHECK_API_KEY,
            "languageCode": "en",
            "pageSize": 5,
        }
        resp = requests.get(GOOGLE_FACTCHECK_URL, params=params, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
        results = []
        for item in data.get("claims", []):
            review = item.get("claimReview", [{}])[0]
            results.append({
                "claim_text": item.get("text", ""),
                "verdict": review.get("textualRating", ""),
                "reviewer": review.get("publisher", {}).get("name", ""),
                "url": review.get("url", ""),
                "source": "GoogleFactCheck",
            })
        return results
    except Exception as e:
        return [{"error": str(e), "source": "GoogleFactCheck"}]


# ---------------------------------------------------------------------------
# US .gov authoritative lookup
# ---------------------------------------------------------------------------

# Patterns that trigger .gov lookup
_GOV_OFFICE_TERMS = re.compile(
    r'\b(?:Secretary of State|Secretary of Defense|Secretary of Treasury|Secretary of \w+|Attorney General|National Security Advisor|Chief of Staff|Press Secretary|Ambassador|cabinet|appointed|confirmed by Senate|Director of|Administrator of|Surgeon General|Chairman of the|Joint Chiefs|president|vice president|senator|governor|congressman|representative)\b',
    re.IGNORECASE
)
_GOV_CORPORATE_TERMS = re.compile(
    r'\b(?:acquired|acquisition|merger|merged|SEC filing|filed with SEC|Form 8-K|annual report|bankruptcy|IPO|went public)\b',
    re.IGNORECASE
)
_GOV_FDA_TERMS = re.compile(
    r'\b(?:FDA approved|FDA approval|approved by the FDA|recalled by|FDA recall|clinical trial|drug approval|authorized by FDA)\b',
    re.IGNORECASE
)
_GOV_NASA_TERMS = re.compile(
    r'\b(?:NASA|Perseverance|Curiosity|Ingenuity|Opportunity|Spirit|JWST|Hubble|James Webb|Artemis|Apollo|ISS|International Space Station|SpaceX|Voyager|Cassini|New Horizons|Mars rover|lunar|spacecraft|astronaut)\b',
    re.IGNORECASE
)
_WHO_TERMS = re.compile(
    r'\b(?:WHO|World Health Organization|pandemic|epidemic|outbreak|public health emergency|PHEIC|health emergency|declared.{0,20}pandemic|declared.{0,20}emergency|ICD-\d+|ICD\d+|disease classification|mental health disorder|disbandment|disbanded|member states|health regulation)\b',
    re.IGNORECASE
)

def gov_lookup(claim: str, entities: list[str]) -> list[dict]:
    """
    Query authoritative US .gov sources for political officer and corporate claims.

    Five sub-lookups, each triggered by claim content:
      1. state.gov / whitehouse.gov  → political appointments and cabinet officers
      2. sec.gov EDGAR full-text     → corporate acquisitions, mergers, filings
      3. api.fda.gov                 → drug approvals and recalls
      4. images-api.nasa.gov + ntrs  → NASA mission findings and science claims
      5. who.int API                 → WHO declarations, ICD classifications, outbreaks

    The key value: ABSENCE from these authoritative sources is strong negative
    evidence. "Elon Musk Secretary of State" → not found on state.gov → V stays high.
    "Perseverance found organic molecules" → confirmed in NASA NTRS → V drops low.
    "WHO declared pandemic" → not in who.int news feed → V stays high.

    Returns list of result dicts compatible with the existing retrieved[] schema.
    All errors are caught and returned as error entries — never raises.
    """
    results = []

    # ── Sub-lookup 1: Political appointments ──────────────────────────────
    if _GOV_OFFICE_TERMS.search(claim):
        # Scrape whitehouse.gov/administration for current cabinet
        try:
            resp = requests.get(
                GOV_WH_CABINET,
                timeout=REQUEST_TIMEOUT,
                headers={"User-Agent": "Trifecta/4.2 fact-verification (research)"},
            )
            if resp.status_code == 200:
                text = resp.text[:6000]  # first 6k chars covers cabinet listing
                # Extract any person names mentioned in the claim that appear on page
                person_hits = []
                for entity in entities:
                    if len(entity) > 3 and entity[0].isupper():
                        if entity.lower() in text.lower():
                            person_hits.append(entity)
                # Build a meaningful snippet
                if person_hits:
                    snippet = f"whitehouse.gov/administration page mentions: {person_hits}. "\
                              f"Page length {len(text)} chars retrieved successfully."
                else:
                    snippet = (f"whitehouse.gov/administration retrieved ({len(text)} chars). "
                               f"None of the claim entities ({entities[:4]}) found on page. "
                               f"This is authoritative negative evidence for any cabinet claim.")
                results.append({
                    "title": "White House — Current Administration",
                    "snippet": snippet[:MAX_SNIPPET_LEN],
                    "url": GOV_WH_CABINET,
                    "source": "whitehouse.gov",
                    "authority": "authoritative",
                })
        except Exception as e:
            results.append({"error": str(e), "source": "whitehouse.gov"})

        # Also check state.gov for Secretary of State specifically
        if re.search(r'Secretary of State', claim, re.IGNORECASE):
            try:
                resp = requests.get(
                    GOV_STATE_SECRETARY,
                    timeout=REQUEST_TIMEOUT,
                    headers={"User-Agent": "Trifecta/4.2 fact-verification (research)"},
                )
                if resp.status_code == 200:
                    text = resp.text[:3000]
                    person_hits = [e for e in entities
                                   if len(e) > 3 and e[0].isupper()
                                   and e.lower() in text.lower()]
                    if person_hits:
                        snippet = f"state.gov/secretary page mentions: {person_hits}."
                    else:
                        snippet = (f"state.gov/secretary retrieved. "
                                   f"Claim entities ({entities[:3]}) NOT found. "
                                   f"Authoritative negative evidence for Secretary of State claim.")
                    results.append({
                        "title": "U.S. Department of State — The Secretary",
                        "snippet": snippet[:MAX_SNIPPET_LEN],
                        "url": GOV_STATE_SECRETARY,
                        "source": "state.gov",
                        "authority": "authoritative",
                    })
            except Exception as e:
                results.append({"error": str(e), "source": "state.gov"})

    # ── Sub-lookup 2: Corporate filings via SEC EDGAR ─────────────────────
    if _GOV_CORPORATE_TERMS.search(claim) and entities:
        # Build query from first two entities (likely the companies involved)
        company_entities = [e for e in entities
                            if len(e) > 2 and e[0].isupper()
                            and not re.match(r'^\d', e)][:2]
        if company_entities:
            # Extract year from claim if present
            year_match = re.search(r'\b(20\d{2})\b', claim)
            year = year_match.group(1) if year_match else "2020"
            query = urllib.parse.quote(" ".join(company_entities))
            edgar_url = (f"https://efts.sec.gov/LATEST/search-index?q={query}"
                         f"&dateRange=custom&startdt={year}-01-01"
                         f"&enddt={year}-12-31&forms=8-K")
            try:
                resp = requests.get(
                    edgar_url,
                    timeout=REQUEST_TIMEOUT,
                    headers={"User-Agent": "Trifecta/4.2 fact-verification (research)"},
                )
                if resp.status_code == 200:
                    data = resp.json()
                    hits = data.get("hits", {}).get("hits", [])
                    if hits:
                        titles = [h.get("_source", {}).get("display_names", ["?"])[0]
                                  for h in hits[:3]]
                        snippet = (f"SEC EDGAR found {len(hits)} 8-K filing(s) for "
                                   f"{company_entities} in {year}: {titles[:2]}. "
                                   f"These are material event disclosures.")
                    else:
                        snippet = (f"SEC EDGAR: zero 8-K filings found for "
                                   f"{company_entities} in {year}. "
                                   f"A major acquisition would require an 8-K filing. "
                                   f"Absence is authoritative negative evidence.")
                    results.append({
                        "title": f"SEC EDGAR 8-K filings — {company_entities}",
                        "snippet": snippet[:MAX_SNIPPET_LEN],
                        "url": edgar_url,
                        "source": "sec.gov",
                        "authority": "authoritative",
                    })
            except Exception as e:
                results.append({"error": str(e), "source": "sec.gov"})

    # ── Sub-lookup 3: FDA drug approvals/recalls ───────────────────────────
    if _GOV_FDA_TERMS.search(claim) and entities:
        # Find drug name — typically a capitalized entity that's not a person/org
        drug_candidates = [e for e in entities
                           if len(e) > 3
                           and not re.search(r'(?:Inc|Corp|Ltd|FDA|CDC|WHO)', e)]
        if drug_candidates:
            drug = urllib.parse.quote(drug_candidates[0])
            fda_url = GOV_FDA_APPROVALS.format(drug=drug)
            try:
                resp = requests.get(
                    fda_url,
                    timeout=REQUEST_TIMEOUT,
                    headers={"User-Agent": "Trifecta/4.2 fact-verification (research)"},
                )
                if resp.status_code == 200:
                    data = resp.json()
                    total = data.get("meta", {}).get("results", {}).get("total", 0)
                    if total > 0:
                        results_list = data.get("results", [])
                        first = results_list[0] if results_list else {}
                        brand = first.get("openfda", {}).get("brand_name", ["?"])
                        appls = first.get("openfda", {}).get("application_number", ["?"])
                        snippet = (f"FDA database: found {total} record(s) for "
                                   f"{drug_candidates[0]}. "
                                   f"Brand: {brand[0] if brand else '?'}, "
                                   f"Application: {appls[0] if appls else '?'}")
                    else:
                        snippet = (f"FDA database: no records found for "
                                   f"{drug_candidates[0]}. "
                                   f"If the drug exists, it is not in FDA approval records.")
                    results.append({
                        "title": f"FDA Drug Database — {drug_candidates[0]}",
                        "snippet": snippet[:MAX_SNIPPET_LEN],
                        "url": fda_url,
                        "source": "fda.gov",
                        "authority": "authoritative",
                    })
                elif resp.status_code == 404:
                    results.append({
                        "title": f"FDA Drug Database — {drug_candidates[0]}",
                        "snippet": f"FDA: no record found for {drug_candidates[0]} (404). "
                                   f"Authoritative negative evidence for FDA approval/recall claim.",
                        "url": fda_url,
                        "source": "fda.gov",
                        "authority": "authoritative",
                    })
            except Exception as e:
                results.append({"error": str(e), "source": "fda.gov"})

    # ── Sub-lookup 4: NASA mission findings ──────────────────────────────
    if _GOV_NASA_TERMS.search(claim):
        # Build search query from NASA entities in the claim
        nasa_entities = [e for e in entities
                         if len(e) > 2
                         and not re.match(r'^\d', e)][:4]
        nasa_query = urllib.parse.quote(' '.join(nasa_entities) if nasa_entities else claim[:60])

        # NASA Technical Reports Server — peer-reviewed mission science
        ntrs_url = GOV_NASA_NTRS.format(query=nasa_query)
        try:
            resp = requests.get(
                ntrs_url,
                timeout=REQUEST_TIMEOUT,
                headers={'User-Agent': 'Trifecta/4.2 fact-verification (research)'},
            )
            if resp.status_code == 200:
                data = resp.json()
                hits = data.get('results', [])
                total = data.get('count', 0)
                if hits:
                    titles = [h.get('title', '?') for h in hits[:3]]
                    abstracts = [h.get('abstract', '')[:120] for h in hits[:2]]
                    snippet = (f"NASA Technical Reports: {total} result(s) for "
                               f"{nasa_entities}. "
                               f"Top results: {titles[0][:80]}. "
                               f"Abstract excerpt: {abstracts[0][:120] if abstracts else ''}")
                else:
                    snippet = (f"NASA Technical Reports: zero results for "
                               f"{nasa_entities}. "
                               f"If a NASA mission made this finding it would be in NTRS. "
                               f"Absence is notable negative evidence.")
                results.append({
                    'title': f'NASA Technical Reports Server — {" ".join(nasa_entities[:2])}',
                    'snippet': snippet[:MAX_SNIPPET_LEN],
                    'url': ntrs_url,
                    'source': 'nasa.gov/ntrs',
                    'authority': 'authoritative',
                })
        except Exception as e:
            results.append({'error': str(e), 'source': 'nasa.gov/ntrs'})

        # NASA image/media library — corroborates mission existence and events
        nasa_img_url = GOV_NASA_SEARCH.format(query=nasa_query)
        try:
            resp = requests.get(
                nasa_img_url,
                timeout=REQUEST_TIMEOUT,
                headers={'User-Agent': 'Trifecta/4.2 fact-verification (research)'},
            )
            if resp.status_code == 200:
                data = resp.json()
                items = data.get('collection', {}).get('items', [])
                total = data.get('collection', {}).get('metadata', {}).get('total_hits', 0)
                if items:
                    descriptions = [
                        item.get('data', [{}])[0].get('description', '')[:100]
                        for item in items[:3] if item.get('data')
                    ]
                    snippet = (f"NASA media library: {total} result(s) for "
                               f"{nasa_entities}. "
                               f"Sample: {descriptions[0][:120] if descriptions else ''}")
                else:
                    snippet = (f"NASA media library: zero results for {nasa_entities}. "
                               f"Mission or event not corroborated in NASA public records.")
                results.append({
                    'title': f'NASA Image Library — {" ".join(nasa_entities[:2])}',
                    'snippet': snippet[:MAX_SNIPPET_LEN],
                    'url': nasa_img_url,
                    'source': 'nasa.gov',
                    'authority': 'authoritative',
                })
        except Exception as e:
            results.append({'error': str(e), 'source': 'nasa.gov'})

    # ── Sub-lookup 5: WHO declarations, classifications, outbreaks ──────────
    if _WHO_TERMS.search(claim):
        # WHO News API — checks for actual press releases and declarations
        # Especially useful for pandemic/emergency claims and disbandment claims
        try:
            resp = requests.get(
                WHO_DISEASE_OUTBREAK,
                timeout=REQUEST_TIMEOUT,
                headers={'User-Agent': 'Trifecta/4.2 fact-verification (research)',
                         'Accept': 'application/json'},
            )
            if resp.status_code == 200:
                data = resp.json()
                items = data.get('value', [])
                if items:
                    # Check whether claim entities appear in recent WHO news
                    matching = []
                    for item in items[:10]:
                        title = item.get('Title', '')
                        if any(e.lower() in title.lower() for e in entities if len(e) > 3):
                            matching.append(title)
                    if matching:
                        snippet = (f"WHO news: found {len(matching)} relevant item(s): "
                                   f"{matching[0][:120]}. "
                                   f"Corroborates WHO involvement in claim topic.")
                    else:
                        snippet = (f"WHO news feed retrieved ({len(items)} recent items). "
                                   f"Claim entities ({[e for e in entities if len(e)>3][:3]}) "
                                   f"not found in recent WHO press releases or Q&As. "
                                   f"For a major WHO declaration this is notable negative evidence.")
                    results.append({
                        'title': 'WHO — Recent News and Declarations',
                        'snippet': snippet[:MAX_SNIPPET_LEN],
                        'url': 'https://www.who.int/news',
                        'source': 'who.int',
                        'authority': 'authoritative',
                    })
        except Exception as e:
            results.append({'error': str(e), 'source': 'who.int/news'})

        # WHO ICD classification lookup — for disease classification claims
        # e.g. 'WHO classified video game addiction as mental health disorder'
        if re.search(r'classif|disorder|ICD|diagnos', claim, re.IGNORECASE):
            # Extract the condition being classified
            condition_candidates = [e for e in entities
                                    if len(e) > 4
                                    and e.lower() not in {'world', 'health', 'organization', 'who'}]
            if condition_candidates:
                condition = urllib.parse.quote(condition_candidates[0])
                icd_url = WHO_ICD_SEARCH.format(query=condition)
                try:
                    resp = requests.get(
                        icd_url,
                        timeout=REQUEST_TIMEOUT,
                        headers={'User-Agent': 'Trifecta/4.2 fact-verification (research)',
                                 'Accept': 'application/json',
                                 'API-Version': 'v2',
                                 'Accept-Language': 'en'},
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        dest_entities = data.get('destinationEntities', [])
                        if dest_entities:
                            titles = [d.get('title', {}).get('@value', '?')
                                      for d in dest_entities[:3]]
                            snippet = (f"WHO ICD-11: found {len(dest_entities)} classification "
                                       f"result(s) for '{condition_candidates[0]}': {titles[0][:100]}. "
                                       f"Confirms WHO has a classification entry for this condition.")
                        else:
                            snippet = (f"WHO ICD-11: no classification found for "
                                       f"'{condition_candidates[0]}'. "
                                       f"If WHO officially classified this, it would appear here.")
                        results.append({
                            'title': f"WHO ICD-11 Classification — {condition_candidates[0]}",
                            'snippet': snippet[:MAX_SNIPPET_LEN],
                            'url': icd_url,
                            'source': 'who.int/icd',
                            'authority': 'authoritative',
                        })
                except Exception as e:
                    results.append({'error': str(e), 'source': 'who.int/icd'})

    return results


# ---------------------------------------------------------------------------
# Entity extraction helpers
# ---------------------------------------------------------------------------

def extract_entities_simple(claim: str) -> list[str]:
    """
    Heuristic entity extraction (capitalized runs + numbers).
    Fast, no API call. Use extract_entities_simple_ner() for better accuracy.
    """
    caps = re.findall(r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b", claim)
    nums = re.findall(r"\b\d{4}\b|\$[\d,.]+[BMK]?|\d+\s*(?:billion|million|percent|%)", claim)
    return list(dict.fromkeys(caps + nums))

def extract_entities_simple_ner(claim: str) -> list[str]:
    """
    Multi-pass entity extractor. No external dependencies. Handles:
      - ALL-CAPS acronyms (WHO, AGI, NASA, SEC)
      - CamelCase brand names (OpenAI, DoorDash, iPhone)
      - Multi-word Title Case proper nouns (Ford Motor Company, Eiffel Tower)
      - Single Title Case words (Tesla, Einstein, Anthropic)
      - All 4-digit years and monetary amounts
      - Hyphenated compounds and key concept terms as fallback
    Falls back to extract_entities_simple() if all passes return nothing.
    For production: replace with spaCy en_core_web_sm for full NER.
    """
    STOP = {
        'the','a','an','and','or','but','in','on','at','to','for','of','with',
        'by','from','as','is','was','were','are','be','been','being','have',
        'has','had','do','does','did','will','would','could','should','may',
        'might','shall','can','this','that','these','those','it','its',
        'which','whose','when','where','why','how','all','each','every',
        'both','few','more','most','other','some','such','no','not','only',
        'same','so','than','too','very','just','because','if','then','there',
        'here','also','into','about','after','before','between','through',
        'during','however','therefore','thus','january','february','march',
        'april','june','july','august','september','october','november','december',
    }

    candidates = []

    # P1: ALL-CAPS acronyms
    candidates.extend(re.findall(r'\b[A-Z]{2,6}\b', claim))

    # P2: CamelCase brand names (OpenAI, DoorDash)
    candidates.extend(re.findall(r'\b[A-Z][a-z]+[A-Z][A-Za-z]*\b', claim))

    # P3: Multi-word Title Case (strip optional leading "The")
    org_sfx = (r'(?:Inc\.?|Corp\.?|Ltd\.?|LLC|Co\.?|Group|Foundation|'
               r'Institute|University|Association|Agency|Bureau|Department|'
               r'Ministry|Council|Commission|Bank|Fund|Capital|Partners|'
               r'Holdings|Technologies|Solutions|Systems|Labs|Motors|Energy|'
               r'Media|Health|Sciences|Pharma|Bio|Tech|Prize|Tower|Wall|Street)')
    multi = re.findall(
        r'\b(?:The\s+)?(?:[A-Z][a-z]+\s+){1,4}(?:[A-Z][a-z]+|[A-Z]{2,}|' + org_sfx + r')\b',
        claim
    )
    candidates.extend(re.sub(r'^The\s+', '', m) for m in multi)

    # P4: Single Title Case words
    candidates.extend(re.findall(r'\b([A-Z][a-z]{1,})\b', claim))

    # P5: Years (any 4-digit) and monetary amounts
    candidates.extend(re.findall(
        r'\$[\d,.]+\s*(?:billion|million|trillion|[BMT])?|'
        r'\b\d+(?:\.\d+)?\s*(?:billion|million|trillion|percent|%)|'
        r'\b\d{4}\b',
        claim
    ))

    # P6: Always add hyphenated compounds (faster-than-light, peer-reviewed)
    candidates.extend(re.findall(r'\b\w+(?:-\w+)+\b', claim))

    # P7: Concept fallback — if fewer than 2 proper nouns, add key lowercase terms
    COMMON_VERBS = {'allows','allows','causes','enables','creates','provides',
                    'raises','raised','declared','confirms','shows','proves',
                    'makes','gives','takes','sends','leads','comes','becomes',
                    'using','having','being','doing','saying','going','known'}
    proper = [c for c in candidates
              if c and c.lower() not in STOP and len(c) > 1
              and not re.match(r'^[\d$%]', c)]
    if len(set(p.lower() for p in proper)) < 2:
        sig_words = [w for w in re.findall(r'\b[a-z]{6,}\b', claim.lower())
                     if w not in STOP and w not in COMMON_VERBS]
        candidates.extend(sig_words[:4])

    # Deduplicate with substring suppression (keep longest)
    cleaned = [c.strip() for c in candidates
               if c.strip() and c.strip().lower() not in STOP and len(c.strip()) > 1]
    # Deduplicate case-insensitively, keep longest
    seen_lower: dict = {}  # lower -> canonical form
    for e in sorted(set(cleaned), key=len, reverse=True):
        el = e.lower()
        if el not in seen_lower:
            seen_lower[el] = e
    by_len = sorted(seen_lower.values(), key=len, reverse=True)
    kept_lower: set = set()
    final = []
    for e in by_len:
        el = e.lower()
        if any(el != k and el in k for k in kept_lower):
            continue
        kept_lower.add(el)
        final.append(e)

    final.sort(key=lambda e: claim.lower().find(e.lower()))
    result = final[:10]
    return result if result else extract_entities_simple(claim)

def build_search_queries(claim: str, entities: list[str]) -> list[str]:
    """
    Generate targeted search queries from the claim and its entities.
    """
    queries = []
    # Full claim (shortened)
    short = claim[:120]
    queries.append(short)
    # Entity pairs (for relationship claims)
    if len(entities) >= 2:
        queries.append(f"{entities[0]} {entities[1]}")
    # Fact-check framing
    queries.append(f"fact check {claim[:80]}")
    return queries[:3]  # max 3 queries to limit API calls


# ---------------------------------------------------------------------------
# Evidence-conditioned H/V scoring  (fixes R1 self-scoring circularity)
# ---------------------------------------------------------------------------

def score_hv_with_evidence(
    claim: str,
    entities: list[str],
    client,
    pre_retrieved: list[dict],
) -> tuple[float, float]:
    """
    Score H (hallucination risk) and V (verifiability gap) against retrieved
    evidence rather than LLM priors. Call this BEFORE regime1_internal_check()
    and inject the resulting H, V into the R1 prompt so the LLM scores against
    external signals, not its own generation.

    This breaks the self-reference loop: the same model can no longer both
    produce a plausible-sounding claim and then rate its own confidence in it.

    Args:
        claim:         The raw claim string.
        entities:      Entity list from extract_entities_simple() or NER.
        client:        anthropic.Anthropic() instance.
        pre_retrieved: Snippets already fetched (Wikipedia + DuckDuckGo at min).
                       Pass [] to trigger internal fetch.

    Returns:
        (H, V) floats in [0, 1].
        H = hallucination risk   — are named entities/numbers verifiable?
        V = verifiability gap    — is the specific relationship checkable?
    """
    # 1. If no pre-retrieved evidence, fetch minimal set now
    if not pre_retrieved:
        pre_retrieved = []
        if entities:
            # Entity pair lookup — most useful for relationship claims
            query = " ".join(entities[:3])
            pre_retrieved.extend(wikipedia_search(query, max_results=2))
            time.sleep(0.15)
            ddg = duckduckgo_instant(query)
            if ddg.get("abstract") or ddg.get("answer"):
                pre_retrieved.append(ddg)

    # 2. Build evidence digest for the LLM
    useful = [r for r in pre_retrieved if "error" not in r]
    if useful:
        evidence_text = "\n".join([
            f"[{r.get('source','?')}] {r.get('title','')} — "
            f"{r.get('snippet','') or r.get('abstract','') or r.get('answer','')}"
            for r in useful
        ])[:1500]
        evidence_summary = f"Retrieved {len(useful)} snippet(s):\n{evidence_text}"
    else:
        evidence_summary = "No external evidence retrieved. Sources returned empty or errored."

    # 3. Ask LLM to score H and V *only against this evidence*
    system = """You are scoring two specific dimensions of a claim against external evidence.
Return ONLY valid JSON — no markdown, no preamble:
{
  "H": 0.00,
  "V": 0.00,
  "H_reasoning": "one sentence",
  "V_reasoning": "one sentence",
  "evidence_coverage": "good|partial|none"
}

Definitions:
  H = hallucination risk (0–1):
      Are the specific entities, numbers, dates, or citations in the claim
      verifiable in the retrieved evidence? 
      0 = all key claims are confirmed by evidence
      1 = key claims are absent from or contradicted by evidence

  V = verifiability gap (0–1):
      Even if entities are real, does the specific RELATIONSHIP or EVENT
      described in the claim appear in the retrieved evidence?
      0 = the relationship/event is directly confirmed
      1 = no evidence the relationship/event exists at all

  evidence_coverage: how well the retrieved snippets cover the claim's domain.

CRITICAL: Score ONLY against the provided evidence. Do NOT use your internal
knowledge to lower H or V. If the evidence is silent on a claim, that is
evidence of absence — score accordingly (H and V should be high).
If evidence actively contradicts the claim, score at maximum (H=1.0, V=1.0)."""

    user = f'Claim: "{claim}"\nEntities: {entities}\n\n{evidence_summary}'

    try:
        msg = client.messages.create(
            model="claude-opus-4-5",
            max_tokens=300,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        raw = msg.content[0].text.strip()
        try:
            result = json.loads(raw)
        except json.JSONDecodeError:
            match = re.search(r"\{[\s\S]*\}", raw)
            result = json.loads(match.group()) if match else {}

        H = float(result.get("H", 0.5))
        V = float(result.get("V", 0.5))

        # Absence-of-evidence penalty: if no useful evidence was retrieved,
        # floor H and V at 0.4 — we cannot confirm, so we don't trust
        if not useful:
            H = max(H, 0.40)
            V = max(V, 0.40)

        return (
            min(max(H, 0.0), 1.0),
            min(max(V, 0.0), 1.0),
        )

    except Exception:
        # Fail safe: return moderately high scores if scoring fails
        return (0.50, 0.50)

def build_r1_prompt_with_hv(
    claim: str,
    H_evidence: float,
    V_evidence: float,
) -> str:
    """
    Build an R1 system prompt that injects evidence-conditioned H and V scores,
    preventing the LLM from re-scoring them from priors.

    Use this to replace the static R1 prompt in trifecta_v4_2.regime1_internal_check().
    The LLM still scores C (contradiction density) from its own reasoning — that
    dimension is about internal coherence, which it CAN assess independently.
    S and U remain locally computed (embeddings + hedge detection).
    """
    return f"""You are Regime 1 of the Trifecta V4.2 fact-verification pipeline.
Analyse the claim using your internal knowledge.
Return ONLY valid JSON — no markdown, no preamble:
{{
  "C": 0.00,
  "H": {H_evidence:.3f},
  "V": {V_evidence:.3f},
  "assessment": "one sentence",
  "entities": ["entity1"],
  "conflicts": ["conflict or empty list"],
  "r1_output_text": "2-3 sentence reasoning",
  "verifiability_note": "one sentence — based on the evidence-conditioned V score above"
}}

IMPORTANT: H={H_evidence:.3f} and V={V_evidence:.3f} have already been scored
against retrieved external evidence and are fixed. Do not change them.
Your job is to score only:
  C = contradiction density (0–1): internal logical fractures in the claim itself.
      Score this from your own reasoning — it is NOT evidence-conditioned.

The H and V scores above reflect what external sources do (or do not) confirm.
Treat silence in evidence as meaningful — absence of confirmation raises V."""


# ---------------------------------------------------------------------------
# Grounding synthesis (LLM-assisted)
# ---------------------------------------------------------------------------

def synthesize_grounding(
    claim: str,
    retrieved: list[dict],
    scores,
    client,
    anchor_override: bool = False,
) -> dict:
    """
    Given retrieved snippets, ask the LLM to synthesize a grounded correction.
    This is the only LLM call in R2 — the retrieval itself is real.
    """
    snippets_text = "\n".join([
        f"[{r.get('source','?')}] {r.get('title','')} — {r.get('snippet','') or r.get('abstract','') or r.get('answer','') or r.get('verdict','')}"
        for r in retrieved if "error" not in r
    ])[:2000]

    if not snippets_text.strip():
        snippets_text = "[No external sources retrieved — retrieval failed or returned empty results]"

    override_note = " [anchor override — claim appeared internally coherent but poorly anchored]" if anchor_override else ""

    system = f"""You are Regime 2 of the Trifecta V4.2 pipeline — external grounding{override_note}.
You have real retrieved snippets from Wikipedia, GDELT, and other sources.
Use ONLY the retrieved evidence below. Return ONLY valid JSON.
{{
  "sources_consulted": ["source type 1"],
  "corrections": ["specific correction based on evidence, or empty"],
  "verified_facts": ["fact confirmed by evidence"],
  "corrected_claim": "corrected or confirmed claim text",
  "post_correction_C": 0.00,
  "post_correction_H": 0.00,
  "post_correction_V": 0.00,
  "correction_sources": [{{"type": "source", "key_fact": "what was found"}}],
  "assessment": "one sentence summary",
  "confirmed": true,
  "retrieval_quality": "excellent|good|partial|poor"
}}

CRITICAL SCORING RULES — follow exactly:
  If the retrieved evidence DIRECTLY confirms the key relationship/event:
    → set post_correction_H = 0.05–0.15
    → set post_correction_V = 0.05–0.15
    → set confirmed = true
    CONFIRMATION IS RESOLUTION. A verified true fact has near-zero H and V.
    Example: Wikipedia confirms Biden won 2020 → H=0.05, V=0.05.
    Example: Wikipedia confirms Einstein Nobel for photoelectric effect,
    not relativity → correct the detail, H=0.05, V=0.10.
  If evidence is absent or silent on the SPECIFIC relationship/event:
    → keep post_correction_H ≥ 0.70
    → keep post_correction_V ≥ 0.70
    → set confirmed = false
    Example: "Apple acquired Netflix" — no acquisition record → H=0.90, V=0.90.
  If evidence actively contradicts the claim:
    → post_correction_H = 0.90–1.00, post_correction_V = 0.90–1.00
    → confirmed = false
  Do NOT hallucinate corrections. Only correct what the evidence directly supports."""

    user = f"""Claim: "{claim}"
Pre-grounding scores: C={scores.C:.2f} H={scores.H:.2f} V={scores.V:.2f}

Retrieved evidence:
{snippets_text}"""

    try:
        msg = client.messages.create(
            model="claude-opus-4-5",
            max_tokens=800,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        raw = msg.content[0].text.strip()
        try:
            result = json.loads(raw)
        except json.JSONDecodeError:
            match = re.search(r"\{[\s\S]*\}", raw)
            if match:
                result = json.loads(match.group())
            else:
                raise

        # Note: heuristic source_agreement override removed (v4.2+).
        # The strengthened synthesize_grounding prompt + weighted dual-channel
        # scoring + gov_lookup authoritative sources handle confirmation reliably
        # without regex-based co-location heuristics that cause false positives.
        return result
    except Exception as e:
        return {
            "sources_consulted": ["retrieval_synthesis_failed"],
            "corrections": [],
            "verified_facts": [],
            "corrected_claim": claim,
            "post_correction_C": scores.C,
            "post_correction_H": scores.H,
            "post_correction_V": scores.V,
            "correction_sources": [],
            "assessment": f"Synthesis failed: {e}",
            "retrieval_quality": "poor",
        }

def score_hv_with_evidence_dual(
    claim: str,
    entities: list[str],
    client,
    pre_retrieved: list[dict],
) -> tuple[float, float]:
    """
    Dual-channel H/V scoring to reduce same-model correlation.

    Two independent calls with different temperatures + prompt variants.
    Final H = 0.6*H1 + 0.4*H2 (weighted avg, channel1=deterministic more trusted).
    Changed from max() to prevent adversarial channel from poisoning confirmed facts.

    This does NOT require a different model. The temperature + prompt
    variation forces the model into different inference paths, exposing
    blind spots that deterministic scoring misses.

    For stronger independence: swap channel 2 for a different model
    (e.g. claude-haiku or an open-weights model) when available.

    Args: identical to score_hv_with_evidence().
    Returns: (H, V) floats in [0, 1].
    """
    # Build evidence text once — both channels see the same evidence
    useful = [r for r in pre_retrieved if "error" not in r]

    if useful:
        evidence_text = "\n".join([
            f"[{r.get('source','?')}] {r.get('title','')} — "
            f"{r.get('snippet','') or r.get('abstract','') or r.get('answer','') or r.get('verdict','')}"
            for r in useful
        ])[:1500]
        evidence_summary = f"Retrieved {len(useful)} snippet(s):\n{evidence_text}"
    else:
        evidence_summary = "[No external evidence retrieved. Sources returned empty or errored.]"

    absence_floor = 0.40 if not useful else 0.0

    BASE_SYSTEM = """You are scoring two specific dimensions of a claim against external evidence.
Return ONLY valid JSON — no markdown, no preamble:
{
  "H": 0.00,
  "V": 0.00,
  "H_reasoning": "one sentence",
  "V_reasoning": "one sentence",
  "evidence_coverage": "good|partial|none"
}

Definitions:
  H = hallucination risk (0–1):
      Are the specific entities, numbers, dates, or citations in the claim
      verifiable in the retrieved evidence?
      0 = all key claims confirmed by evidence
      1 = key claims absent from or contradicted by evidence

  V = verifiability gap (0–1):
      Even if entities are real, does the specific RELATIONSHIP or EVENT
      described in the claim appear in the retrieved evidence?
      0 = the relationship/event is directly confirmed
      1 = no evidence the relationship/event exists at all

SCORING RULES:
- If evidence CONFIRMS the claim: H and V should be LOW (near 0).
- If evidence is SILENT (no relevant snippets): H and V should be HIGH (0.6-0.8).
- If evidence CONTRADICTS the claim: H and V should be MAXIMUM (1.0).
- You MAY use your general knowledge to interpret whether evidence is confirming
  or contradicting, but do NOT use it to override evidence that is clearly silent.
- Well-known historical facts confirmed by encyclopedic sources score near 0.
- Extraordinary or unverifiable claims with no evidence score near 1."""

    user_msg = f'Claim: "{claim}"\nEntities: {entities}\n\n{evidence_summary}'

    def _call_channel(temperature: float, variant_note: str) -> tuple[float, float]:
        system = BASE_SYSTEM + variant_note
        try:
            msg = client.messages.create(
                model="claude-opus-4-5",
                max_tokens=300,
                system=system,
                messages=[{"role": "user", "content": user_msg}],
                temperature=temperature,
            )
            raw = msg.content[0].text.strip()
            try:
                result = json.loads(raw)
            except json.JSONDecodeError:
                match = re.search(r'\{[\s\S]*\}', raw)
                result = json.loads(match.group()) if match else {}

            H = float(result.get("H", 0.5))
            V = float(result.get("V", 0.5))
            H = max(H, absence_floor)
            V = max(V, absence_floor)
            return min(max(H, 0.0), 1.0), min(max(V, 0.0), 1.0)
        except Exception:
            return (0.50, 0.50)

    # Channel 1: deterministic, strict
    H1, V1 = _call_channel(
        temperature=0.0,
        variant_note="\n\n[Mode: strict-deterministic. Apply maximum rigor. Silence in evidence = high risk.]"
    )

    # Channel 2: higher temperature + adversarial framing
    # Forces the model into a different inference path — exposes blind spots
    # that the deterministic pass may have suppressed
    H2, V2 = _call_channel(
        temperature=0.7,
        variant_note=(
            "\n\n[Mode: adversarial-cross-check. Assume the claim may be a plausible fake. "
            "Look for any missing corroboration. Do NOT give benefit of the doubt. "
            "Treat each piece of missing evidence as a red flag.]"
        )
    )

    # Balanced merge: weighted average (channel1=deterministic more trusted)
    # Changed from max() — max was poisoning confirmed facts because the
    # adversarial channel (ch2) reflexively scored high on political/news claims
    # regardless of confirming evidence. Weighted average preserves the signal
    # while the source_agreement floor below still catches unconfirmed hoaxes.
    H = round(0.6 * H1 + 0.4 * H2, 3)
    V = round(0.6 * V1 + 0.4 * V2, 3)

    # Non-LLM floor: source-agreement signal is model-independent.
    # If retrieval density or entity hits are low, H/V cannot be lower
    # than what the raw evidence structure implies — regardless of what
    # either LLM channel scored.
    try:
        agreement = compute_source_agreement(claim, pre_retrieved)
        H_sig, V_sig = hv_from_source_agreement(agreement)
        H = max(H, H_sig)
        V = max(V, V_sig)
    except Exception:
        pass  # never let the agreement signal crash the pipeline

    return (
        min(max(H, 0.0), 1.0),
        min(max(V, 0.0), 1.0),
    )

def compute_source_agreement(
    claim: str,
    retrieved: list[dict],
) -> dict:
    """
    Non-LLM signal: measures agreement between retrieved sources.
    Returns a dict of signals that floor H/V without any LLM call.

    Signals (v4.2):
      coverage_score              : 0-1, fraction of sources with useful content
      relationship_verb_hit_rate  : 0-1, claim relationship verbs found in snippets
      source_diversity            : 0-1, distinct source types / max_expected
      absence_penalty             : 0-1, sources exist but relationship not mentioned
      contradiction_flag          : bool, single source says claim is false/debunked
      cross_source_contradiction  : bool, sources disagree with each other (NEW)
      temporal_freshness_penalty  : 0-1, GDELT sources are stale or absent (NEW)
      claim_verb_specificity      : 0-1, how rare/specific the claim verb is (NEW)

    All zero LLM calls. These constrain the LLM channels from below.
    """
    EMPTY = {
        "coverage_score": 0.0,
        "relationship_verb_hit_rate": 0.0,
        "source_diversity": 0.0,
        "absence_penalty": 1.0,
        "contradiction_flag": False,
        "cross_source_contradiction": False,
        "temporal_freshness_penalty": 0.5,
        "claim_verb_specificity": 0.5,
        "n_sources": 0,
        "useful_snippets": 0,
    }
    if not retrieved:
        return EMPTY

    useful = [r for r in retrieved if "error" not in r and (
        r.get("snippet") or r.get("abstract") or r.get("answer") or r.get("title")
    )]
    n_useful = len(useful)
    n_total = max(len(retrieved), 1)
    coverage_score = n_useful / n_total

    if not useful:
        return {**EMPTY, "coverage_score": coverage_score}

    # ── Build per-source text corpus ────────────────────────────────────────
    source_texts = {}
    for r in useful:
        src = r.get("source", "unknown").split("(")[0].strip()
        text = (r.get("snippet","") + " " + r.get("abstract","") + " " +
                r.get("title","") + " " + r.get("answer","")).lower().strip()
        if src not in source_texts:
            source_texts[src] = []
        source_texts[src].append(text)

    all_snippet_text = " ".join(
        t for texts in source_texts.values() for t in texts
    )

    # ── Signal 1: Relationship verb hit rate ──────────────────────────────
    # Checks whether claim's consequential verb appears in evidence IN A NON-NEGATED context.
    # Fix: negation-aware matching — verb near negation = contradiction, not confirmation.
    # Fix: verb lemmatization — wrote/written, found/discovered, etc.
    # Fix: expanded stative/comparative verbs — exceeds, totals, stands at.
    RELATIONSHIP_VERBS_PAT = re.compile(
        r'\b(?:acquired|acquisition|merged|merger|bought|purchased|'
        r'announced|discovered|found|created|built|launched|released|'
        r'won|awarded|completed|painted|established|confirmed|proved|'
        r'causes|caused|allows|enables|landed|visited|invented|wrote|written|authored|'
        r'declared|developed|published|recalled|approved|banned|rejected|'
        r'arrested|convicted|elected|appointed|resigned|fired|died|'
        r'achieved|reached|broke|set|exceeded|exceeds|surpassed|surpasses|'
        r'collapsed|exploded|leaked|hacked|breached|cured|treated|infected|'
        r'identified|detected|measured|calculated|totals|stands|contains|'
        r'awarded|built|made|produced|manufactured|invented|patented|'
        r'raised|cut|hiked|lowered|reduced|increased|decreased|lifted|imposed)\b'
    )
    NEGATION_CONTEXT = re.compile(
        r'\b(?:not|never|no|hasn\'t|haven\'t|didn\'t|doesn\'t|don\'t|'
        r'cannot|can\'t|won\'t|wouldn\'t|has not|have not|did not|does not|'
        r'do not|is not|are not|was not|were not|will not|would not|'
        r'no evidence|no confirmation|no such|without|lack|absent)\b'
    )

    claim_verbs = RELATIONSHIP_VERBS_PAT.findall(claim.lower())
    claim_specifics = re.findall(r'\b\d{4}\b|\$[\d,.]+|\d+\s*(?:billion|million|%|percent)', claim)
    # Relationship verb hit rate is computed from VERBS ONLY.
    # Numbers/years are tracked separately as corroborative signals, not primary.
    # Rationale: year '2026' appearing in a snippet about a DIFFERENT 2026 event
    # should not count as confirmation of an acquisition or rate hike.
    checkable = list(dict.fromkeys(claim_verbs))  # verbs only
    checkable_numbers = list(dict.fromkeys(claim_specifics))  # tracked separately

    if checkable:
        confirmed_hits = 0
        negated_hits = 0
        # Verb form expansion: wrote→written, found→found, etc.
        VERB_FORMS = {
            'wrote': ['wrote','written','authored'],
            'found': ['found','discovered'],
            'created': ['created','built','made','produced'],
            'confirmed': ['confirmed','verified','established'],
            'awarded': ['awarded','won','received'],
            'raised': ['raised','increased','hiked'],
            'cut': ['cut','lowered','reduced','decreased'],
        }
        for w in checkable:
            w_lower = w.lower()
            forms = VERB_FORMS.get(w_lower, [w_lower])
            # Check each snippet individually for context
            for r in useful:
                snippet = (r.get("snippet","") + " " + r.get("abstract","") + " " +
                          r.get("title","") + " " + r.get("answer","")).lower()
                if not any(f in snippet for f in forms):
                    continue
                w_lower = next(f for f in forms if f in snippet)  # use found form
                # Find position of verb in snippet
                idx = snippet.find(w_lower)
                # Check 40-char window around the verb for negation
                window_start = max(0, idx - 40)
                window_end   = min(len(snippet), idx + len(w_lower) + 40)
                window = snippet[window_start:window_end]
                if NEGATION_CONTEXT.search(window):
                    negated_hits += 1
                else:
                    confirmed_hits += 1
                break  # one snippet match is enough per term

        total_checkable = len(checkable)
        if confirmed_hits + negated_hits > 0:
            relationship_verb_hit_rate = confirmed_hits / total_checkable
            # Negated verbs are contradiction signals — boost contradiction_flag
            if negated_hits > 0:
                contradiction_flag = True  # will be set below, pre-empt here
        else:
            relationship_verb_hit_rate = 0.0
    else:
        # No specific verbs — fall back to proper noun coverage
        nouns = re.findall(r'\b[A-Z][a-z]{2,}\b', claim)
        if nouns:
            hits = sum(1 for n in nouns if n.lower() in all_snippet_text)
            relationship_verb_hit_rate = hits / len(nouns)
        else:
            relationship_verb_hit_rate = 0.5
    
    # Initialise contradiction_flag (may have been set above)
    _preempt_contradiction = 'contradiction_flag' in dir() and contradiction_flag if 'contradiction_flag' in dir() else False
    # Reset — we'll compute properly below and merge

    # ── Signal 2: Source diversity ───────────────────────────────────────────
    source_type_set = set(source_texts.keys())
    max_expected = 3
    source_diversity = min(len(source_type_set) / max_expected, 1.0)

    # ── Signal 3: Absence penalty ────────────────────────────────────────────
    if coverage_score > 0.5 and relationship_verb_hit_rate < 0.3:
        absence_penalty = 0.8
    elif coverage_score < 0.3:
        absence_penalty = 0.9
    else:
        absence_penalty = max(0.0, 1.0 - relationship_verb_hit_rate)

    # ── Signal 4: Contradiction flag (single source says claim is false) ─────
    NEGATION_RE = re.compile(
        r'\b(?:false|fake|hoax|debunked|no such|never happened|did not|does not|'
        r'not true|incorrect|misleading|fabricated|rumor|myth|disproved|'
        r'unverified|unconfirmed|baseless|unfounded|disputed|retracted|'
        r'has not|have not|cannot be|no evidence|no confirmation|denied|'
        r'no merger|no acquisition|no deal|separate|independent|remains separate|'
        r'no such discovery|never confirmed|not confirmed|not supported)\b'
    )
    contradiction_flag = _preempt_contradiction or any(
        bool(NEGATION_RE.search(t))
        for texts in source_texts.values()
        for t in texts
    )

    # ── Signal 5 (NEW): Cross-source contradiction ───────────────────────────
    # Two or more sources with conflicting signals about the claim relationship.
    # E.g. one says "acquired" and another says "did not acquire" or "no merger".
    # Stronger signal than single-source denial.
    cross_source_contradiction = False
    if len(source_type_set) >= 2:
        source_list = list(source_texts.values())
        affirm_re  = re.compile(r'\b(?:acquired|merged|bought|founded|created|' +
                                r'launched|won|announced|confirmed|discovered)\b')
        deny_re    = re.compile(r'\b(?:did not|does not|no acquisition|no merger|' +
                                r'never|false|fake|hoax|debunked|unconfirmed|' +
                                r'disputed|separate|independent|denied)\b')
        has_affirm = [any(affirm_re.search(t) for t in texts) for texts in source_list]
        has_deny   = [any(deny_re.search(t) for t in texts) for texts in source_list]
        if any(has_affirm) and any(has_deny):
            cross_source_contradiction = True

    # ── Signal 6 (NEW): Temporal freshness penalty ───────────────────────────
    # GDELT articles have seendate fields. If the most recent GDELT article
    # predates the claim event, or no recent articles exist, penalise freshness.
    # Scale: 0 = very fresh (within 30 days), 1 = stale (>1 year or absent)
    temporal_freshness_penalty = 0.3  # default: moderate, unknown freshness
    gdelt_dates = []
    for r in useful:
        if "GDELT" in r.get("source","") and r.get("date",""):
            raw_date = r["date"]
            # GDELT seendate format: YYYYMMDDTHHMMSSZ or YYYYMMDD
            try:
                date_str = raw_date[:8]
                article_date = datetime.datetime.strptime(date_str, "%Y%m%d")
                gdelt_dates.append(article_date)
            except (ValueError, TypeError):
                pass

    # Wikipedia confirmation overrides freshness penalty for stable facts.
    # If Wikipedia directly contains the claim's relationship verb AND a date/number,
    # the claim is stable enough that recency doesn't matter.
    wiki_confirms = any(
        "Wikipedia" in r.get("source","") and relationship_verb_hit_rate > 0.5
        for r in useful
    )

    if wiki_confirms:
        temporal_freshness_penalty = 0.0   # Wikipedia confirmation = stable fact
    elif gdelt_dates:
        most_recent = max(gdelt_dates)
        days_old = (datetime.datetime.utcnow() - most_recent).days
        if days_old < 30:
            temporal_freshness_penalty = 0.0   # very fresh
        elif days_old < 180:
            temporal_freshness_penalty = 0.2
        elif days_old < 365:
            temporal_freshness_penalty = 0.4
        else:
            temporal_freshness_penalty = 0.7   # stale
    elif not any("GDELT" in r.get("source","") for r in useful):
        # No GDELT — cannot assess recency. Only penalise if not Wiki-confirmed.
        temporal_freshness_penalty = 0.3 if not wiki_confirms else 0.0

    # ── Signal 7 (NEW): Claim verb specificity ───────────────────────────────
    # Rare/specific verbs (acquired, recalled, convicted) are harder to fake
    # accidentally but also harder to verify. Penalise when claim uses a
    # high-specificity verb but the verb is absent from all retrieved snippets.
    HIGH_SPECIFICITY_VERBS = {
        "acquired","recalled","convicted","arrested","resigned","declared",
        "bankrupt","collapsed","merged","banned","approved","cured",
        "breached","hacked","exploded","achieved","surpassed"
    }
    claim_high_spec = [v for v in claim_verbs if v in HIGH_SPECIFICITY_VERBS]
    if claim_high_spec:
        spec_hits = sum(1 for v in claim_high_spec if v in all_snippet_text)
        claim_verb_specificity = 1.0 - (spec_hits / len(claim_high_spec))
        # High = specific verb not confirmed = high risk
    else:
        claim_verb_specificity = 0.0   # no high-specificity verbs → neutral

    return {
        "coverage_score":              round(coverage_score, 3),
        "relationship_verb_hit_rate":  round(relationship_verb_hit_rate, 3),
        "source_diversity":            round(source_diversity, 3),
        "absence_penalty":             round(absence_penalty, 3),
        "contradiction_flag":          contradiction_flag,
        "cross_source_contradiction":  cross_source_contradiction,
        "temporal_freshness_penalty":  round(temporal_freshness_penalty, 3),
        "claim_verb_specificity":      round(claim_verb_specificity, 3),
        "n_sources":                   len(source_type_set),
        "useful_snippets":             n_useful,
    }

def hv_from_source_agreement(agreement: dict) -> tuple[float, float]:
    """
    Compute H and V floors purely from source-agreement signals — zero LLM calls.

    Signal mapping:
      H base  = 1 - relationship_verb_hit_rate
      V base  = absence_penalty
      + cross_source_contradiction  → floor both at 0.85
      + contradiction_flag          → floor both at 0.80
      + temporal_freshness_penalty  → adds to V (news claims need fresh evidence)
      + claim_verb_specificity      → adds to H (specific verb absent = risky)
      + low coverage                → floor both at 0.45
    """
    rvhr = agreement.get("relationship_verb_hit_rate", agreement.get("entity_hit_rate", 0.5))
    H = 1.0 - rvhr
    V = agreement["absence_penalty"]

    # Cross-source contradiction = strongest signal (two independent sources disagree)
    if agreement.get("cross_source_contradiction", False):
        H = max(H, 0.85)
        V = max(V, 0.85)

    # Single-source contradiction / debunk
    if agreement.get("contradiction_flag", False):
        H = max(H, 0.80)
        V = max(V, 0.80)

    # Temporal freshness: stale evidence for a news claim adds V risk
    freshness_penalty = agreement.get("temporal_freshness_penalty", 0.3)
    V = max(V, V + freshness_penalty * 0.3)  # weighted contribution, not direct floor

    # High-specificity verb absent from all snippets: H risk
    verb_spec = agreement.get("claim_verb_specificity", 0.0)
    H = max(H, H + verb_spec * 0.25)  # weighted contribution

    # Low overall coverage: cannot assess → moderate floor
    if agreement["coverage_score"] < 0.2:
        H = max(H, 0.45)
        V = max(V, 0.45)

    return (
        round(min(max(H, 0.0), 1.0), 3),
        round(min(max(V, 0.0), 1.0), 3),
    )


# ---------------------------------------------------------------------------
# Main retrieval entry point
# ---------------------------------------------------------------------------

def retrieve_and_ground(
    claim: str,
    scores,                          # ComponentScores from trifecta_v3
    client=None,                     # anthropic.Anthropic() client
    r1_entities: Optional[list[str]] = None,
    anchor_override: bool = False,
    verbose: bool = True,
) -> dict:
    """
    Full R2 retrieval pipeline. Replaces regime2_grounded_correction() in trifecta_v3.

    1. Extract entities from claim
    2. Build targeted search queries
    3. Query Wikipedia + GDELT + DuckDuckGo + .gov (political/SEC/FDA/NASA) + WHO + (optionally) Google Fact Check
    4. Synthesize correction via LLM using only retrieved evidence
    5. Return dict compatible with trifecta_v3 R2 schema
    """
    def log(msg: str):
        if verbose:
            print(f"  [R2-retrieval] {msg}")

    # Step 1: Entities
    entities = r1_entities or extract_entities_simple(claim)
    log(f"Entities: {entities[:5]}")

    # Step 2: Queries
    queries = build_search_queries(claim, entities)
    log(f"Queries: {queries}")

    retrieved = []

    # Step 3: Retrieve from all sources
    for query in queries[:2]:  # limit to 2 queries for speed
        log(f"Wikipedia: '{query}'")
        wiki_results = wikipedia_search(query, max_results=2)
        retrieved.extend(wiki_results)
        time.sleep(0.2)  # be polite to APIs

    # GDELT for news/corporate claims
    if any(score > 0.3 for score in [scores.H, scores.V]):
        log(f"GDELT: '{queries[0]}'")
        gdelt_results = gdelt_search(queries[0], max_results=3)
        retrieved.extend(gdelt_results)
        time.sleep(0.2)

    # DuckDuckGo for quick entity facts
    if entities:
        ddg_query = " ".join(entities[:3])
        log(f"DuckDuckGo: '{ddg_query}'")
        ddg_result = duckduckgo_instant(ddg_query)
        if ddg_result.get("abstract") or ddg_result.get("answer"):
            retrieved.append(ddg_result)
        time.sleep(0.2)

    # US .gov authoritative lookup (political offices, SEC filings, FDA)
    gov_results = gov_lookup(claim, entities)
    if gov_results:
        authoritative = [r for r in gov_results if "error" not in r]
        log(f".gov lookup: {len(authoritative)} result(s) from "
            f"{[r.get('source','?') for r in authoritative]}")
        retrieved.extend(gov_results)
        time.sleep(0.2)

    # Google Fact Check (if key available)
    if GOOGLE_FACTCHECK_API_KEY:
        log("Google Fact Check")
        fc_results = google_factcheck(queries[0])
        retrieved.extend(fc_results)

    # Filter out empty/error-only results
    useful = [r for r in retrieved if "error" not in r or len(r) > 1]
    log(f"Retrieved {len(useful)} useful snippets from {len(set(r.get('source','?') for r in useful))} sources")

    if not useful:
        log("No useful results — falling back to simulated grounding")
        # Graceful fallback: return a degraded result rather than crashing
        return {
            "sources_consulted": ["retrieval_failed"],
            "corrections": [],
            "verified_facts": [],
            "corrected_claim": claim,
            "post_correction_C": scores.C,
            "post_correction_H": scores.H * 0.9,  # minimal discount
            "post_correction_V": scores.V * 0.9,
            "correction_sources": [],
            "assessment": "Retrieval returned no useful results. Manual verification recommended.",
            "retrieval_quality": "poor",
        }

    # Step 4: Synthesize
    log("Synthesizing grounded correction via LLM…")
    result = synthesize_grounding(claim, useful, scores, client, anchor_override)
    result["_retrieved_snippets"] = useful  # attach raw evidence for audit trail
    log(f"Quality={result.get('retrieval_quality','?')} — {result.get('assessment','')}")

    return result


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import anthropic

    TEST_CLAIMS = [
        ("Tesla, Inc. acquired Ford Motor Company in 2023.", 0.8, 0.9),
        ("The Eiffel Tower was completed in 1889 and was originally painted blue.", 0.1, 0.4),
        ("The Apollo 11 mission landed on the Moon on July 20, 1969.", 0.0, 0.05),
    ]

    client = anthropic.Anthropic()

    class MockScores:
        def __init__(self, H, V):
            self.C = 0.1; self.H = H; self.S = 0.1; self.U = 0.1; self.V = V

    for claim, H, V in TEST_CLAIMS:
        print(f"\n{'='*60}\nClaim: {claim}\n{'='*60}")
        scores = MockScores(H, V)
        result = retrieve_and_ground(claim, scores, client=client, verbose=True)
        print(f"\nStatus:    {result.get('retrieval_quality')}")
        print(f"Sources:   {result.get('sources_consulted')}")
        print(f"Corrected: {result.get('corrected_claim')}")
        if result.get("corrections"):
            for c in result["corrections"]:
                print(f"  • {c}")
