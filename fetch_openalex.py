import requests, pandas as pd, time, json

CONTACT_EMAIL = "youremail@email.com"

# Target universities 
INSTITUTIONS_ROR = {
    "National University of Singapore (NUS)": "01tgyzw49",
    "Nanyang Technological University (NTU)": "02e7b5302",
    "Massachusetts Institute of Technology (MIT)": "021nxhr62",

    
}

BASE_INST = "https://api.openalex.org/institutions"
BASE_AUTHORS = "https://api.openalex.org/authors"

# Requests session with polite headers
S = requests.Session()
S.headers.update({
    "User-Agent": f"StudentProfMatcher/0.1 (mailto:{CONTACT_EMAIL})"
})
COMMON_PARAMS = {"mailto": CONTACT_EMAIL}

def _get(url, params, timeout=60):
    """GET with helpful error printing."""
    r = S.get(url, params=params, timeout=timeout)
    try:
        r.raise_for_status()
    except requests.HTTPError as e:
        print("\n[HTTP ERROR]", e)
        print("URL:", r.url)
        print("Body (first 500 chars):", r.text[:500], "\n")
        raise
    return r

def get_openalex_inst_id(inst_name: str, ror_slug: str | None) -> str | None:
    """
    Resolve OpenAlex institution.id given ROR slug or name.
    Tries:
      1) filter=ror:https://ror.org/<slug>
      2) filter=ror:<slug>
      3) search=<inst_name>
    """
    if ror_slug:
        # 1) full ROR URL
        params = {"filter": f"ror:https://ror.org/{ror_slug}", "per_page": 1, **COMMON_PARAMS}
        r = _get(BASE_INST, params)
        res = r.json().get("results", [])
        if res:
            return res[0]["id"]

        # 2) bare slug
        params = {"filter": f"ror:{ror_slug}", "per_page": 1, **COMMON_PARAMS}
        r = _get(BASE_INST, params)
        res = r.json().get("results", [])
        if res:
            return res[0]["id"]

    # 3) name search fallback
    params = {"search": inst_name, "per_page": 1, **COMMON_PARAMS}
    r = _get(BASE_INST, params)
    res = r.json().get("results", [])
    if res:
        return res[0]["id"]
    return None

def fetch_authors_for_inst(openalex_inst_id: str, ror_slug: str | None,
                           per_page=200, max_pages=8, works_min=0):
    """
    Fetch authors tied to an institution using supported filters.
    """
    def pull(filter_field: str, value: str):
        authors, cursor, pages = [], "*", 0
        while cursor and pages < max_pages:
            params = {
                "filter": f"{filter_field}:{value},works_count:>{works_min}",
                "per_page": per_page,
                "cursor": cursor,
                **COMMON_PARAMS
            }
            r = _get(BASE_AUTHORS, params)
            data = r.json()
            authors.extend(data.get("results", []))
            cursor = data.get("meta", {}).get("next_cursor")
            pages += 1
            time.sleep(0.1)
        return authors

    # Try valid fields in order
    authors = pull("last_known_institutions.id", openalex_inst_id)
    if authors: return authors
    if ror_slug:
        authors = pull("last_known_institutions.ror", f"https://ror.org/{ror_slug}")
        if authors: return authors
    authors = pull("affiliations.institution.id", openalex_inst_id)
    if authors: return authors
    if ror_slug:
        authors = pull("affiliations.institution.ror", f"https://ror.org/{ror_slug}")
        if authors: return authors
    return []

def extract_topics_or_concepts(author: dict):
    """Return list of (name, score) from 'topics' (preferred) or 'x_concepts' (fallback)."""
    topics = author.get("topics") or []
    if topics:
        return [(t.get("display_name") or t.get("id","").split("/")[-1],
                 float(t.get("score") or 0.0)) for t in topics]
    xcs = author.get("x_concepts") or []
    return [(c.get("display_name") or c.get("id","").split("/")[-1],
             float(c.get("score") or 0.0)) for c in xcs]

def _parse_years(years):
    """Normalize OpenAlex 'years' which can be dict or list. Returns (start, end)."""
    start = end = None
    if isinstance(years, dict):
        start = years.get("start")
        end = years.get("end")
    elif isinstance(years, list):
        ints = [y for y in years if isinstance(y, int)]
        if ints:
            start, end = min(ints), max(ints)
        else:
            starts = [y.get("start") for y in years if isinstance(y, dict) and y.get("start") is not None]
            ends = [y.get("end") for y in years if isinstance(y, dict) and y.get("end") is not None]
            if starts: start = min(starts)
            if ends: end = max(ends)
    return start, end

def main():
    rows = []
    for inst_name, ror in INSTITUTIONS_ROR.items():
        inst_id = get_openalex_inst_id(inst_name, ror)
        if not inst_id:
            print(f"[WARN] Could not resolve OpenAlex ID for {inst_name} — skipping.")
            continue

        print(f"[INFO] {inst_name} → {inst_id}")
        authors = fetch_authors_for_inst(inst_id, ror, per_page=200, max_pages=8, works_min=0)
        if not authors:
            print(f"[WARN] No authors returned for {inst_name}.")
            continue

        for a in authors:
            name = a.get("display_name", "")

            # derive institution display
            insts = a.get("last_known_institutions") or []
            if not insts and a.get("last_known_institution"):
                insts = [a["last_known_institution"]]
            inst_display = insts[0]["display_name"] if insts else inst_name

            # research keywords
            areas = extract_topics_or_concepts(a)
            top = [n for n, _ in sorted(areas, key=lambda x: x[1], reverse=True)[:12]]

            # more features
            ids = a.get("ids") or {}
            summary = a.get("summary_stats") or {}
            counts_by_year = a.get("counts_by_year") or []
            affiliations = a.get("affiliations") or []
            aff_slim = []
            for aff in affiliations:
                inst = aff.get("institution") or {}
                start_year, end_year = _parse_years(aff.get("years"))
                aff_slim.append({
                    "institution_display_name": inst.get("display_name"),
                    "institution_id": inst.get("id"),
                    "institution_ror": inst.get("ror"),
                    "start_year": start_year,
                    "end_year": end_year,
                    "role": aff.get("role")
                })

            rows.append({
                "name": name,
                "display_name_alternatives": json.dumps(a.get("display_name_alternatives", []), ensure_ascii=False),


                "institution": inst_display,
                "institution_type": insts[0].get("type") if insts else None,
                "institution_country_code": insts[0].get("country_code") if insts else None,

                "research_keywords": "; ".join(top),
                "topics_json": json.dumps(a.get("topics") or [], ensure_ascii=False),
                "x_concepts_json": json.dumps(a.get("x_concepts") or [], ensure_ascii=False),

                "works_count": a.get("works_count"),
                "cited_by_count": a.get("cited_by_count"),
                "h_index": summary.get("h_index"),
                "i10_index": summary.get("i10_index"),
                "2yr_mean_citedness": summary.get("2yr_mean_citedness"),

                "counts_by_year_json": json.dumps(counts_by_year, ensure_ascii=False),
                "affiliations_json": json.dumps(aff_slim, ensure_ascii=False),
                "last_known_institutions_json": json.dumps(insts, ensure_ascii=False),

            })

    df = pd.DataFrame(rows).drop_duplicates(subset=["name","institution"])
    df.to_csv("profs.csv", index=False)
    print(f"Saved {len(df)} rows to profs.csv")
    if len(df) == 0:
        print("[HINT] Add more schools or increase max_pages.")

if __name__ == "__main__":
    main()
