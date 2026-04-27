"""
Build the dataset used in the project.

This script queries Crossref for papers published in the selected philosophy journals,
extracts metadata and references, filters the results, and saves the final tables as
`papers.csv` and `refs.csv`.
"""

import os, re, time, json, unicodedata, string, logging
from pathlib import Path
import pandas as pd
import requests
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from .config import DATA_DIR, CROSSREF_MAILTO, YEAR_FROM, YEAR_TO, REF_MIN

MAILTO = CROSSREF_MAILTO
DATA_DIR.mkdir(parents=True, exist_ok=True)


#This dictionary contains all the journals considered with the associated ISSN. Many of them have 2 ISSNs, one for printed version and one for electronic version.
ISSN_MAP = {

    # Generalist Journals

    "Noûs": ["0029-4624", "1468-0068"],
    "Mind": ["0026-4423", "1460-2113"],
    "The Philosophical Review": ["0031-8108", "1558-1470"],
    "Philosophy and Phenomenological Research": ["0031-8205", "1933-1592"],
    "Philosophical Perspectives": ["1520-8583", "1758-2245"],
    "Philosophers' Imprint": ["1533-628X"],
    "The Philosophical Quarterly": ["0031-8094", "1467-9213"],
    "Philosophical Studies": ["0031-8116", "1573-0883"],
    "Philosophical Topics": ["0276-2080", "2154-154X"],
    "The Journal of Philosophy": ["0022-362X", "1939-8549"],
    "Synthese": ["0039-7857", "1573-0964"],
    "Pacific Philosophical Quarterly": ["0279-0750", "1468-0114"],
    "Ergo": ["2330-4014"],
    "Erkenntnis": ["0165-0106", "1572-8420"],
    "Canadian Journal of Philosophy": ["0045-5091", "1911-0820"],
    "Analysis": ["0003-2638", "1467-8284"],
    "American Philosophical Quarterly": ["0003-0481", "2152-1123"],
    "Journal of the American Philosophical Association": ["2053-4477", "2053-4485"],
    "Thought: A Journal of Philosophy": ["2161-2234"],
    "Ratio": ["0034-0006", "1467-9329"],
    "Proceedings of the Aristotelian Society": ["0066-7374", "1467-9264"],
    "The Monist": ["0026-9662", "2153-3601"],
    "Philosophical Issues": ["1533-6077", "1758-2237"],
    "Philosophy Compass": ["1747-9991"],
    "European Journal of Philosophy": ["0966-8373", "1468-0378"],
    "Analytic Philosophy": ["2153-9596", "2153-960X"],
    "Topoi": ["0167-7411", "1572-8749"],
    "Acta Analytica": ["0353-5150", "1874-6349"],
    "Disputatio: International Journal of Philosophy": ["0873-626X", "2182-2875"],
    "European Journal of Analytic Philosophy": ["1845-8475", "1849-0514"],

    # Epistemology
    "Episteme": ["1742-3600", "1750-0117"],
    "Epistemology & Philosophy of Science": ["1811-833X", "2311-7133"],

    # Logic
    "Journal of Philosophical Logic": ["0022-3611", "1573-0433"],
    "Linguistics and Philosophy": ["0165-0157", "1573-0549"],
    "Journal of Mathematical Logic": ["0219-0613", "1793-6691"],
    "The Review of Symbolic Logic": ["1755-0203", "1755-0211"],
    "Journal of Symbolic Logic": ["0022-4812", "1943-5886"],

    # Philosophy of Science
    "European Journal for Philosophy of Science": ["1879-4912", "1879-4920"],
    "Biology & Philosophy": ["0169-3867", "1572-8404"],
    "Philosophy of Science": ["0031-8248", "1539-767X"],

    # Philosophy of Mind and Language
    "Mind & Language": ["0268-1064", "1468-0017"],
    "Review of Philosophy and Psychology": ["1878-5158", "1878-5166"],
    "Phenomenology and the Cognitive Sciences": ["1568-7759", "1572-8676"],

    # Aesthetics
    "The British Journal of Aesthetics": ["0007-0904", "1468-2842"],
    "The Journal of Aesthetics and Art Criticism": ["0021-8529", "1540-6245"],

    # Moral and Political Philosophy
    "Philosophy & Public Affairs": ["0048-3915", "1088-4963"],
    "Economics & Philosophy": ["0266-2671", "1474-0028"],
    "Politics, Philosophy & Economics": ["1470-594X", "1741-3060"],

    # Continental Philosophy

    "Continental Philosophy Review": ["1387-2842", "1573-0611"],
    "Epoché: A Journal for the History of Philosophy": ["1085-1968", "2153-8603"],
    "Kantian Review": ["1369-4154", "2044-2394"],
    "Philosophy Today": ["0031-8256", "2329-8596"],


}


# HTTP session for getting papers from crossref.

retry = Retry(total=8, connect=8, read=8, backoff_factor=0.5,
              status_forcelist=[429,500,502,503,504],
              respect_retry_after_header=True)
adapter = HTTPAdapter(max_retries=retry, pool_connections=64, pool_maxsize=64, pool_block=True)
session = requests.Session()
session.mount("https://", adapter)
session.mount("http://", adapter)
session.headers.update({"User-Agent": f"phil-maps-colab/1.0 (mailto:{MAILTO})", "Accept": "application/json"})
logging.getLogger("urllib3.connectionpool").setLevel(logging.ERROR)


TAG_RE = re.compile(r"<[^>]+>")


# I used this cell to check the proportion of papers with abstract among the total number of papers abailable for each journal. Journals with zero papers with abstract were removed from ISSN_MAP.

"""def cr_count_issn(issn, has_abstract=True, y0=YEAR_FROM, y1=YEAR_TO):
    flt = f"issn:{issn},type:journal-article,from-pub-date:{y0}-01-01,until-pub-date:{y1}-12-31"
    if has_abstract:
        flt += ",has-abstract:true"
    params = {"filter": flt, "rows": 0}
    if MAILTO: params["mailto"] = MAILTO
    r = session.get("https://api.crossref.org/works", params=params, timeout=60)
    r.raise_for_status()
    return r.json()["message"].get("total-results", 0)

rows = []
for j, issns in ISSN_MAP.items():
    tot_all = 0
    tot_abs = 0
    per_issn = []
    for s in issns:
        try:
            c_all = cr_count_issn(s, has_abstract=False)
            time.sleep(0.05)
            c_abs = cr_count_issn(s, has_abstract=True)
        except Exception as e:
            c_all, c_abs = None, None
        tot_all += (c_all or 0)
        tot_abs += (c_abs or 0)
        per_issn.append({"issn": s, "count_all": c_all, "count_with_abstract": c_abs})
    rows.append({
        "journal": j,
        "count_with_abstract": tot_abs,
        "count_all": tot_all,
        "by_issn": per_issn
    })

diag = pd.DataFrame(rows).sort_values(["count_with_abstract","count_all"])
print(" 2015–2025 (journal-article): with-abstract vs total")
display(diag[["journal","count_with_abstract","count_all"]])
diag"""


MAX_WORKERS  = 8         # number of jobs in parallel

from tqdm.auto import tqdm

"""FETCH_ISSN_YEAR.
Query to crossref with some filters. It filters by year, ISSN, and keep only papers with abstract.
 With "select", it asks only for some data of the papers(DOI, title, references...)"""


def fetch_issn_year(issn, year, rows_page=1000, tiny_delay=0.03):
    params = {
        "filter": f"issn:{issn},type:journal-article,has-abstract:true,from-pub-date:{year}-01-01,until-pub-date:{year}-12-31",
        "select": "DOI,title,container-title,issued,abstract,reference",
        "rows": rows_page,
        "cursor": "*"
    }
    if MAILTO: params["mailto"] = MAILTO
    out=[]
    while True:
        r = session.get("https://api.crossref.org/works", params=params, timeout=60)
        if r.status_code in (429,500,502,503,504) and "Retry-After" in r.headers:
            time.sleep(int(r.headers["Retry-After"])); continue
        r.raise_for_status()
        msg = r.json().get("message", {})
        items = msg.get("items", [])
        if not items: break
        out.extend(items)
        nxt = msg.get("next-cursor")
        if not nxt: break
        params["cursor"] = nxt
        time.sleep(tiny_delay)
    return out



"""FETCH_JOURNAL_BY_ISSN.
Given a journal, it creates the grid of jobs for it. One job is determined by a pair (ISSN, year). Therefore, for each journal there are (n of INNS) x (n of years) jobs.
 The jobs are executed in parallel (max workers = 8).
It calls fetch_issn_year for each job and gives the raw results: paper + doi + abstract + references...
Dedup (deduplicate)---> some data are duplicates, as normally for each journal there are 2 ISSNs. We eliminate the duplicates."""

def fetch_journal_by_issn(journal, issns, year_from=YEAR_FROM, year_to=YEAR_TO,
                          max_workers=MAX_WORKERS):
    years = list(range(year_from, year_to+1))
    jobs = [(s,y) for s in issns for y in years]
    print(f"▶ {journal}: {len(issns)} ISSN, {len(years)} years → {len(jobs)} jobs", flush=True)

    results=[]
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(fetch_issn_year, s, y) for (s,y) in jobs]
        pbar = tqdm(total=len(jobs), desc=f"Downloading {journal}", unit="yr", leave=True)
        for fut in as_completed(futs):
            try:
                results.extend(fut.result())
            except Exception as e:
                print(f"[WARN] {journal} job failed: {e}", flush=True)
            pbar.update(1)
        pbar.close()

    # dedup
    seen=set(); dedup=[]
    for it in results:
        doi = (it.get("DOI") or "").lower()
        if doi and doi not in seen:
            seen.add(doi); dedup.append(it)
    print(f"✓ {journal}: {len(dedup)} record (dedup) ", flush=True)
    return dedup



#this function cleans abstracts and removes those that are too short. This serves to have better data for the semantic embedding.
def clean_abstract(a):
    if not a: return None
    txt = TAG_RE.sub(" ", a)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt if len(txt) > 40 else None


#NORMALIZE_CROSSREF_ITEM
#It normalizes the raw results obtained with fetch_journal_by_issn.

def normalize_crossref_item(it):
    doi = (it.get("DOI") or "").lower()
    if not doi: return None
    # title
    t = it.get("title"); title = t[0] if isinstance(t,list) and t else (t if isinstance(t,str) else "")
    # abstract
    abs_txt = clean_abstract(it.get("abstract"))
    # year
    issued = it.get("issued",{})
    year=None
    parts = issued.get("date-parts") or issued.get("date_parts")
    if parts and isinstance(parts,list) and parts[0]:
        year = parts[0][0]
    # journal
    ct = it.get("container-title")
    journal = ct[0] if isinstance(ct,list) and ct else (ct if isinstance(ct,str) else "")
    # references
    ref_dois=[]
    for ref in (it.get("reference") or []):
        rd = (ref.get("DOI") or "").lower()
        if rd: ref_dois.append(rd)
    return {
        "id": f"doi:{doi}",
        "doi": doi,
        "title": title or "",
        "abstract": abs_txt,
        "year": int(year) if year else None,
        "journal": journal or "",
        "ref_dois": list(set(ref_dois))
    }

def main():
    # Download and normalize. A DataFrame is created ("papers"). The first three rows of the DataFrame are displayed.
    raw=[]
    for j, issns in ISSN_MAP.items():
        raw += fetch_journal_by_issn(j, issns, YEAR_FROM, YEAR_TO, MAX_WORKERS)

    rows, seen = [], set()
    for it in raw:
        r = normalize_crossref_item(it)
        if not r or not r["abstract"]:
            continue
        if r["doi"] in seen:
            continue
        seen.add(r["doi"]); rows.append(r)

    papers = pd.DataFrame(rows).drop_duplicates("doi")

    # this is just to be sure that there are no problems in the column: "ref_dois".
    if "ref_dois" not in papers.columns:
        papers["ref_dois"] = [[] for _ in range(len(papers))]
    else:
        papers["ref_dois"] = papers["ref_dois"].apply(lambda x: x if isinstance(x, list) else [])

    papers["n_refs_crossref"] = papers["ref_dois"].apply(len)

    print("\n Number of papers with abstract:", papers.shape)

    papers.head(3)

    #Only the papers with a number of references >= 10 are kept.
    papers = papers[papers["n_refs_crossref"] >= REF_MIN].reset_index(drop=True)
    print(f"Number of papers with >= {REF_MIN} references:", papers.shape)

    # edges (source_doi -> target_doi) for bibliographic coupling
    edges = (papers[["doi","ref_dois"]]
             .explode("ref_dois")
             .dropna()
             .rename(columns={"doi":"source_doi", "ref_dois":"target_doi"}))

    # savings
    papers[["doi","title","abstract","year","journal"]].to_csv(DATA_DIR / "papers.csv", index=False)
    edges.to_csv(DATA_DIR / "refs.csv", index=False)

    print("Files saved:")
    print(f"- {DATA_DIR / 'papers.csv'}")
    print(f"- {DATA_DIR / 'refs.csv'}")

    print(papers.shape, edges.shape)


if __name__ == "__main__":
    main()

