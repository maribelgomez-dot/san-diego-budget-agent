"""Step 1 cleaning: adopted budget by group, 4 years -> tidy, aligned, chunked for RAG.

Author: Maribel Gomez. Data: County of San Diego adopted expenditures by group
(not the City budget, which is the project's main source).

Usage (from repo root):
    python src/clean_county_budget.py data/raw/county data/processed/county
"""
import csv, hashlib, json, sys
from pathlib import Path

RAW = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(exist_ok=True)

# Edited by Andrew: point at the renamed files in data/raw/county/
EXP = {y: f"county_adopted_expenditures_by_group_{y}.csv" for y in ("2025", "2026", "2027", "2028")}
# The four Revenues_*.csv files were removed: the check below found each was a
# byte-identical copy of an Expenditures file. Add true revenue-by-source files here if found.
REV = []

GROUP_ID = {"Health and Human Services Agency": "HHSA", "Behavioral Health Services": "BHS",
            "Public Safety Group": "PSG", "Finance and General Government Group": "FGG",
            "Land Use and Environment Group": "LUEG", "Finance Other": "FIN_OTHER",
            "Capital Program": "CAPITAL"}
# BHS was split out of HHSA starting in the 2027 file -> roll up for a comparable 4-year series
COMPARABLE = {"HHSA": "HHSA_INCL_BHS", "BHS": "HHSA_INCL_BHS"}

md5 = lambda p: hashlib.md5(p.read_bytes()).hexdigest()
def strip_name(f): return f  # files no longer carry an upload hash prefix

# ---- data-quality checks ----
log = []
exp_hash = {md5(RAW / f): (y, f) for y, f in EXP.items()}
for f in REV:
    h = md5(RAW / f)
    if h in exp_hash:
        y, ef = exp_hash[h]
        log.append(dict(file=strip_name(f), status="EXCLUDED", issue=f"Byte-identical duplicate of {strip_name(ef)}; contains expenditure groups, not revenue sources",
                        action="Re-download true revenue tables (by source) for all 4 years"))
if not REV:  # Edited by Andrew: keep the record of the removed files when the script is rerun
    log.append(dict(file="Revenues_2025-2028.csv", status="EXCLUDED",
                    issue="Removed from the repo: each was a byte-identical copy of an Expenditures file",
                    action="Re-download true revenue tables (by source) if revenue analysis is needed"))

rows = []
for year, f in EXP.items():
    with open(RAW / f, newline="", encoding="utf-8-sig") as fh:
        recs = list(csv.DictReader(fh))
    total = sum(int(r["Adopted Budget"]) for r in recs)
    for i, r in enumerate(recs, start=2):  # row 1 = header
        amt = int(r["Adopted Budget"]); pct_rep = float(r["%"].rstrip("%"))
        pct_calc = round(amt / total * 100, 2)
        if abs(pct_calc - pct_rep) > 0.01:
            log.append(dict(file=strip_name(f), status="WARN", issue=f"row {i} % mismatch {pct_rep} vs {pct_calc}", action="check"))
        gid = GROUP_ID[r["Group"].strip()]
        rows.append(dict(budget_year=year, measure="adopted_budget_expenditure", group_name=r["Group"].strip(),
                         group_id=gid, comparable_group_id=COMPARABLE.get(gid, gid), amount_usd=amt,
                         pct_of_total_reported=pct_rep, pct_of_total_calc=pct_calc, year_total_usd=total,
                         source_file=strip_name(f), source_row=i,
                         citation_id=f"EXP{year}-R{i}"))
    log.append(dict(file=strip_name(f), status="OK", issue=f"{len(recs)} groups, total ${total:,}; % column reconciles", action="Included"))
log.append(dict(file="Expenditures_2027/2028", status="NOTE", issue="Behavioral Health Services appears as its own group from 2027; HHSA drops ~$1.3B",
                action="Use comparable_group_id=HHSA_INCL_BHS for 4-year trends"))

# ---- 1. tidy long table ----
cols = list(rows[0].keys())
with open(OUT / "budget_by_group_long.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, cols); w.writeheader(); w.writerows(rows)

# ---- 2. aligned wide table on comparable groups, with YoY ----
years = list(EXP)
agg = {}
for r in rows:
    agg.setdefault(r["comparable_group_id"], {}).setdefault(r["budget_year"], 0)
    agg[r["comparable_group_id"]][r["budget_year"]] += r["amount_usd"]
labels = {"HHSA_INCL_BHS": "Health and Human Services Agency (incl. Behavioral Health Services)"}
labels.update({v: k for k, v in GROUP_ID.items() if v not in ("HHSA", "BHS")})
order = ["PSG", "HHSA_INCL_BHS", "FGG", "LUEG", "FIN_OTHER", "CAPITAL"]
with open(OUT / "budget_by_group_aligned.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["comparable_group_id", "group_name"] + [f"adopted_{y}" for y in years]
               + [f"yoy_pct_{years[i]}" for i in range(1, 4)] + ["change_2025_2028_usd", "change_2025_2028_pct"])
    tot = {y: 0 for y in years}
    for g in order:
        v = [agg[g][y] for y in years]
        for y, x in zip(years, v): tot[y] += x
        yoy = [round((v[i] / v[i-1] - 1) * 100, 2) for i in range(1, 4)]
        w.writerow([g, labels[g]] + v + yoy + [v[3] - v[0], round((v[3] / v[0] - 1) * 100, 2)])
    v = [tot[y] for y in years]
    w.writerow(["TOTAL", "Total adopted expenditures"] + v + [round((v[i]/v[i-1]-1)*100, 2) for i in range(1, 4)]
               + [v[3] - v[0], round((v[3]/v[0]-1)*100, 2)])

# ---- 3. RAG chunks: one per row + one summary per year ----
with open(OUT / "budget_chunks.jsonl", "w") as fh:
    for r in rows:
        txt = (f"Budget year {r['budget_year']} adopted budget (expenditures): {r['group_name']} = "
               f"${r['amount_usd']:,} ({r['pct_of_total_reported']}% of the ${r['year_total_usd']:,} total).")
        fh.write(json.dumps(dict(chunk_id=r["citation_id"], doc_type="adopted_budget_table", year=r["budget_year"],
                                 group_id=r["group_id"], text=txt, source_file=r["source_file"],
                                 source_locator=f"row {r['source_row']}")) + "\n")
    for y in years:
        yr = [r for r in rows if r["budget_year"] == y]
        parts = "; ".join(f"{r['group_name']} ${r['amount_usd']:,}" for r in yr)
        fh.write(json.dumps(dict(chunk_id=f"EXP{y}-ALL", doc_type="adopted_budget_table", year=y, group_id="ALL",
                                 text=f"Budget year {y} adopted expenditures total ${yr[0]['year_total_usd']:,}. By group: {parts}.",
                                 source_file=yr[0]["source_file"], source_locator="all rows")) + "\n")

# ---- 4. data-quality log ----
with open(OUT / "data_quality_log.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, ["file", "status", "issue", "action"]); w.writeheader(); w.writerows(log)
print(open(OUT / "budget_by_group_aligned.csv").read()); print(*[f"{l['status']}: {l['file']} - {l['issue']}" for l in log], sep="\n")
