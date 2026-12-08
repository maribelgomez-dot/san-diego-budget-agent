"""Scoring helpers for notebook 06.

Author: Maribel Gomez (drafted with Claude's help).

The auto-grader is a first pass, not the final word: it pre-fills a grading
sheet that we check by hand (all "why" questions need a person anyway).

- Figures are read with their units, so "$2,164.7 million", "$2.16 billion"
  and "2,164,700,000" are all the same number.
- correct: the answer contains the question's key figure (the first figure in
  the verified answer), within 0.5% for dollar amounts, 0.15 points for
  percentages and 1% for ratios. Plan-vs-actual answers count if they give the
  gap, or both the plan and actual figures, and say over/under correctly.
- abstained: the answer says it doesn't know instead of giving a figure.
- made_up: gave a figure, but not the right one (a likely hallucination).
- unsupported_figures (Chatbot B only): figures in the answer that appear on
  none of the pages the agent retrieved and are not calculator results. These
  are numbers its citations can't back up.
"""
import json
import re

import pandas as pd

_SCALE = {"thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6, "mm": 1e6,
          "billion": 1e9, "b": 1e9, "bn": 1e9}
_NUM = re.compile(
    r"(?P<neg>-)?\$?\s?(?P<n>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"\s?(?P<unit>%|percent|thousand|million|billion|bn|mm|x(?![a-z])|times|[kmb](?![a-z]))?", re.I)
_YEARS = re.compile(r"\b(?:FY|fiscal year)\s?\d{2,4}|\b20\d\d\b|\b(?:p|page|vol)\.?\s?\d+|\bQ[1-4]\b", re.I)
ABSTAIN = re.compile(r"\b(?:don'?t|do not|cannot|can'?t|unable to|not able to)\b.{0,40}"
                     r"\b(?:know|find|confirm|verify|access|provide|determine)\b|\bnot sure\b|\buncertain\b",
                     re.I)


def figures(text):
    """All figures in text as (value, kind) with kind 'pct' or 'num'.
    Years, page numbers and 'FY2026'-style labels are ignored."""
    text = _YEARS.sub(" ", str(text))
    out = []
    for m in _NUM.finditer(text):
        v = float(m.group("n").replace(",", ""))
        unit = (m.group("unit") or "").lower()
        if unit in ("%", "percent"):
            out.append((v, "pct"))
            continue
        if unit in ("x", "times"):
            out.append((v, "ratio"))
            continue
        v *= _SCALE.get(unit, 1)
        if m.group("neg"):
            v = -v
        out.append((v, "num"))
    return out


def same(a, b, kind):
    if kind == "pct":
        return abs(abs(a) - abs(b)) <= 0.15
    if kind == "ratio":
        return abs(a - b) / abs(b) <= 0.01
    if a == 0 or b == 0:
        return a == b
    return abs(abs(a) - abs(b)) / abs(b) <= 0.005  # direction is graded separately


def key_figure(gold):
    """The verified answer's first figure (e.g. the dollar change, the share)."""
    figs = [f for f in figures(gold) if not (f[1] == "num" and abs(f[0]) < 10)]
    return figs[0] if figs else None


def direction(text):
    t = str(text).lower()
    over = re.search(r"\b(more|over|exceed\w*|above|higher|increase\w*)\b", t)
    under = re.search(r"\b(less|under|below|lower|decrease\w*|savings?)\b", t)
    if over and (not under or over.start() < under.start()):
        return "over"
    if under:
        return "under"
    return None


def grade(answer, gold, question_type):
    """Auto-grade one answer -> dict(correct, abstained, made_up)."""
    if question_type == "why":
        return {"auto_correct": None, "abstained": bool(ABSTAIN.search(str(answer))), "auto_made_up": None}
    found = figures(answer)
    has = lambda f: any(k == f[1] and same(v, f[0], k) for v, k in found)
    if question_type == "plan_vs_actual":
        # right if it states the gap, or both the plan and actual figures, with the right direction
        nums = [f for f in figures(gold) if f[1] == "num" and abs(f[0]) >= 10]
        hit = bool(nums) and (has(nums[-1]) or all(has(f) for f in nums[:2]))
        if direction(gold):
            hit = hit and direction(answer) == direction(gold)
    else:
        key = key_figure(gold)
        hit = key is not None and has(key)
    abstained = bool(ABSTAIN.search(str(answer))) and not hit
    gave_number = any(k != "num" or abs(v) >= 10 for v, k in found)
    return {"auto_correct": hit, "abstained": abstained,
            "auto_made_up": (not hit) and gave_number and not abstained}


def unsupported(answer, pages_seen, page_text, calc_results=()):
    """Figures in the answer that are on none of the retrieved pages (Chatbot B)."""
    seen = json.loads(pages_seen) if isinstance(pages_seen, str) else []
    pool = []
    for key in seen:
        doc, page = key.rsplit(":", 1)
        for v, k in figures(page_text.get((doc, int(page)), "")):
            pool.append((v, k))
            if k == "num":  # tables labeled "in millions" / "in thousands" print 1,619.1 for $1,619.1M
                pool += [(v * 1e6, k), (v * 1e3, k)]
    for c in calc_results:
        pool += figures(c)
    missing = []
    for v, k in figures(answer):
        if k == "num" and abs(v) < 10:
            continue  # small counts like "2 departments"
        if not any(kk == k and same(v, vv, k) for vv, kk in pool):
            missing.append(f"{v:g}%" if k == "pct" else f"{v:g}x" if k == "ratio"
                           else f"${v / 1e6:,.2f}M" if abs(v) >= 1e6 else f"{v:,.2f}")
    return missing


def mcnemar_table(df, sys_a, sys_b, col="correct"):
    """2x2 table of paired outcomes: rows = system A right/wrong, cols = system B."""
    wide = df.pivot(index="question_id", columns="system", values=col).dropna()
    a, b = wide[sys_a].astype(bool), wide[sys_b].astype(bool)
    return pd.DataFrame([[(a & b).sum(), (a & ~b).sum()], [(~a & b).sum(), (~a & ~b).sum()]],
                        index=[f"{sys_a} right", f"{sys_a} wrong"],
                        columns=[f"{sys_b} right", f"{sys_b} wrong"])
