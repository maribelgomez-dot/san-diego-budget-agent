"""Readable table text for Chatbot C (fix 1).

Author: Andrew Massa (drafted with Claude's help).

pymupdf's default text extraction reads a table one cell per line, so a row like
"Library  17,217,848  74,219,815  23.2% ..." comes out as separate lines with
stray "$" signs, and the model can't tell which number sits in which column
(this caused the Q10 and Q36 misses). Here we rebuild each table row from the
words' positions: words whose vertical centers line up are one row, read left
to right.

That rebuild would merge side-by-side text (sidebars, two-column pages) into
nonsense, so it is used only on table pages: pages where numbers make up a
large share of the words. Other pages keep the original text.
"""
import re

import pandas as pd
import pymupdf

NUMBER = re.compile(r"^\(?\$?-?[\d,]+(\.\d+)?%?\)?$")  # 1,234  $5  (61,666)  23.2%
TABLE_PAGE_MIN_NUMBERS = 0.15  # share of words that are numbers; narrative pages are ~0.05-0.10
ROW_TOLERANCE = 2.5  # points: words whose centers are this close vertically share a row


def number_share(text):
    words = text.split()
    return sum(bool(NUMBER.match(w)) for w in words) / max(len(words), 1)


def _upright_words(page):
    """Word boxes as the page is displayed. Landscape tables are stored as
    portrait pages turned 90 degrees, so their words' raw coordinates run
    sideways; the page's rotation matrix turns them back."""
    words = page.get_text("words")
    if not page.rotation:
        return words
    m = page.rotation_matrix
    out = []
    for w in words:
        r = pymupdf.Rect(w[:4]) * m
        out.append((r.x0, r.y0, r.x1, r.y1, *w[4:]))
    return out


def _sideways_text(page):
    """True if most lines still run vertically after rotation (we can't
    rebuild rows for those, so the original text is kept)."""
    m = page.rotation_matrix
    upright = sideways = 0
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            dx, dy = pymupdf.Point(line["dir"]) * m - pymupdf.Point(0, 0) * m
            if abs(dx) >= abs(dy):
                upright += 1
            else:
                sideways += 1
    return sideways > upright


def table_rows(page):
    """The page's text with one table row per line, words in left-to-right order."""
    words = sorted(_upright_words(page), key=lambda w: ((w[1] + w[3]) / 2, w[0]))
    rows, row, row_y = [], [], None
    for w in words:
        y = (w[1] + w[3]) / 2
        if row and abs(y - row_y) > ROW_TOLERANCE:
            rows.append(row)
            row = []
        row.append(w)
        row_y = sum((x[1] + x[3]) / 2 for x in row) / len(row)  # running row center
    if row:
        rows.append(row)
    return "\n".join(" ".join(x[4] for x in sorted(r, key=lambda x: x[0])) for r in rows)


def rebuild_pages(pages, documents, root):
    """Copy of the pages table with table pages re-extracted as rows.

    pages: budget_pages.parquet (one row per PDF page); documents: documents.csv.
    Adds a `table_page` column so we can report how many pages changed."""
    out = pages.copy()
    out["table_page"] = False
    paths = documents.set_index("doc_id")["local_path"]
    for doc_id, grp in out.groupby("doc_id"):
        with pymupdf.open(root / paths[doc_id]) as pdf:
            for i, old_text in zip(grp.index, grp["text"]):
                page = pdf[int(out.at[i, "page"]) - 1]
                if number_share(old_text) >= TABLE_PAGE_MIN_NUMBERS and not _sideways_text(page):
                    out.at[i, "text"] = table_rows(page)
                    out.at[i, "table_page"] = True
    out["n_chars"] = out["text"].str.len()
    return out
