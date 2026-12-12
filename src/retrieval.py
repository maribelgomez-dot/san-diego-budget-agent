"""Hybrid search over City budget pages (Chatbot B's retrieval step).

Author: Andrew Massa (drafted with Claude's help).

Each PDF page is one searchable unit, so every result carries its own citation.
A question is scored two ways and the two rankings are combined:

1. BM25 keyword match: finds pages that share the question's exact words
   ("Police", "FTE"). BM25 is TF-IDF with two fixes: repeated words count less
   each time, and long pages don't win just for being long.
2. Embedding similarity: a small neural model (bge-small-en-v1.5) turns text
   into vectors so pages that *mean* the same thing match even with different
   words ("deficit" vs. "shortfall").

The rankings are merged with reciprocal rank fusion (RRF): each page scores
1/(60 + rank) in each list, summed. Two rules then shape the final list:
- Fiscal-year filter: if the question names fiscal years, only documents from
  those years up to two years later are searched (later budget books report
  earlier years' actual spending).
- Section cap: at most `per_section` pages from the same section (a page's
  first line, e.g. "Police"), so results cover more than one department.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # required by bge models
WORDS_PER_PASSAGE = 150  # the embedding model reads ~512 tokens, so long pages are split
PAGES_PER_QUESTION = 8  # pages given to Chatbot B per question (common RAG range: 5-10)


def load_pages(processed=PROCESSED, version=""):
    """Page text with document title and fiscal year; near-empty pages dropped.

    version="" is the original text (Chatbot B); version="_v2" has table pages
    re-extracted as rows (Chatbot C, see src/page_text.py). Edited by Andrew."""
    pages = pd.read_parquet(processed / f"budget_pages{version}.parquet")
    docs = pd.read_csv(processed / "documents.csv")[["doc_id", "title"]]
    pages = pages.merge(docs, on="doc_id", how="left")
    pages = pages[~pages["low_text"]].reset_index(drop=True)
    pages["section"] = pages["text"].str.split("\n").str[0].str.strip()
    return pages


def citation(row):
    """E.g. 'Fiscal Year 2027 Adopted Budget, Vol. 2, p. 447 (PDF p. 651)'.
    Budget books restart page numbers in each volume, so the volume is part of
    the printed page reference; the PDF page alone is always unambiguous."""
    if pd.notna(row["printed_page"]):
        vol = f"Vol. {row['volume']}, " if pd.notna(row.get("volume")) else ""
        return f"{row['title']}, {vol}p. {row['printed_page']} (PDF p. {row['page']})"
    return f"{row['title']}, PDF p. {row['page']}"


FISCAL_YEAR = re.compile(r"\b(?:FY|fiscal year) ?(?:20)?(\d\d)\b", flags=re.I)


def question_years(question):
    """Fiscal years named in a question: 'FY2026', 'FY 2026', 'FY26' or
    'fiscal year 2026' -> 2026. Bare years ('in 2026') are ignored: they may be
    calendar years."""
    return [2000 + int(y) for y in FISCAL_YEAR.findall(question)]


def split_passages(pages):
    """Split each page into ~150-word passages; later passages repeat the page's
    opening words so they keep the section and document context."""
    passages, page_index = [], []
    for i, text in enumerate(pages["title"] + "\n" + pages["text"]):
        words = text.split()
        head = " ".join(words[:12])
        for start in range(0, max(len(words), 1), WORDS_PER_PASSAGE):
            body = " ".join(words[start:start + WORDS_PER_PASSAGE])
            passages.append(body if start == 0 else f"{head} {body}")
            page_index.append(i)
    return passages, np.array(page_index)


def embed_passages(pages, model):
    """Embed every passage (about 3 minutes on a laptop CPU for ~17,000 passages)."""
    passages, page_index = split_passages(pages)
    vectors = model.encode(passages, batch_size=64, normalize_embeddings=True,
                           show_progress_bar=True)
    return vectors.astype(np.float16), page_index


class BM25:
    """Okapi BM25 keyword scoring (k1 = 1.2, b = 0.75 are the standard defaults)."""

    def __init__(self, texts, k1=1.2, b=0.75):
        self.vectorizer = CountVectorizer(stop_words="english", min_df=2)
        counts = self.vectorizer.fit_transform(texts)
        self.counts = counts.tocsc()                      # column access = one term across pages
        n_pages = counts.shape[0]
        doc_freq = np.diff(self.counts.indptr)            # pages containing each term
        self.idf = np.log(1 + (n_pages - doc_freq + 0.5) / (doc_freq + 0.5))
        self.page_len = np.asarray(counts.sum(axis=1)).ravel()
        self.avg_len = self.page_len.mean()
        self.k1, self.b = k1, b

    def scores(self, query):
        vocab = self.vectorizer.vocabulary_
        terms = {vocab[t] for t in self.vectorizer.build_analyzer()(query) if t in vocab}
        out = np.zeros(self.counts.shape[0])
        for j in terms:
            col = self.counts[:, j]
            rows, tf = col.indices, col.data
            norm = self.k1 * (1 - self.b + self.b * self.page_len[rows] / self.avg_len)
            out[rows] += self.idf[j] * tf * (self.k1 + 1) / (tf + norm)
        return out


def _ranks(scores):
    """Rank 1 = highest score."""
    ranks = np.empty(len(scores), dtype=int)
    ranks[np.argsort(-scores)] = np.arange(1, len(scores) + 1)
    return ranks


class HybridSearch:
    """BM25 + embeddings, fused with RRF; see module docstring."""

    def __init__(self, pages, vectors, page_index, model):
        self.pages = pages
        self.vectors = vectors.astype(np.float32)
        self.page_index = page_index
        self.model = model
        self.bm25 = BM25((pages["title"] + "\n" + pages["text"]).tolist())
        self.fiscal_year = pages["fiscal_year"].to_numpy()

    def year_filter(self, question):
        years = question_years(question)
        if not years:
            return np.ones(len(self.pages), dtype=bool)
        return (self.fiscal_year >= min(years)) & (self.fiscal_year <= max(years) + 2)

    def dense_scores(self, question):
        q = self.model.encode([QUERY_PREFIX + question], normalize_embeddings=True)[0]
        passage_scores = self.vectors @ q
        page_scores = np.full(len(self.pages), -1.0)
        np.maximum.at(page_scores, self.page_index, passage_scores)  # page = its best passage
        return page_scores

    def scores(self, question, rrf_k=60):
        keep = self.year_filter(question)
        bm25 = np.where(keep, self.bm25.scores(question), -np.inf)
        dense = np.where(keep, self.dense_scores(question), -np.inf)
        fused = 1 / (rrf_k + _ranks(bm25)) + 1 / (rrf_k + _ranks(dense))
        return np.where(keep, fused, 0.0)

    def search(self, question, k=PAGES_PER_QUESTION, per_section=2):
        """Top-k pages for a question, best first, at most `per_section` per section."""
        scores = self.scores(question)
        picked, per = [], {}
        for i in np.argsort(-scores):
            if scores[i] <= 0 or len(picked) == k:
                break
            key = (self.pages.at[i, "doc_id"], self.pages.at[i, "section"])
            if per.get(key, 0) < per_section:
                picked.append(i)
                per[key] = per.get(key, 0) + 1
        hits = self.pages.iloc[picked].copy()
        hits["rank"] = np.arange(1, len(hits) + 1)
        hits["score"] = scores[picked].round(4)
        hits["citation"] = hits.apply(citation, axis=1)
        return hits


def load_search(processed=PROCESSED, version=""):
    """The ready-to-use search, from the embeddings notebook 04 saved
    (version: see load_pages)."""
    from sentence_transformers import SentenceTransformer
    vec_path = processed / f"page_vectors{version}.npy"
    idx_path = processed / f"page_vector_index{version}.npy"
    if not (vec_path.exists() and idx_path.exists()):
        raise FileNotFoundError("Embeddings not found: run notebook 04 first (about 3 minutes).")
    pages = load_pages(processed, version)
    vectors, page_index = np.load(vec_path), np.load(idx_path)
    if page_index.max() != len(pages) - 1:
        raise ValueError("Pages changed since embedding: delete the .npy files and rerun notebook 04.")
    return HybridSearch(pages, vectors, page_index, SentenceTransformer(EMBED_MODEL))
