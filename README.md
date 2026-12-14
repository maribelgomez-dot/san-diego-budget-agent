# san-diego-budget-agent
AI agent that answers San Diego budget questions (FY2024–FY2027) with citations, compared to a plain LLM


MSBA 503 Final Project · Maribel Gomez & Andrew Massa · University of San Diego

## Results in brief

We wanted to know whether a **small, cheap model** (Claude Haiku 5.5) could answer City budget questions accurately and cite the page each figure came from, if we gave it our own search and tools.

| Chatbot | What it has | Correct |
|---|---|---|
| A | Haiku 5.5 alone, answering from memory | 1 of 50 (it declined 49) |
| B | Haiku 5.5 + our hybrid search + a calculator | 43 of 50 |
| **C3 (final)** | B + readable tables, prompt rules on funds and timeframes, and tools to list documents and open exact pages | **169 of 170** (49/50 development, 20/20 held-out, 100/100 new questions) |

C3 costs about **$0.004 per question**. All API spending in notebook 09, including B's held-out run, came to $1.32.

## One model only: Claude Haiku 5.5

The whole point is that a small model with good tools can be accurate, and our API key holds **$10**. So every Claude API call uses Haiku 5.5, and `src/models.py` enforces it: `check_model` raises an error before any request that names another model (Opus included), so a mistake costs nothing. Anything new that calls the Claude API must use `HAIKU` from `src/models.py` and call `check_model`.

## Repo layout

| Path | What it holds |
|---|---|
| `notebooks/01_collect_budget_pdfs.ipynb` | Download the FY2024–FY2027 adopted budgets and monitoring reports (27 documents, 6,867 pages); extract text with PDF and printed page numbers |
| `notebooks/02_sentiment_model.ipynb` | Prediction model: does news coverage or tone (VADER) in the 9 months before a proposed budget predict whether a department's adopted budget goes up, or beats the typical department? Logistic regression, leave-one-year-out test vs. baselines, permutation test, regression with year effects (FY2025–FY2027, 104 department-years) |
| `notebooks/03_scrape_news_minutes.ipynb` | Local news about the City budget (Voice of San Diego, Times of San Diego, inewsource), 2023–2026: 2,217 stories. Council hearing records not collected |
| `notebooks/04_build_index.ipynb` | Hybrid search index (BM25 + embeddings) and retrieval hit rate |
| `notebooks/05_agent_vs_baseline.ipynb` | Run Chatbot A (Haiku 5.5 alone) and Chatbot B (Haiku 5.5 + budget search and calculator tools) through the Claude API |
| `notebooks/06_evaluation.ipynb` | Grade A and B; McNemar's test |
| `notebooks/07_plan_vs_actual.ipynb` | Department over- and under-spending, FY2024 and FY2025 |
| `notebooks/08_attention_gap.ipynb` | News coverage vs. General Fund dollars by department (stories labeled by Claude Haiku 5.5) |
| `notebooks/09_chatbot_c.ipynb` | Chatbot C: fixes added one at a time (C1–C4), with accuracy and cost for each; held-out test; final C3 vs. C4 test on 100 new questions |
| `eval/questions.csv` | 50 development questions (10 per type) with verified answers and source pages |
| `eval/questions_holdout.csv` | 20 held-out questions, run once after all tuning was finished |
| `eval/questions_final100.csv` | 100 new questions for the final test, including 10 that the documents can't answer |
| `eval/answers*.csv`, `eval/tool_calls*.csv` | Every chatbot answer, and every search, page read and calculation the agents made (`_c` = Chatbot C, `_holdout`, `_final100`) |
| `eval/grading_sheet_reviewed.csv`, `eval/grading_sheet_c_reviewed.csv`, `eval/grading_final100.csv` | Final grades: every answer checked against the verified answer and source pages, with notes |
| `src/models.py` | The one allowed model (Haiku 5.5) and the check that refuses any other |
| `src/retrieval.py` | Hybrid search over the budget pages (the agents' `search_budget` tool) |
| `src/chatbots.py` | Chatbot A and Chatbot B |
| `src/chatbot_c.py` | Chatbot C: switchable fixes, browse tools (`list_documents`, `read_pages`), cost tracking |
| `src/page_text.py` | Re-extracts table pages so each table row is one line of text (Chatbot C) |
| `src/scoring.py` | Auto-grading helpers (first pass before the hand check) |
| `src/news.py` | News download (WordPress search API) and story labeling with Claude Haiku 5.5 |
| `src/clean_county_budget.py` | Cleans County of San Diego expenditures by group (reference data, not the City budget) |
| `data/raw/budgets/` | City adopted budget books (not in git; notebook 01 re-downloads them) |
| `data/raw/city_reports/` | City quarterly, mid-year and year-end monitoring reports, FY2024–FY2027 (not in git) |
| `data/raw/news/` | News article text and label cache (not in git: copyrighted) |
| `data/raw/city_report_links.csv` | 720 City financial report PDF links scraped from sandiego.gov |
| `data/raw/county/` | County adopted expenditures by group, budget years 2025–2028 |
| `data/processed/` | Page text (`budget_pages.parquet`; `_v2` = table pages re-extracted for Chatbot C), embeddings, document list, and the plan-vs-actual and attention-gap tables |
| `Presentation Slides/BudgetBot_SD_presentation.pptx` | Final presentation, including Chatbot C's results (slides 11–12) |
| `docs/` | Project draft and figures. `BudgetBot_SD_presentation.pdf` is an earlier version of the presentation, made before Chatbot C, so it reports only Chatbot B's results |

## Prediction model (notebook 02)

News coverage and tone do not predict next year's department budgets: on headline tone, the news models land at or below simple baselines (permutation p = 0.51 and 0.94) and tone's regression coefficient is near zero. Notebook 02 scores full article text automatically when `data/raw/news/stories.parquet` (notebook 03) is present; rerun it there for the final numbers. No Claude API calls (VADER runs locally).

## Setup

```bash
pip install -r requirements.txt
```

Notebooks 05, 08 and 09 call the Claude API. Put your key in a `.env` file in the repo root (ignored by git):

```
ANTHROPIC_API_KEY=sk-ant-...
```

Or sign in once with `ant auth login` (Claude Console account) and skip the key.

The original page embeddings (`page_vectors.npy`, `page_vector_index.npy`) are not in git. Run notebook 04 once (about 3 minutes) before running Chatbot B. Chatbot C's `_v2` embeddings are included.
