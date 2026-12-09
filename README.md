# san-diego-budget-agent
AI agent that answers San Diego budget questions (FY2024–FY2027) with citations, compared to a plain LLM


MSBA 503 Final Project · Maribel Gomez & Andrew Massa · University of San Diego

## Repo layout

| Path | What it holds |
|---|---|
| `notebooks/01_collect_budget_pdfs.ipynb` | Download FY2024–FY2027 adopted budgets; extract text with page numbers |
| `notebooks/02_collect_actuals.ipynb` | Budget vs. actuals from data.sandiego.gov |
| `notebooks/03_scrape_news_minutes.ipynb` | Local news about the City budget (Voice of San Diego, Times of San Diego, inewsource), 2023–2026. Council hearing records not collected |
| `notebooks/04_build_index.ipynb` | Hybrid search index (BM25 + embeddings) and retrieval hit rate |
| `notebooks/05_agent_vs_baseline.ipynb` | Run Chatbot A (Haiku 5.5 alone) and Chatbot B (Haiku 5.5 + our agent: budget search and calculator tools) through the Claude API |
| `notebooks/06_evaluation.ipynb` | Score answers; McNemar's test |
| `notebooks/07_plan_vs_actual.ipynb` | Department over/under-spending |
| `notebooks/08_attention_gap.ipynb` | News coverage vs. General Fund dollars by department (stories labeled by Claude Haiku 5.5) |
| `eval/questions.csv` | 50 hand-written test questions (10 per type) with answers and source pages |
| `eval/answers.csv`, `eval/tool_calls.csv` | Each chatbot's answers, and every search and calculation the agent made |
| `eval/grading_sheet_reviewed.csv` | Final grades: every answer reviewed against the verified answer and source pages (by Claude; see `reviewed_by`) |
| `src/retrieval.py` | Hybrid search over the budget pages (Chatbot B's `search_budget` tool) |
| `src/chatbots.py` | Chatbot A (Haiku 5.5 alone) and Chatbot B (Haiku 5.5 + search and calculator tools) |
| `src/scoring.py` | Auto-scoring helpers for notebook 06 |
| `src/news.py` | News download (WordPress search API) and story labeling with Claude Haiku 5.5 |
| `src/` | Shared helper code |
| `src/clean_county_budget.py` | Cleans County of San Diego expenditures by group (reference data, not the City budget) |
| `data/raw/budgets/` | City adopted budget books (not in git; re-downloaded) |
| `data/raw/city_reports/` | City quarterly, mid-year and year-end monitoring reports, FY2024–FY2027 (not in git) |
| `data/raw/city_report_links.csv` | 720 City financial report PDF links scraped from sandiego.gov |
| `data/raw/county/` | County adopted expenditures by group, budget years 2025–2028 |
| `data/processed/` | Cleaned data and retrieval chunks |
| `docs/` | Project draft, final presentation (`BudgetBot_SD_presentation.pdf`), and figures |

## Setup

```bash
pip install -r requirements.txt
```
Notebook 05 calls the Claude API. Put your key in a `.env` file in the repo root (ignored by git):

```
ANTHROPIC_API_KEY=sk-ant-...
```

Or sign in once with `ant auth login` (Claude Console account) and skip the key.
