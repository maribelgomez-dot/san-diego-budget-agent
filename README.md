# san-diego-budget-agent
"RAG agent that answers San Diego budget questions (FY2024–FY2027) with citations, compared to a plain LLM


MSBA 503 Final Project · Maribel Gomez & Andrew Massa · University of San Diego

## Repo layout

| Path | What it holds |
|---|---|
| `notebooks/01_collect_budget_pdfs.ipynb` | Download FY2024–FY2027 adopted budgets; extract text with page numbers |
| `notebooks/02_collect_actuals.ipynb` | Budget vs. actuals from data.sandiego.gov |
| `notebooks/03_scrape_news_minutes.ipynb` | Local news and City Council budget hearing records |
| `notebooks/04_build_index.ipynb` | Chunk and index documents for retrieval |
| `notebooks/05_agent_vs_baseline.ipynb` | Run plain LLM (A) and RAG agent (B) on the test set |
| `notebooks/06_evaluation.ipynb` | Score answers; McNemar's test |
| `notebooks/07_plan_vs_actual.ipynb` | Department over/under-spending |
| `notebooks/08_attention_gap.ipynb` | Public/news attention vs. budget dollars |
| `eval/questions.csv` | ~100 hand-written test questions with answers and sources |
| `src/` | Shared helper code |
| `data/raw/`, `data/processed/` | Downloaded and cleaned data |

## Setup

```bash
pip install -r requirements.txt
```
Put API keys in a `.env` file in the repo root (ignored by git).
