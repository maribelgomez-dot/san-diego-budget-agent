"""Chatbot C: Chatbot B plus fixes, each one switchable, with the cost of every answer.

Author: Andrew Massa (drafted with Claude's help). Builds on Maribel's
src/chatbots.py (same rules, tools, calculator and page formatting).

Chatbot B missed 7 of 50 questions. Five misses came from our Python pipeline
(search ranked the right table page far down, or the table text was
scrambled), the rest from the model mixing up General Fund and all-funds
totals. Chatbot C adds fixes one at a time so we can measure what each one
buys in accuracy and what it costs:

- tables  (fix 1): search the re-extracted pages where each table row is one
  line (src/page_text.py). Chosen by which `search` object is passed in.
- rules   (fix 4): extra prompt rules about funds, timeframes and sources.
- browse  (fix 3): tools to list the documents and open exact pages, so the
  model can go straight to a table instead of relying on search ranking.
- page_chars: how much of each search result page the model sees. B (and C1)
  cut pages at 3,000 characters, which silently dropped the bottom rows of 252
  long table pages; 6,000 covers 99% of pages.
- cache: prompt caching. Each tool round re-sends the whole conversation, so
  caching it makes later rounds cheaper. Doesn't change answers.
- effort: Haiku 5.5's thinking effort ("low" is cheaper; default "medium").

Every model stays Claude Haiku 5.5: our API budget is $10, so no Opus runs
(src/models.py enforces this: any other model raises an error before a call).
"""
import json
import time

import pandas as pd

from src.models import check_model
from src.chatbots import AGENT_NOTE, MAX_TOKENS, RULES, TOOLS, _text, calculate, format_hits

# Claude Haiku 5.5 prices, $ per million tokens (platform.claude.com pricing, Dec 2026).
# A request whose prompt is over 100K tokens is billed at the long-prompt rates.
# Cache writes cost 1.25x the input rate and cache reads 0.1x.
PRICES = {"claude-haiku-5-5": {"short": (0.10, 0.50), "long": (0.50, 2.50)}}
LONG_PROMPT = 100_000


def request_cost(usage, model):
    """Dollar cost of one API request from its usage block."""
    inp = usage.input_tokens or 0
    write = getattr(usage, "cache_creation_input_tokens", 0) or 0
    read = getattr(usage, "cache_read_input_tokens", 0) or 0
    prompt = inp + write + read
    rate_in, rate_out = PRICES[model]["long" if prompt > LONG_PROMPT else "short"]
    return (inp * rate_in + write * rate_in * 1.25 + read * rate_in * 0.1
            + usage.output_tokens * rate_out) / 1e6


EXTRA_RULES = """
How City budget documents work (use this to pick the right figure):
- Budget book department pages show two different totals: "Total Department
  Expenditures" covers all funds, and the "General Fund" table below it covers
  only the General Fund. If the question says General Fund, use the General Fund
  figure; otherwise use the total department expenditures.
- Match the document to the timeframe in the question. Adopted budget: the
  adopted budget book for that year. "As of" the first quarter, mid-year or third
  quarter: that report's current budget or projection. Actual spending for a
  completed fiscal year: that year's Year-End Financial Performance Report
  (its Attachment schedules list every General Fund department), or the
  "Actual" column of a later budget book.
- When comparing two years, take both figures from one table that shows both
  years if one exists, so they are measured the same way.
- Answer the question that was asked. Never present a different measure (an
  adopted budget for a current budget, all funds for General Fund, a budget for
  an actual) as the answer. If you can't find the exact figure, search again
  with different words or open the likely document; if it still isn't there,
  say so."""

BROWSE_NOTE = """
You can also browse the documents directly: list_documents shows every document
with its page count and the titles of its schedules and attachments; read_pages
opens up to 5 pages of one document. When you know which document and table
hold the answer, opening the page is more reliable than searching."""

BROWSE_TOOLS = [
    {
        "name": "list_documents",
        "description": ("List the City budget documents we have (adopted budget books and the "
                        "quarterly, mid-year, third quarter and year-end monitoring reports for "
                        "FY2024-FY2027), with page counts and, for each report, the PDF pages "
                        "where its schedules and attachment tables start."),
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "read_pages",
        "description": ("Open pages of one document by its doc_id (from list_documents or a "
                        "search result) and PDF page numbers. At most 5 pages per call."),
        "input_schema": {
            "type": "object",
            "properties": {
                "doc_id": {"type": "string"},
                "first_page": {"type": "integer", "description": "First PDF page"},
                "last_page": {"type": "integer", "description": "Last PDF page (at most first_page + 4)"},
            },
            "required": ["doc_id", "first_page"],
        },
    },
]


def document_guide(pages, documents):
    """Text for list_documents: each document, its pages, and where its tables start.

    A report's table pages are found from their titles: the first lines of a
    page that name a Schedule, Attachment or Table. Budget books are too long
    to list page by page, so for them we list where each department's
    "Department Summary" page is."""
    def table_title(text, starts):
        """'Attachment 4 / Schedule 2 - General Fund Department Expenditure Status Report'."""
        head = [l.strip() for l in text.split("\n")[:8]]
        idx = [i for i, l in enumerate(head) if l.startswith(starts)]
        if not idx:
            return None
        labels = [head[i] for i in idx]
        after = head[idx[-1] + 1] if idx[-1] + 1 < len(head) else ""
        return " / ".join(dict.fromkeys(labels)) + (f" - {after}" if after else "")

    lines = []
    for doc in documents.sort_values(["fiscal_year", "doc_type"]).itertuples():
        doc_pages = pages[pages["doc_id"] == doc.doc_id]
        lines.append(f"\n{doc.doc_id}: {doc.title} ({doc.pages} pages)")
        book = doc.doc_type == "adopted_budget"
        if book:
            summary = doc_pages[doc_pages["text"].str.contains("Department Summary", regex=False)]
            depts = [f"{t.split(chr(10))[0].strip()} p.{p}" for t, p in zip(summary["text"], summary["page"])
                     if not t.startswith("Guide")]
            lines.append("  Department Summary pages: " + "; ".join(dict.fromkeys(depts)))
        starts = ("Schedule",) if book else ("Schedule", "Attachment", "Table")
        seen = set()
        for text, page in zip(doc_pages["text"], doc_pages["page"]):
            name = table_title(text, starts)
            if name and name not in seen:
                seen.add(name)
                lines.append(f"  p.{page}: {name[:120]}")
    return "\n".join(lines)


def read_pages(pages, doc_id, first, last=None):
    """The requested pages, formatted like search results (with citations)."""
    from src.retrieval import citation
    last = min(last or first, first + 4)
    hits = pages[(pages["doc_id"] == doc_id) & pages["page"].between(first, last)].copy()
    if hits.empty:
        return pd.DataFrame(), f"No pages {first}-{last} in {doc_id} (check list_documents)."
    hits["rank"] = range(1, len(hits) + 1)
    hits["citation"] = hits.apply(citation, axis=1)
    return hits, format_hits(hits, chars_per_page=9000)  # whole pages


def ask_agent_c(client, model, question, search, rules=False, browse=False, cache=False,
                effort=None, guide=None, page_chars=3000, final_nudge=False, max_rounds=6,
                max_tokens=MAX_TOKENS):
    """Chatbot C's agent loop (B's loop from src/chatbots.py plus the switches above).

    final_nudge (C3 on): if the model uses up its tool rounds and then answers with
    no text (it happened on Q36 and Q39 in C2), ask once more for its best final
    answer. B, C1 and C2 ran without it.

    Returns (result, tool_log) like ask_agent, plus cost_usd and cache token counts."""
    check_model(model)  # Haiku 5.5 only (src/models.py)
    system = RULES + AGENT_NOTE + (EXTRA_RULES if rules else "") + (BROWSE_NOTE if browse else "")
    tools = TOOLS + (BROWSE_TOOLS if browse else [])
    extra = {}
    if cache:
        extra["cache_control"] = {"type": "ephemeral"}  # caches the conversation so far each round
    if effort:
        extra["output_config"] = {"effort": effort}

    messages = [{"role": "user", "content": question}]
    tool_log, pages_seen = [], []
    totals = {"input_tokens": 0, "output_tokens": 0, "cache_write_tokens": 0,
              "cache_read_tokens": 0, "cost_usd": 0.0}
    for round_no in range(1, max_rounds + 2):
        last = round_no > max_rounds  # final round: no tools, must answer
        r = client.messages.create(
            model=model, max_tokens=max_tokens, system=system, messages=messages, tools=tools,
            tool_choice={"type": "none"} if last else {"type": "auto"}, **extra)
        u = r.usage
        totals["input_tokens"] += u.input_tokens
        totals["output_tokens"] += u.output_tokens
        totals["cache_write_tokens"] += getattr(u, "cache_creation_input_tokens", 0) or 0
        totals["cache_read_tokens"] += getattr(u, "cache_read_input_tokens", 0) or 0
        totals["cost_usd"] += request_cost(u, model)
        if r.stop_reason != "tool_use":
            break
        messages.append({"role": "assistant", "content": r.content})
        results = []
        for block in r.content:
            if block.type != "tool_use":
                continue
            found = []
            if block.name == "search_budget":
                hits = search.search(block.input.get("query", question))
                output = format_hits(hits, chars_per_page=page_chars)
                found = list(zip(hits["doc_id"], hits["page"].astype(int)))
            elif block.name == "calculator":
                output = calculate(block.input.get("expression", ""))
            elif block.name == "list_documents":
                output = guide
            elif block.name == "read_pages":
                try:
                    hits, output = read_pages(search.pages, block.input.get("doc_id", ""),
                                              int(block.input.get("first_page", 0)),
                                              block.input.get("last_page") and int(block.input["last_page"]))
                    found = list(zip(hits.get("doc_id", []), hits.get("page", pd.Series(dtype=int)).astype(int)))
                except (TypeError, ValueError) as e:
                    output = f"Error: {e}"
            else:
                output = f"Unknown tool {block.name}"
            pages_seen += [p for p in found if p not in pages_seen]
            detail = json.dumps([f"{d}:{p}" for d, p in found]) if found else output[:200]
            tool_log.append({"round": round_no, "tool": block.name,
                             "input": json.dumps(block.input), "result": detail})
            results.append({"type": "tool_result", "tool_use_id": block.id, "content": output})
        messages.append({"role": "user", "content": results})
    if final_nudge and not _text(r):
        messages += [{"role": "assistant", "content": r.content},
                     {"role": "user", "content": "Give your final answer now, using only what you found. "
                                                 "If you did not find the figure, say so."}]
        r = client.messages.create(model=model, max_tokens=max_tokens, system=system, messages=messages,
                                   tools=tools, tool_choice={"type": "none"}, **extra)
        u = r.usage
        totals["input_tokens"] += u.input_tokens
        totals["output_tokens"] += u.output_tokens
        totals["cache_write_tokens"] += getattr(u, "cache_creation_input_tokens", 0) or 0
        totals["cache_read_tokens"] += getattr(u, "cache_read_input_tokens", 0) or 0
        totals["cost_usd"] += request_cost(u, model)
    return {"answer": _text(r), "stop_reason": r.stop_reason, **totals,
            "cost_usd": round(totals["cost_usd"], 6),
            "tool_rounds": len({t["round"] for t in tool_log}),
            "pages_seen": json.dumps([f"{d}:{p}" for d, p in pages_seen])}, tool_log


def run_variants(client, questions, variants, answers_path, tools_path, budget_usd=None):
    """Run every (question, variant) pair, appending to CSVs as it goes.

    variants: {name: dict(model=..., search=..., rules=..., browse=..., cache=..., effort=...)}.
    Pairs already saved are skipped, so a rerun never pays twice. Stops before
    starting a new answer once the money spent in this file reaches budget_usd."""
    done, spent = set(), 0.0
    if answers_path.exists():
        prev = pd.read_csv(answers_path, dtype={"question_id": str, "system": str})
        done = set(zip(prev["question_id"], prev["system"]))
        spent = prev["cost_usd"].sum()
    for name, spec in variants.items():
        spec = dict(spec)
        model, search = spec.pop("model"), spec.pop("search")
        for _, q in questions.iterrows():
            if (q["question_id"], name) in done:
                continue
            if budget_usd is not None and spent >= budget_usd:
                print(f"Stopped: ${spent:.2f} spent, budget ${budget_usd:.2f}")
                return
            t0 = time.time()
            res, log = ask_agent_c(client, model, q["question"], search, **spec)
            spent += res["cost_usd"]
            row = {"question_id": q["question_id"], "question_type": q["question_type"],
                   "system": name, "model": model, **res, "seconds": round(time.time() - t0, 1)}
            pd.DataFrame([row]).to_csv(answers_path, mode="a", index=False,
                                       header=not answers_path.exists())
            if log:
                pd.DataFrame([{"question_id": q["question_id"], "system": name, **t} for t in log]) \
                  .to_csv(tools_path, mode="a", index=False, header=not tools_path.exists())
            print(f"{q['question_id']} {name:<12} {res['tool_rounds']} rounds  ${res['cost_usd']:.4f}  "
                  f"{row['seconds']}s  {res['answer'][:60]!r}")
