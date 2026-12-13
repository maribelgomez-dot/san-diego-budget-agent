"""Chatbot A (model alone) and Chatbot B (model + our search and calculator tools).

Author: Maribel Gomez (drafted with Claude's help). Uses Andrew's HybridSearch
from src/retrieval.py as Chatbot B's search tool.

Both chatbots get the same model, the same rules and the same settings
(the model's default sampling: Haiku 5.5 rejects temperature=0). The model is
always Claude Haiku 5.5: src/models.py refuses any other.
The only difference is that Chatbot B can call two tools:

- search_budget(query): returns the 8 most relevant City budget pages, each
  labeled with its citation. Chatbot B can search more than once, which is what
  lets it answer two-part questions (e.g. one page for a budget, another for
  the actual spending).
- calculator(expression): exact arithmetic, so percentages and differences are
  computed rather than estimated.

Chatbot A gets no documents and no tools, so it answers from what the model
learned in training. Comparing A and B on the same questions measures what our
search adds.
"""
import ast
import json
import operator
import time

from src.models import check_model

RULES = """You answer questions about the City of San Diego's budget (fiscal years 2024-2027).
Rules:
- Give the specific figure(s) asked for.
- Cite a source for every number: the document title and page.
- If you are not sure of a figure, say so instead of guessing.
- Keep the answer under 150 words."""

AGENT_NOTE = """
You have tools. Use search_budget to find the City budget pages that answer the
question (search more than once if the question needs more than one figure or
document), and use calculator for any arithmetic. Only state figures that appear
on pages you retrieved or that you computed from them, and cite each page as it is
labeled in the search results."""

TOOLS = [
    {
        "name": "search_budget",
        "description": (
            "Search City of San Diego adopted budget books and quarterly, mid-year and "
            "year-end budget monitoring reports (FY2024-FY2027). Returns the most relevant "
            "pages with their text and a citation label. Include the fiscal year and "
            "department in the query when you know them."),
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "What to look for"}},
            "required": ["query"],
        },
    },
    {
        "name": "calculator",
        "description": ("Evaluate an arithmetic expression exactly, e.g. "
                        "'(725600266 - 711915546) / 711915546 * 100'. Supports + - * / ** and parentheses."),
        "input_schema": {
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
        },
    },
]

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg,
        ast.UAdd: operator.pos}


def calculate(expression):
    """Safe arithmetic: numbers and + - * / ** only (no names, no function calls)."""
    def ev(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError("only numbers and + - * / ** are allowed")
    try:
        value = ev(ast.parse(expression.replace(",", "").replace("$", ""), mode="eval").body)
        return f"{value:,.6g}" if abs(value) < 1e6 else f"{value:,.2f}"
    except Exception as e:  # the model sees the error and can retry
        return f"Error: {e}"


def format_hits(hits, chars_per_page=3000):
    """Search results as text for the model: citation label, then the page text."""
    blocks = []
    for _, h in hits.iterrows():
        blocks.append(f"[{h['rank']}] {h['citation']}  (doc_id={h['doc_id']}, PDF page {h['page']})\n"
                      f"{h['text'][:chars_per_page]}")
    return "\n\n---\n\n".join(blocks) if blocks else "No pages found."


def _text(response):
    return "".join(b.text for b in response.content if b.type == "text").strip()


# Edited by Andrew: Haiku 5.5 thinks before it answers, and thinking counts toward
# max_tokens, so a small limit can cut an answer off. 16,000 leaves room; answers
# stay short because the rules ask for under 150 words.
MAX_TOKENS = 16000


def _usage(response):
    u = response.usage
    return u.input_tokens, u.output_tokens


def ask_baseline(client, model, question, max_tokens=MAX_TOKENS):
    """Chatbot A: the model alone, no documents, no tools."""
    check_model(model)  # Haiku 5.5 only (src/models.py)
    # Edited by Andrew: removed temperature=0 (Haiku 5.5 returns an error for it)
    r = client.messages.create(model=model, max_tokens=max_tokens,
                               system=RULES, messages=[{"role": "user", "content": question}])
    tin, tout = _usage(r)
    return {"answer": _text(r), "stop_reason": r.stop_reason,
            "input_tokens": tin, "output_tokens": tout,
            "tool_rounds": 0, "pages_seen": "[]"}, []


def ask_agent(client, model, question, search, max_rounds=6, max_tokens=MAX_TOKENS):
    """Chatbot B: the model with search_budget and calculator, looping until it answers.

    Returns (result, tool_log). tool_log has one row per tool call so the
    evaluation can check which pages the agent actually saw."""
    check_model(model)  # Haiku 5.5 only (src/models.py)
    messages = [{"role": "user", "content": question}]
    tool_log, pages_seen = [], []
    tin = tout = 0
    for round_no in range(1, max_rounds + 2):
        last = round_no > max_rounds  # final round: no tools, must answer
        # tools stay defined (the history contains tool calls), but on the last round
        # tool_choice "none" makes the model answer with what it has
        kwargs = {"tools": TOOLS, "tool_choice": {"type": "none"} if last else {"type": "auto"}}
        r = client.messages.create(model=model, max_tokens=max_tokens,  # temperature=0 removed (Andrew)
                                   system=RULES + AGENT_NOTE, messages=messages, **kwargs)
        a, b = _usage(r)
        tin, tout = tin + a, tout + b
        if r.stop_reason != "tool_use":
            break
        messages.append({"role": "assistant", "content": r.content})
        results = []
        for block in r.content:
            if block.type != "tool_use":
                continue
            if block.name == "search_budget":
                hits = search.search(block.input.get("query", question))
                output = format_hits(hits)
                found = list(zip(hits["doc_id"], hits["page"].astype(int)))
                pages_seen += [p for p in found if p not in pages_seen]
                detail = json.dumps([f"{d}:{p}" for d, p in found])
            elif block.name == "calculator":
                output = calculate(block.input.get("expression", ""))
                detail = output
            else:
                output, detail = f"Unknown tool {block.name}", ""
            tool_log.append({"round": round_no, "tool": block.name,
                             "input": json.dumps(block.input), "result": detail})
            results.append({"type": "tool_result", "tool_use_id": block.id, "content": output})
        messages.append({"role": "user", "content": results})
    # stop_reason (added by Andrew): "end_turn" is a normal answer; "max_tokens" = cut off
    return {"answer": _text(r), "stop_reason": r.stop_reason,
            "input_tokens": tin, "output_tokens": tout,
            "tool_rounds": len({t["round"] for t in tool_log}),
            "pages_seen": json.dumps([f"{d}:{p}" for d, p in pages_seen])}, tool_log


def run_all(client, questions, systems, answers_path, tools_path, search=None, pause=0.0):
    """Run every (question, system) pair and append to CSVs as it goes.

    Pairs already in answers_path are skipped, so a crash or a rerun never pays
    for the same answer twice."""
    import pandas as pd
    done = set()
    if answers_path.exists():
        prev = pd.read_csv(answers_path, dtype=str)
        done = set(zip(prev["question_id"], prev["system"]))
    for _, q in questions.iterrows():
        for name, spec in systems.items():
            if (q["question_id"], name) in done:
                continue
            t0 = time.time()
            if spec["tools"]:
                res, log = ask_agent(client, spec["model"], q["question"], search)
            else:
                res, log = ask_baseline(client, spec["model"], q["question"])
            row = {"question_id": q["question_id"], "question_type": q["question_type"],
                   "system": name, "model": spec["model"], **res,
                   "seconds": round(time.time() - t0, 1)}
            pd.DataFrame([row]).to_csv(answers_path, mode="a", index=False,
                                       header=not answers_path.exists())
            if log:
                pd.DataFrame([{"question_id": q["question_id"], "system": name, **t} for t in log]) \
                  .to_csv(tools_path, mode="a", index=False, header=not tools_path.exists())
            print(f"{q['question_id']} {name:<14} {res['tool_rounds']} tool rounds  "
                  f"{row['seconds']}s  {res['answer'][:70]!r}")
            time.sleep(pause)
