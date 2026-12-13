"""Collect local news stories about the City budget (notebook 03).

Author: Andrew Massa (drafted with Claude's help).

Voice of San Diego, Times of San Diego and inewsource all run WordPress, which
offers a public search API (/wp-json/wp/v2/posts). Their robots.txt files allow
general crawlers. We ask for one page of 100 results at a time, wait between
requests, and cache every page so a rerun downloads nothing.

Article text stays in data/raw/news/ (not in git: it's the outlets' copyrighted
work). Only titles, links, dates and our tags go into data/processed/.
"""
import html
import json
import re
import time
from pathlib import Path

import requests

from src.models import HAIKU, check_model

OUTLETS = {
    "Voice of San Diego": "voiceofsandiego.org",
    "Times of San Diego": "timesofsandiego.com",
    "inewsource": "inewsource.org",
}
HEADERS = {"User-Agent": "Mozilla/5.0 (student research project; budget news study)"}
FIELDS = "id,date,link,title,content"


def fetch_outlet(outlet, cache_dir, search="city budget", after="2023-01-01T00:00:00", pause=2.0):
    """All posts matching `search` since `after`, as a list of dicts. Pages are cached as JSON."""
    site = OUTLETS[outlet]
    cache_dir = Path(cache_dir) / site
    cache_dir.mkdir(parents=True, exist_ok=True)
    posts, page = [], 1
    while True:
        path = cache_dir / f"page_{page:03d}.json"
        if path.exists():
            batch = json.loads(path.read_text())
        else:
            r = requests.get(f"https://{site}/wp-json/wp/v2/posts", headers=HEADERS, timeout=180,
                             params={"search": search, "after": after, "per_page": 100, "page": page,
                                     "_fields": FIELDS, "orderby": "date"})
            if r.status_code == 400:  # past the last page
                break
            r.raise_for_status()
            batch = r.json()
            path.write_text(json.dumps(batch))
            time.sleep(pause)
        if not batch:
            break
        posts += batch
        if len(batch) < 100:
            break
        page += 1
    return [{"outlet": outlet, "date": p["date"][:10], "url": p["link"],
             "title": clean(p["title"]["rendered"]), "text": clean(p["content"]["rendered"])} for p in posts]


def clean(s):
    """HTML to plain text, one paragraph per line."""
    s = re.sub(r"<(script|style)\b.*?</\1>", " ", s, flags=re.S | re.I)
    s = re.sub(r"</(p|h\d|li|blockquote)>|<br\s*/?>", "\n", s, flags=re.I)
    s = html.unescape(re.sub(r"<[^>]+>", " ", s))
    lines = (re.sub(r"[ \t\r\f\v]+", " ", line).strip() for line in s.split("\n"))
    return "\n".join(line for line in lines if line)


# ---------------------------------------------------------------------------
# Tagging stories with Claude Haiku 5.5 (notebook 08)
# ---------------------------------------------------------------------------
from concurrent.futures import ThreadPoolExecutor
from typing import List, Literal

from pydantic import BaseModel

# The City's General Fund departments, spelled as in the FY2027 budget book's
# "Summary of General Fund Expenditures by Department" (Vol. 1, p. 121), so tags
# match the dollar table exactly.
DEPARTMENTS = (
    "City Attorney", "City Auditor", "City Clerk", "City Council", "City Planning", "City Treasurer",
    "Citywide Program Expenditures", "Communications", "Compliance", "Department of Finance",
    "Department of Information Technology", "Development Services", "Economic Development",
    "Environmental Services", "Ethics Commission", "Fire-Rescue", "General Services",
    "Homelessness Strategies and Solutions", "Human Resources", "Library",
    "Office of the Commission on Police Practices", "Office of the IBA", "Office of the Mayor",
    "Parks & Recreation", "Performance & Analytics", "Personnel", "Police", "Public Utilities",
    "Purchasing and Contracting", "Stormwater", "Transportation",
)
Department = Literal[DEPARTMENTS]


class StoryTags(BaseModel):
    about_city_budget: bool
    departments: List[Department]


TAG_PROMPT = """You label local news stories for a study of what San Diego news covers about the City budget.

1. about_city_budget: true only if a substantial part of the story is about the City of San Diego \
government's budget, spending, revenues, fees, taxes, deficits, cuts or staffing costs. False for stories \
mainly about the County of San Diego, school districts, other cities (Chula Vista, Escondido...), the \
state, utilities like SDG&E or the Water Authority, or San Diego in general without City budget content. \
Newsletters that cover several topics count only if one of their items is about the City budget.

2. departments: the City departments whose money (budget, spending, cuts, fees, overtime, staffing levels, \
funding) the story discusses. Map services to departments: police and overtime for officers -> Police; \
firefighters, lifeguards, ambulances -> Fire-Rescue; homeless shelters and services -> Homelessness \
Strategies and Solutions; trash collection and the trash fee -> Environmental Services; streets, \
potholes, sidewalks, streetlights -> Transportation; storm drains and flood control -> Stormwater; \
libraries -> Library; parks, rec centers, pools, Balboa Park -> Parks & Recreation; permits -> Development \
Services. Leave a department out if it is only mentioned in passing, not in connection with money. \
Empty list if the story isn't about the City budget."""


def tag_story(client, title, text, model=HAIKU):
    """One story -> StoryTags (validated against the schema)."""
    check_model(model)  # Haiku 5.5 only (src/models.py)
    r = client.messages.parse(
        model=model, max_tokens=4000, system=TAG_PROMPT,
        output_config={"effort": "low"},  # a simple classification
        messages=[{"role": "user", "content": f"Title: {title}\n\n{text}"}],
        output_format=StoryTags,
    )
    return r.parsed_output, r.usage


def tag_all(client, stories, cache_path, workers=4):
    """Tag every story (a DataFrame with url, title, text). Results are appended to a JSONL cache keyed by
    URL as each one finishes, so a rerun only tags new stories. Returns {url: {...labels...}}.
    The account allows 500,000 input tokens a minute, so we run 4 at a time and wait out rate limits."""
    import anthropic
    from concurrent.futures import as_completed

    cache_path = Path(cache_path)
    done = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            row = json.loads(line)
            done[row["url"]] = row
    todo = [s for s in stories.itertuples() if s.url not in done]

    def work(s):
        for attempt in range(10):
            try:
                tags, usage = tag_story(client, s.title, s.text)
                break
            except anthropic.RateLimitError:
                time.sleep(30)
        else:
            raise RuntimeError(f"still rate limited after 10 tries: {s.url}")
        return {"url": s.url, **tags.model_dump(), "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens}

    with ThreadPoolExecutor(workers) as pool, cache_path.open("a") as out:
        futures = [pool.submit(work, s) for s in todo]
        for i, f in enumerate(as_completed(futures), 1):
            row = f.result()
            out.write(json.dumps(row) + "\n")
            out.flush()
            done[row["url"]] = row
            if i % 200 == 0:
                print(f"  tagged {i}/{len(todo)}", flush=True)
    return done
