#!/usr/bin/env python3
"""
Historical bug corpus crawler (PyTorch + TensorFlow).

Crawls GitHub issues that (a) are bug reports, (b) are TEMPORALLY SEPARATED from
the evaluation bugs via `created:<2024-06-01`, and (c) involve a concrete API
operator. Emits a JSONL corpus where each line is one dated + versioned bug.

Temporal separation: the 55 evaluation (newly-discovered) bugs were confirmed
2024-06 .. 2026-06. The historical corpus therefore contains only issues with
created_at < 2024-06-01, so no evaluation bug can leak into the boundary source.

Uses the GitHub *search* API (10 req/min unauthenticated), whose results already
carry full issue metadata (number/title/body/labels/created_at/closed_at/state),
so the corpus is built without burning the stricter core API quota.

Output: historical_bug_corpus.jsonl
"""

import os
import re
import json
import time
import requests
import sys
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "historical_bug_corpus.jsonl")

# Temporal separation cutoff — must predate the earliest evaluation bug.
# (Earliest evaluation-bug confirmation date observed: 2024-06-14.)
TEMP_CUTOFF = "2024-06-01"

SEARCH_API = "https://api.github.com/search/issues"
HEADERS = {"Accept": "application/vnd.github.v3+json"}

# Query set — bug-label queries plus crash-keyword queries, per repo.
QUERIES = [
    # PyTorch
    'repo:pytorch/pytorch is:issue label:"module: bug"',
    "repo:pytorch/pytorch is:issue label:bug",
    "repo:pytorch/pytorch is:issue segfault",
    "repo:pytorch/pytorch is:issue crash label:bug",
    "repo:pytorch/pytorch is:issue \"out of bounds\" label:bug",
    "repo:pytorch/pytorch is:issue \"division by zero\" label:bug",
    # TensorFlow
    'repo:tensorflow/tensorflow is:issue label:"type:bug"',
    "repo:tensorflow/tensorflow is:issue label:bug",
    "repo:tensorflow/tensorflow is:issue segfault",
    "repo:tensorflow/tensorflow is:issue crash label:bug",
    "repo:tensorflow/tensorflow is:issue \"CHECK failed\" label:bug",
]

# API-name patterns (torch.* / tf.*)
API_RE = re.compile(
    r"\b(torch(?:\.nn\.functional|\.nn|\.ops\.aten|\.linalg|\.fft|\.distributed|\.cuda|\.jit|\._)?\.\w+"
    r"|tf\.(?:raw_ops|nn|data|signal|linalg|image|math|compat\.v1)?\.\w+)\b"
)

# Version patterns in issue body
VERSION_RES = [
    re.compile(r"(?:PyTorch|torch)\s+(?:version[:\s]*)?([0-9]+\.[0-9]+(?:\.[0-9]+)?(?:[a-zA-Z0-9.+-]*)?)", re.I),
    re.compile(r"(?:TensorFlow|tensorflow|TF)\s+(?:version[:\s]*)?([0-9]+\.[0-9]+(?:\.[0-9]+)?(?:[a-zA-Z0-9.+-]*)?)", re.I),
    re.compile(r"([0-9]+\.[0-9]+\.[0-9]+(?:[a-zA-Z0-9.+-]*))"),
]


def search(query, page=1):
    params = {
        "q": f"{query} created:<{TEMP_CUTOFF}",
        "per_page": 100,
        "page": page,
        "sort": "created",
        "order": "asc",
    }
    for attempt in range(3):
        try:
            r = requests.get(SEARCH_API, headers=HEADERS, params=params, timeout=30)
            if r.status_code == 200:
                return r.json()
            elif r.status_code == 403:
                # rate limited — wait for reset
                reset = int(r.headers.get("X-RateLimit-Reset", time.time() + 60))
                wait = max(reset - time.time(), 5)
                print(f"  rate-limited, waiting {wait:.0f}s ...", flush=True)
                time.sleep(wait)
                continue
            elif r.status_code == 422:
                return {"items": [], "total_count": 0, "invalid": True}
            else:
                print(f"  HTTP {r.status_code}: {r.text[:120]}", flush=True)
                time.sleep(5)
        except requests.RequestException as e:
            print(f"  err: {e}", flush=True)
            time.sleep(5)
    return {"items": [], "total_count": 0}


def extract_version(body):
    body = body or ""
    for r in VERSION_RES:
        m = r.search(body)
        if m:
            return m.group(1)
    return ""


def extract_apis(title, body):
    text = f"{title}\n{body}"
    apis = sorted(set(API_RE.findall(text)))
    return apis


def normalize(item, repo):
    return {
        "repo": repo,
        "number": item.get("number"),
        "url": item.get("html_url"),
        "title": item.get("title"),
        "state": item.get("state"),
        "created_at": item.get("created_at"),
        "closed_at": item.get("closed_at"),
        "labels": [l.get("name") for l in item.get("labels", [])],
        "is_pr": bool(item.get("pull_request")),
        "api_names": extract_apis(item.get("title"), item.get("body")),
        "affected_version": extract_version(item.get("body")),
        "body": (item.get("body") or "")[:6000],
        "comments": item.get("comments"),
    }


def main():
    seen = {}          # (repo, number) -> record
    n_reqs = 0
    for q in QUERIES:
        repo = "pytorch/pytorch" if "pytorch" in q else "tensorflow/tensorflow"
        print(f"\n=== {q}  (created:<{TEMP_CUTOFF}) ===", flush=True)
        page = 1
        total = None
        while page <= 10:  # max 10 pages = 1000 per query
            data = search(q, page)
            n_reqs += 1
            if data.get("invalid"):
                break
            if total is None:
                total = data.get("total_count", 0)
                print(f"  total_count={total}", flush=True)
            items = data.get("items", [])
            if not items:
                break
            new = 0
            for it in items:
                key = (repo, it.get("number"))
                if key in seen or it.get("pull_request"):
                    continue
                rec = normalize(it, repo)
                # keep only bug-like issues that name at least one API operator
                if rec["api_names"]:
                    seen[key] = rec
                    new += 1
            print(f"  page {page}: fetched {len(items)}, kept {new} new, total kept {len(seen)}", flush=True)
            if len(items) < 100:
                break
            page += 1
            time.sleep(6.5)  # stay under 10 search/min
        time.sleep(6.5)

    # Write JSONL sorted by created_at
    recs = sorted(seen.values(), key=lambda x: (x["created_at"] or "", x["repo"], x["number"]))
    with open(OUT, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\nDONE: {len(recs)} historical bugs -> {OUT}")
    # summary
    from collections import Counter
    byrepo = Counter(r["repo"] for r in recs)
    dated = sum(1 for r in recs if r["created_at"])
    versioned = sum(1 for r in recs if r["affected_version"])
    print(f"  by repo: {dict(byrepo)}")
    print(f"  with created_at: {dated}/{len(recs)}")
    print(f"  with extracted version: {versioned}/{len(recs)}")


if __name__ == "__main__":
    main()
