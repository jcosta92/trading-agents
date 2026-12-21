"""Point-in-time stock universe for the Qullamaggie breakout bots: the S&P 500, S&P MidCap 400 and
S&P SmallCap 600 members (S&P 1500) as listed on Wikipedia on 12 Oct 2026 17:00 UTC, the start of
the test -- not today's lists, which would include stocks added to the indexes because they rose
during the test (a momentum strategy would then be fed future winners).

Uses each page's last revision before the start (MediaWiki API). Run once, by the workflow that
added it; the result is config/qullamaggie_universe.json.

    python scripts/build_qm_universe.py
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pandas as pd
import requests

AT = "2026-10-12T17:00:00Z"
PAGES = {"sp500": "List of S&P 500 companies", "sp400": "List of S&P 400 companies", "sp600": "List of S&P 600 companies"}
API = "https://en.wikipedia.org/w/api.php"
UA = {"User-Agent": "trading-agents research bot (https://github.com/jcosta92/trading-agents)"}
OUT = Path(__file__).resolve().parents[1] / "config" / "qullamaggie_universe.json"


def revision(title: str) -> dict:
    r = requests.get(API, params={"action": "query", "prop": "revisions", "titles": title, "rvlimit": 1,
                                  "rvstart": AT, "rvdir": "older", "rvprop": "ids|timestamp", "format": "json",
                                  "formatversion": 2}, headers=UA, timeout=60)
    r.raise_for_status()
    rev = r.json()["query"]["pages"][0]["revisions"][0]
    return {"revid": rev["revid"], "timestamp": rev["timestamp"]}


def members(revid: int) -> list[str]:
    r = requests.get("https://en.wikipedia.org/w/index.php", params={"oldid": revid}, headers=UA, timeout=60)
    r.raise_for_status()
    for t in pd.read_html(io.StringIO(r.text)):
        cols = [c for c in t.columns if isinstance(c, str) and ("symbol" in c.lower() or "ticker" in c.lower())]
        if cols and len(t) > 100:
            syms = t[cols[0]].astype(str).str.strip().str.replace(".", "-", regex=False)   # BRK.B -> BRK-B (Yahoo)
            return sorted({s for s in syms if s and s != "nan"})
    raise RuntimeError(f"no constituents table in revision {revid}")


def main() -> None:
    out = {"as_of": AT, "source": "Wikipedia constituent lists, last revision before the test start", "lists": {}}
    tickers: set[str] = set()
    for key, title in PAGES.items():
        rev = revision(title)
        syms = members(rev["revid"])
        print(key, rev, len(syms))
        if not 300 <= len(syms) <= 700:
            sys.exit(f"{key}: {len(syms)} members, not a plausible index list")
        out["lists"][key] = {"page": title, **rev, "count": len(syms)}
        tickers |= set(syms)
    out["tickers"] = sorted(tickers)
    out["count"] = len(tickers)
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print("written", OUT, len(tickers))


if __name__ == "__main__":
    main()
