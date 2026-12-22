"""Data acquisition: web search, page fetch, Wikipedia, news RSS, local files.
Every network result is cached in data/raw/ by key hash, so a run can replay with no internet."""
from __future__ import annotations

import hashlib
import json
import re
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from urllib.parse import parse_qs, quote, quote_plus, unquote, urlparse

import httpx
import pandas as pd
from bs4 import BeautifulSoup

from . import config
from .models import RawDocument, Source

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/131.0 Safari/537.36")
_http = httpx.Client(headers={"User-Agent": UA, "Accept-Language": "en-IN,en;q=0.9"},
                     follow_redirects=True, timeout=20)
# Wikimedia rejects browser-like agents from scripts and rate-limits api.php; the REST endpoints are reliable.
_wiki = httpx.Client(headers={"User-Agent": "fs-engine/0.1 (data research prototype; python-httpx)"},
                     follow_redirects=True, timeout=20)
WIKI = "https://en.wikipedia.org/w/rest.php/v1"


# ---------- cache ----------
def _key(k: str) -> Path:
    return config.RAW / (hashlib.sha1(k.encode()).hexdigest()[:20] + ".json")


def cache_get(k: str) -> dict | None:
    p = _key(k)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def cache_put(k: str, value: dict) -> dict:
    _key(k).write_text(json.dumps(value, ensure_ascii=False, default=str), encoding="utf-8")
    return value


def _cached(k: str, producer) -> dict:
    hit = cache_get(k)
    if hit is not None:
        return hit
    if config.OFFLINE:
        raise ConnectionError(f"offline and not cached: {k}")
    value = producer()
    if value.get("text") == "" or value.get("results") == [] or value.get("items") == []:
        return value  # failures are not cached, so the next attempt retries
    return cache_put(k, value)


# ---------- html → text ----------
def html_to_text(html: str) -> tuple[str, str]:
    soup = BeautifulSoup(html, "html.parser")
    title = (soup.title.string or "").strip() if soup.title else ""
    for t in soup(["script", "style", "noscript", "nav", "footer", "header", "form", "svg", "aside"]):
        t.decompose()
    main = soup.find("article") or soup.find("main") or soup.body or soup
    text = re.sub(r"\n\s*\n+", "\n\n", main.get_text("\n", strip=True))
    return title, text


def _pdf_bytes_to_text(data: bytes) -> str:
    import fitz  # PyMuPDF
    with fitz.open(stream=data, filetype="pdf") as d:
        return "\n".join(p.get_text() for p in d)


def _playwright_html(url: str) -> str:
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True)
        pg = b.new_page(user_agent=UA)
        pg.goto(url, wait_until="domcontentloaded", timeout=20000)
        pg.wait_for_timeout(1500)
        html = pg.content()
        b.close()
    return html


# ---------- public API ----------
def fetch(url: str, run_id: str = "") -> tuple[Source, RawDocument]:
    """URL → (Source, RawDocument). httpx first, Playwright if the page is JS-rendered or blocked."""
    def produce():
        title, text = "", ""
        try:
            r = _http.get(url)
            ctype = r.headers.get("content-type", "")
            if "pdf" in ctype or url.lower().endswith(".pdf"):
                text = _pdf_bytes_to_text(r.content)
            elif r.status_code < 400:
                title, text = html_to_text(r.text)
        except httpx.HTTPError:
            pass
        if len(text) < 400:  # empty, blocked or JS app → real browser, kept only if it found more
            try:
                t2, x2 = html_to_text(_playwright_html(url))
                if len(x2) > len(text):
                    title, text = t2 or title, x2
            except Exception:
                pass
        return {"url": url, "title": title, "text": text, "fetched_at": datetime.now().isoformat()}

    d = _cached("fetch:" + url, produce)
    src = Source(run_id=run_id, kind="web", uri=url, title=d["title"][:300])
    doc = RawDocument(source_id=src.id, text=d["text"], content_hash=hashlib.sha1(d["text"].encode()).hexdigest()[:16],
                      path=str(_key("fetch:" + url)))
    return src, doc


def search(query: str, n: int = 8) -> list[dict]:
    """Keyless web search (DuckDuckGo HTML). Returns [{title, url, snippet}]."""
    def produce():
        r = _http.post("https://html.duckduckgo.com/html/", data={"q": query})
        soup = BeautifulSoup(r.text, "html.parser")
        out = []
        for res in soup.select(".result"):
            a = res.select_one("a.result__a")
            if not a:
                continue
            href = a.get("href", "")
            if "uddg=" in href:  # DDG redirect wrapper
                href = unquote(parse_qs(urlparse(href).query).get("uddg", [href])[0])
            if "duckduckgo.com/y.js" in href:  # ads
                continue
            sn = res.select_one(".result__snippet")
            out.append({"title": a.get_text(strip=True), "url": href, "snippet": sn.get_text(" ", strip=True) if sn else ""})
        return {"query": query, "results": out}

    res = _cached("search:" + query, produce)["results"]
    if not res:  # DDG blocked → Wikipedia search as fallback
        res = [{"title": t, "url": f"https://en.wikipedia.org/wiki/{quote_plus(t.replace(' ', '_'))}", "snippet": ""}
               for t in wiki_search(query)]
    return res[:n]


def wiki_search(query: str, n: int = 5) -> list[str]:
    def produce():
        r = _wiki.get(f"{WIKI}/search/page", params={"q": query, "limit": n})
        r.raise_for_status()
        return r.json()
    return [h["title"] for h in _cached("wikisearch:" + query, produce).get("pages", [])]


def wikipedia(title: str, run_id: str = "") -> tuple[Source, RawDocument]:
    """Full plain-text article (falls back to the best search hit)."""
    def page(t):
        r = _wiki.get(f"{WIKI}/page/{quote(t.replace(' ', '_'), safe='')}/html")
        if r.status_code == 404:
            return None
        r.raise_for_status()
        name, text = html_to_text(r.text)
        return {"title": t, "text": text}

    def produce():
        hit = page(title)
        if hit is None:
            best = wiki_search(title, 1)
            hit = page(best[0]) if best else None
        return hit or {"title": title, "text": ""}

    d = _cached("wiki:" + title, produce)
    src = Source(run_id=run_id, kind="api", uri=f"https://en.wikipedia.org/wiki/{d['title'].replace(' ', '_')}",
                 title=d["title"], reliability=0.8)
    return src, RawDocument(source_id=src.id, text=d["text"], path=str(_key("wiki:" + title)))


def news(query: str, n: int = 15, region: str = "IN") -> list[dict]:
    """Google News RSS, no key. Returns [{title, url, published, publisher}]."""
    def produce():
        url = f"https://news.google.com/rss/search?q={quote_plus(query)}&hl=en-{region}&gl={region}&ceid={region}:en"
        root = ET.fromstring(_http.get(url).content)
        items = []
        for it in root.iter("item"):
            items.append({"title": it.findtext("title", ""), "url": it.findtext("link", ""),
                          "published": it.findtext("pubDate", ""), "publisher": it.findtext("source", "")})
        return {"query": query, "items": items}

    return _cached("news:" + query, produce)["items"][:n]


def news_doc(query: str, run_id: str = "", n: int = 15) -> tuple[Source, RawDocument]:
    items = news(query, n)
    text = "\n".join(f"- [{i['published']}] {i['title']} ({i['publisher']})" for i in items)
    src = Source(run_id=run_id, kind="rss", uri=f"news:{query}", title=f"News: {query}", reliability=0.6)
    return src, RawDocument(source_id=src.id, text=text)


def read_table(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    ext = p.suffix.lower()
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(p)
    if ext == ".json":
        return pd.read_json(p)
    if ext == ".parquet":
        return pd.read_parquet(p)
    # CSV with unknown delimiter/encoding
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(p, sep=None, engine="python", encoding=enc, dtype=str, keep_default_na=False)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"cannot read {p}")


def read_text_file(path: str | Path, run_id: str = "") -> tuple[Source, RawDocument]:
    p = Path(path)
    if p.suffix.lower() == ".pdf":
        text = _pdf_bytes_to_text(p.read_bytes())
    elif p.suffix.lower() in (".html", ".htm"):
        text = html_to_text(p.read_text(encoding="utf-8", errors="ignore"))[1]
    else:
        text = p.read_text(encoding="utf-8", errors="ignore")
    src = Source(run_id=run_id, kind="file", uri=str(p), title=p.name, reliability=0.9)
    return src, RawDocument(source_id=src.id, text=text, path=str(p))


TABLE_EXT = {".csv", ".tsv", ".xlsx", ".xls", ".json", ".parquet"}
