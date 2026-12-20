"""Parallel multi-source research pipeline: resolution URLs, prediction markets, quant anchors, AskNews, and online LLMs."""

from __future__ import annotations

import asyncio
import csv
import io
import logging
import math
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import urlparse

import httpx
import numpy as np
from bs4 import BeautifulSoup
from forecasting_tools import (
    AskNewsSearcher,
    GeneralLlm,
    MetaculusQuestion,
    NumericQuestion,
)

from nebula_forecaster.config import BotConfig, has_asknews_credentials
from nebula_forecaster.prompts import build_research_prompt

logger = logging.getLogger(__name__)

# Sent to the pages and news feeds the bot reads. It names no person, account or
# repository: outside sites have no need to know who runs the bot.
SOURCE_USER_AGENT = "forecast-research-bot/0.2"

URL_REGEX = re.compile(r"https?://[^\s\)\]>\"'`]+")
FRED_REGEX = re.compile(r"fred\.stlouisfed\.org/series/([A-Za-z0-9_\-]+)", flags=re.I)

STOPWORDS = {
    "will", "what", "when", "where", "which", "whose", "whom", "this", "that", "these",
    "those", "with", "from", "into", "onto", "over", "under", "about", "after", "before",
    "between", "during", "through", "above", "below", "than", "then", "there", "their",
    "they", "them", "have", "has", "had", "been", "being", "were", "does", "did", "done",
    "would", "could", "should", "might", "must", "shall", "more", "most", "less", "least",
    "many", "much", "some", "such", "only", "same", "other", "another", "each", "every",
    "both", "either", "neither", "question", "resolve", "resolves", "resolution", "criteria",
    "date", "year", "years", "month", "months", "week", "weeks", "day", "days", "time",
    "2024", "2025", "2026", "2027", "2028", "january", "february", "march", "april",
    "june", "july", "august", "september", "october", "november", "december",
    "percent", "number", "total", "average", "price", "value", "rate", "close", "end",
    "new", "old", "top", "first", "second", "third", "next", "last", "high", "low",
    "per", "get", "one", "two", "three", "four", "five", "make", "made", "take", "win",
}

# Recognizable financial series -> Yahoo Finance symbols (only used as research anchors)
FINANCE_SERIES_PATTERNS: tuple[tuple[str, str, str], ...] = (
    (r"\b(s&p\s*500|spx|sp500)\b", "^GSPC", "S&P 500 Index"),
    (r"\b(nasdaq(?:\s+composite)?|ixic)\b", "^IXIC", "NASDAQ Composite"),
    (r"\b(nasdaq[\-\s]*100|ndx)\b", "^NDX", "NASDAQ-100 Index"),
    (r"\b(dow\s+jones|djia)\b", "^DJI", "Dow Jones Industrial Average"),
    (r"\b(russell\s*2000|rut)\b", "^RUT", "Russell 2000"),
    (r"\b(vix|volatility\s+index)\b", "^VIX", "CBOE VIX"),
    (r"\b(10[\-\s]*year\s+(?:us\s+)?treasury|us\s*10y)\b", "^TNX", "US 10Y Treasury Yield (x10)"),
    (r"\b(gold\s+futures|gold\s+price|xau)\b", "GC=F", "Gold Futures (USD/oz)"),
    (r"\b(silver\s+futures|silver\s+price|xag)\b", "SI=F", "Silver Futures (USD/oz)"),
    (r"\b(wti|crude\s+oil)\b", "CL=F", "WTI Crude Oil Futures"),
    (r"\b(brent\s+crude|brent\s+oil)\b", "BZ=F", "Brent Crude Oil Futures"),
    (r"\b(bitcoin|btc)\b", "BTC-USD", "Bitcoin (BTC-USD)"),
    (r"\b(ethereum|eth)\b", "ETH-USD", "Ethereum (ETH-USD)"),
    (r"\b(solana|sol/usd|sol-usd)\b", "SOL-USD", "Solana (SOL-USD)"),
    (r"\b(eur/usd|eurusd|euro\s+to\s+dollar)\b", "EURUSD=X", "EUR/USD"),
    (r"\b(usd/jpy|usdjpy|dollar\s+to\s+yen)\b", "JPY=X", "USD/JPY"),
    (r"\b(nvidia|nvda)\b", "NVDA", "NVIDIA Corp (NVDA)"),
    (r"\b(microsoft|msft)\b", "MSFT", "Microsoft Corp (MSFT)"),
    (r"\b(apple|aapl)\b", "AAPL", "Apple Inc (AAPL)"),
    (r"\b(alphabet|google\s+stock|googl?)\b", "GOOGL", "Alphabet Inc (GOOGL)"),
    (r"\b(amazon|amzn)\b", "AMZN", "Amazon.com Inc (AMZN)"),
    (r"\b(meta\s+platforms|meta\s+stock)\b", "META", "Meta Platforms (META)"),
    (r"\b(tesla|tsla)\b", "TSLA", "Tesla Inc (TSLA)"),
)

FRED_KEYWORD_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"high\s+yield\s+option[\-\s]*adjusted\s+spread|ice\s+bofa\s+us\s+high\s+yield", "BAMLH0A0HYM2"),
    (r"effective\s+federal\s+funds\s+rate", "DFF"),
)

SKIP_HOSTS = {
    "metaculus.com",
    "www.metaculus.com",
    "x.com",
    "twitter.com",
    "instagram.com",
    "facebook.com",
    "tiktok.com",
    "youtube.com",
    "youtu.be",
}


@dataclass(frozen=True)
class MarketMatch:
    platform: str
    title: str
    probability_summary: str
    volume: float
    overlap_score: float
    url: str


def extract_keywords(text: str, max_terms: int = 12) -> list[str]:
    """Extract informative lowercase tokens for search and congruence matching."""
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-\.]*", text)
    seen: set[str] = set()
    kept: list[str] = []
    for raw in tokens:
        t = raw.strip("'.-").lower()
        if len(t) < 3 or t in STOPWORDS or t.isdigit():
            continue
        if t not in seen:
            seen.add(t)
            kept.append(t)
        if len(kept) >= max_terms:
            break
    return kept


def compute_overlap_score(query_tokens: set[str], candidate_text: str) -> float:
    """Compute directional token recall + Jaccard blend for prediction-market congruence."""
    if not query_tokens:
        return 0.0
    cand_tokens = set(extract_keywords(candidate_text, max_terms=40))
    if not cand_tokens:
        return 0.0
    shared = query_tokens & cand_tokens
    if len(shared) < 2:
        return 0.0
    recall = len(shared) / len(query_tokens)
    jaccard = len(shared) / len(query_tokens | cand_tokens)
    return 0.65 * recall + 0.35 * jaccard


def extract_resolution_urls(question: MetaculusQuestion, max_urls: int = 3) -> list[str]:
    """Extract non-Metaculus candidate URLs from resolution criteria and fine print."""
    combined = "\n".join(
        filter(
            None,
            [
                question.resolution_criteria or "",
                question.fine_print or "",
                question.background_info or "",
            ],
        )
    )
    urls: list[str] = []
    seen: set[str] = set()
    for match in URL_REGEX.findall(combined):
        cleaned = match.rstrip(".,;:!?")
        parsed = urlparse(cleaned)
        host = (parsed.hostname or "").lower()
        if not host or host in SKIP_HOSTS:
            continue
        if any(cleaned.lower().endswith(ext) for ext in (".pdf", ".png", ".jpg", ".jpeg", ".zip")):
            continue
        if cleaned not in seen:
            seen.add(cleaned)
            urls.append(cleaned)
        if len(urls) >= max_urls:
            break
    return urls


async def fetch_resolution_urls(
    question: MetaculusQuestion,
    max_urls: int = 2,
    max_chars_per_url: int = 2200,
) -> str:
    """Fetch primary resolution source pages cleanly and return bounded plain text."""
    urls = extract_resolution_urls(question, max_urls=max_urls)
    if not urls:
        return ""

    headers = {"User-Agent": SOURCE_USER_AGENT}
    sections: list[str] = []
    async with httpx.AsyncClient(timeout=8.0, follow_redirects=True, headers=headers) as client:
        for url in urls:
            try:
                resp = await client.get(url)
                if resp.status_code != 200:
                    continue
                ctype = resp.headers.get("content-type", "").lower()
                if "html" in ctype:
                    soup = BeautifulSoup(resp.text[:250_000], "html.parser")
                    for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
                        tag.decompose()
                    text = re.sub(r"\s+", " ", soup.get_text(" ", strip=True)).strip()
                elif "text" in ctype or "json" in ctype or "csv" in ctype:
                    text = resp.text[:max_chars_per_url]
                else:
                    continue
                if text:
                    sections.append(f"[Resolution Source: {url}]\n{text[:max_chars_per_url]}")
            except Exception as exc:
                logger.debug("Resolution URL fetch failed for %s: %s", url, exc)
    return "\n\n".join(sections)


async def _query_polymarket(
    client: httpx.AsyncClient, query: str, q_tokens: set[str]
) -> list[MarketMatch]:
    matches: list[MarketMatch] = []
    try:
        resp = await client.get(
            "https://gamma-api.polymarket.com/public-search",
            params={"q": query, "limit_per_type": 6},
        )
        if resp.status_code != 200:
            return []
        payload = resp.json()
        events = payload.get("events") or []
        for ev in events:
            for m in ev.get("markets") or []:
                if m.get("closed"):
                    continue
                title = m.get("question") or ev.get("title") or ""
                score = compute_overlap_score(q_tokens, title)
                if score < 0.42:
                    continue
                vol = float(m.get("volumeNum") or m.get("volume") or 0.0)
                if vol < 500:
                    continue
                outcomes = m.get("outcomes")
                prices = m.get("outcomePrices")
                prob_str = ""
                if isinstance(outcomes, str) and isinstance(prices, str):
                    try:
                        import json

                        o_list = json.loads(outcomes)
                        p_list = [float(x) for x in json.loads(prices)]
                        prob_str = ", ".join(
                            f"{o}: {p*100:.1f}%" for o, p in zip(o_list[:4], p_list[:4])
                        )
                    except Exception:
                        prob_str = str(prices)[:120]
                if not prob_str:
                    continue
                slug = ev.get("slug") or m.get("slug") or ""
                matches.append(
                    MarketMatch(
                        platform="Polymarket",
                        title=title,
                        probability_summary=prob_str,
                        volume=vol,
                        overlap_score=score,
                        url=f"https://polymarket.com/event/{slug}" if slug else "https://polymarket.com",
                    )
                )
    except Exception as exc:
        logger.debug("Polymarket query failed: %s", exc)
    return matches


async def _query_manifold(
    client: httpx.AsyncClient, query: str, q_tokens: set[str]
) -> list[MarketMatch]:
    matches: list[MarketMatch] = []
    try:
        resp = await client.get(
            "https://api.manifold.markets/v0/search-markets",
            params={"term": query, "filter": "open", "sort": "liquidity", "limit": 8},
        )
        if resp.status_code != 200:
            return []
        for m in resp.json():
            title = m.get("question") or ""
            score = compute_overlap_score(q_tokens, title)
            if score < 0.32:
                continue
            prob = m.get("probability")
            if prob is None:
                continue
            vol = float(m.get("volume") or 0.0)
            if vol < 200:
                continue
            matches.append(
                MarketMatch(
                    platform="Manifold",
                    title=title,
                    probability_summary=f"Yes: {float(prob)*100:.1f}%",
                    volume=vol,
                    overlap_score=score,
                    url=m.get("url") or "https://manifold.markets",
                )
            )
    except Exception as exc:
        logger.debug("Manifold query failed: %s", exc)
    return matches


async def _query_kalshi(
    client: httpx.AsyncClient, q_tokens: set[str]
) -> list[MarketMatch]:
    matches: list[MarketMatch] = []
    try:
        resp = await client.get(
            "https://api.elections.kalshi.com/trade-api/v2/events",
            params={"status": "open", "with_nested_markets": "true", "limit": 40},
        )
        if resp.status_code != 200:
            return []
        for ev in resp.json().get("events") or []:
            ev_title = ev.get("title") or ""
            for m in ev.get("markets") or []:
                m_title = m.get("title") or ev_title
                score = compute_overlap_score(q_tokens, f"{ev_title} {m_title}")
                if score < 0.34:
                    continue
                yes_bid = m.get("yes_bid")
                yes_ask = m.get("yes_ask")
                last_p = m.get("last_price")
                if yes_bid is not None and yes_ask is not None and (yes_bid + yes_ask) > 0:
                    mid = (float(yes_bid) + float(yes_ask)) / 2.0
                elif last_p is not None:
                    mid = float(last_p)
                else:
                    continue
                matches.append(
                    MarketMatch(
                        platform="Kalshi",
                        title=m_title,
                        probability_summary=f"Yes: {mid:.1f}%",
                        volume=float(m.get("volume") or 0.0),
                        overlap_score=score,
                        url=f"https://kalshi.com/markets/{m.get('ticker', '')}",
                    )
                )
    except Exception as exc:
        logger.debug("Kalshi query skipped/failed: %s", exc)
    return matches


async def fetch_prediction_markets(question: MetaculusQuestion, max_matches: int = 5) -> str:
    """Fetch congruent external prediction-market prices from public APIs."""
    keywords = extract_keywords(question.question_text, max_terms=6)
    if len(keywords) < 2:
        return ""
    query = " ".join(keywords[:5])
    q_tokens = set(extract_keywords(question.question_text, max_terms=14))

    async with httpx.AsyncClient(timeout=6.5, follow_redirects=True) as client:
        results = await asyncio.gather(
            _query_polymarket(client, query, q_tokens),
            _query_manifold(client, query, q_tokens),
            _query_kalshi(client, q_tokens),
            return_exceptions=True,
        )

    all_matches: list[MarketMatch] = []
    for res in results:
        if isinstance(res, list):
            all_matches.extend(res)

    if not all_matches:
        return ""

    all_matches.sort(key=lambda m: (m.overlap_score, math.log1p(max(0.0, m.volume))), reverse=True)
    top = all_matches[:max_matches]
    lines = [
        "[External Prediction Market Evidence — verify exact resolution date/wording match before weighting]:"
    ]
    for m in top:
        lines.append(
            f"- {m.platform} (overlap={m.overlap_score:.2f}, vol={m.volume:,.0f}): "
            f"{m.title} -> {m.probability_summary} ({m.url})"
        )
    return "\n".join(lines)


def compute_random_walk_quantiles(
    closes: list[float],
    horizon_days: int,
    trading_days_per_year: float = 252.0,
) -> dict[str, float] | None:
    """Compute empirical log-return volatility and horizon-scaled percentiles for numeric anchors."""
    clean = [float(x) for x in closes if x is not None and math.isfinite(x) and x > 0]
    if len(clean) < 15:
        return None
    arr = np.array(clean, dtype=float)
    log_rets = np.diff(np.log(arr))
    daily_vol = float(np.std(log_rets, ddof=1))
    if not math.isfinite(daily_vol) or daily_vol <= 0:
        return None

    # Convert calendar days to approximate trading steps
    steps = max(1.0, horizon_days * (trading_days_per_year / 365.0))
    sigma_h = daily_vol * math.sqrt(steps)
    last_val = float(arr[-1])
    # Slightly fatter tails (1.15x sigma) to reflect empirical fat-tailed financial returns
    eff_sigma = sigma_h * 1.15
    z_map = {
        "p10": -1.2816,
        "p20": -0.8416,
        "p40": -0.2533,
        "p50": 0.0,
        "p60": 0.2533,
        "p80": 0.8416,
        "p90": 1.2816,
    }
    out: dict[str, float] = {
        "latest": last_val,
        "daily_vol_pct": daily_vol * 100.0,
        "horizon_vol_pct": eff_sigma * 100.0,
    }
    for k, z in z_map.items():
        out[k] = last_val * math.exp(z * eff_sigma)
    return out


async def _fetch_fred_series(client: httpx.AsyncClient, series_id: str) -> str:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    try:
        resp = await client.get(url)
        if resp.status_code != 200 or "DATE" not in resp.text[:80].upper():
            return ""
        rows: list[tuple[str, float]] = []
        reader = csv.reader(io.StringIO(resp.text))
        next(reader, None)
        for row in reader:
            if len(row) >= 2 and row[1] not in ("", "."):
                try:
                    rows.append((row[0], float(row[1])))
                except ValueError:
                    continue
        if not rows:
            return ""
        recent = rows[-12:]
        vals = [v for _, v in rows[-60:]]
        latest_date, latest_val = rows[-1]
        diffs = np.diff(np.array(vals[-24:], dtype=float)) if len(vals) >= 4 else np.array([])
        step_std = float(np.std(diffs, ddof=1)) if len(diffs) >= 3 else 0.0
        tail_str = ", ".join(f"{d}: {v:.4g}" for d, v in recent[-6:])
        return (
            f"[FRED Series {series_id} Anchor]\n"
            f"Latest observation: {latest_val:.6g} on {latest_date} | "
            f"Recent step std: {step_std:.4g}\n"
            f"Last 6 observations: {tail_str}"
        )
    except Exception as exc:
        logger.debug("FRED fetch failed for %s: %s", series_id, exc)
        return ""


async def _fetch_yahoo_anchor(
    client: httpx.AsyncClient, symbol: str, label: str, horizon_days: int
) -> str:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    try:
        resp = await client.get(
            url,
            params={"range": "6mo", "interval": "1d"},
            headers={"User-Agent": "Mozilla/5.0"},
        )
        if resp.status_code != 200:
            return ""
        data = resp.json()
        res = (data.get("chart", {}).get("result") or [None])[0]
        if not res:
            return ""
        closes = ((res.get("indicators", {}).get("quote") or [{}])[0]).get("close") or []
        is_crypto = symbol.endswith("-USD")
        stats = compute_random_walk_quantiles(
            closes,
            horizon_days=horizon_days,
            trading_days_per_year=365.0 if is_crypto else 252.0,
        )
        if not stats:
            return ""
        return (
            f"[Quantitative Volatility Anchor — {label} ({symbol})]\n"
            f"Latest close: {stats['latest']:.4g} | Daily vol: {stats['daily_vol_pct']:.2f}% | "
            f"Fat-tailed {horizon_days}d horizon vol: {stats['horizon_vol_pct']:.2f}%\n"
            f"Zero-drift empirical quantile benchmark ({horizon_days}d): "
            f"P10={stats['p10']:.4g}, P20={stats['p20']:.4g}, P40={stats['p40']:.4g}, "
            f"P50={stats['p50']:.4g}, P60={stats['p60']:.4g}, P80={stats['p80']:.4g}, P90={stats['p90']:.4g}"
        )
    except Exception as exc:
        logger.debug("Yahoo Finance fetch failed for %s: %s", symbol, exc)
        return ""


async def fetch_quant_anchor(question: MetaculusQuestion) -> str:
    """Provide empirical financial/FRED volatility benchmarks for numeric/market questions."""
    combined = f"{question.question_text}\n{question.resolution_criteria or ''}\n{question.fine_print or ''}"
    horizon_days = 14
    res_time = getattr(question, "scheduled_resolution_time", None) or getattr(
        question, "close_time", None
    )
    if isinstance(res_time, datetime):
        now = datetime.now(UTC)
        target = res_time if res_time.tzinfo else res_time.replace(tzinfo=UTC)
        horizon_days = max(1, min(365, int((target - now).total_seconds() / 86400.0) + 1))

    anchors: list[str] = []
    async with httpx.AsyncClient(timeout=8.0, follow_redirects=True) as client:
        fred_ids = list(dict.fromkeys(FRED_REGEX.findall(combined)))
        for pattern, fid in FRED_KEYWORD_PATTERNS:
            if fid not in fred_ids and re.search(pattern, combined, flags=re.I):
                fred_ids.append(fid)
        for fid in fred_ids[:2]:
            block = await _fetch_fred_series(client, fid)
            if block:
                anchors.append(block)

        if isinstance(question, NumericQuestion) or any(
            word in combined.lower()
            for word in ("price", "close", "yield", "futures", "index", "stock", "return")
        ):
            for pattern, symbol, label in FINANCE_SERIES_PATTERNS:
                if re.search(pattern, combined, flags=re.I):
                    block = await _fetch_yahoo_anchor(client, symbol, label, horizon_days)
                    if block:
                        anchors.append(block)
                    if len(anchors) >= 2:
                        break

    return "\n\n".join(anchors)


_NEWS_QUERY_SKIP = {"the", "its", "this", "that", "than", "any", "and", "for", "from", "with", "between"}


async def fetch_news_headlines(
    question: MetaculusQuestion,
    max_items: int = 12,
    max_age_days: int = 120,
) -> str:
    """Free second search route: dated Google News RSS headlines for the question keywords.

    Raw retrieval (titles, outlets, dates) goes straight to the forecasters so they are
    not limited to one LLM's summary. Returns "" on any failure; never raises.
    """
    terms = [
        t for t in extract_keywords(question.question_text, max_terms=10)
        if t not in _NEWS_QUERY_SKIP
    ][:7]
    if len(terms) < 2:
        return ""
    query = " ".join(terms)
    url = "https://news.google.com/rss/search"
    params = {"q": f"{query} when:{max_age_days}d", "hl": "en-US", "gl": "US", "ceid": "US:en"}
    headers = {"User-Agent": SOURCE_USER_AGENT}
    try:
        async with httpx.AsyncClient(timeout=10.0, follow_redirects=True, headers=headers) as client:
            resp = await client.get(url, params=params)
        if resp.status_code != 200:
            return ""
        soup = BeautifulSoup(resp.text[:400_000], "html.parser")
        rows: list[tuple[datetime, str]] = []
        for item in soup.find_all("item"):
            title = (item.title.get_text(" ", strip=True) if item.title else "").strip()
            if not title:
                continue
            pub_raw = item.pubdate.get_text(strip=True) if item.pubdate else ""
            try:
                pub = parsedate_to_datetime(pub_raw).astimezone(UTC)
            except (TypeError, ValueError):
                pub = datetime(1970, 1, 1, tzinfo=UTC)
            source = item.source.get_text(" ", strip=True) if item.source else ""
            if source and title.endswith(f" - {source}"):
                title = title[: -len(f" - {source}")]
            outlet = f"{source} | " if source else ""
            rows.append((pub, f"- {pub:%Y-%m-%d} | {outlet}{title}"))
        if not rows:
            return ""
        rows.sort(key=lambda r: r[0], reverse=True)
        lines = [line for _, line in rows[:max_items]]
        return f"[News headlines, query: {query}]\n" + "\n".join(lines)
    except Exception as exc:
        logger.debug("News RSS fetch failed: %s", exc)
        return ""


LOCAL_CONTEXT_BUDGETS: dict[str, int] = {
    "quant": 1500,
    "markets": 1500,
    "resolution": 2500,
    "news": 2000,
    "asknews": 4000,
}

# Share of the raw-evidence budget per source (raw text shown to forecasters directly).
RAW_EVIDENCE_SHARES: dict[str, float] = {
    "asknews": 0.45,
    "news": 0.30,
    "resolution": 0.25,
}

# No single source may stall a run: AskNews in particular is rate-limited on the free tier.
SOURCE_TIMEOUT_SECONDS = 40.0


async def _bounded(coro: Any, timeout: float = SOURCE_TIMEOUT_SECONDS) -> Any:
    return await asyncio.wait_for(coro, timeout=timeout)


async def _invoke_researcher(
    name: str, llm: GeneralLlm | None, prompt: str, timeout: float = 170.0
) -> str:
    if llm is None:
        return ""
    try:
        out = await asyncio.wait_for(llm.invoke(prompt), timeout=timeout)
        return out.strip() if isinstance(out, str) else ""
    except Exception as exc:
        logger.warning("Researcher %s failed: %s", name, exc)
        return ""


_MD_HEADING = re.compile(r"^[ \t]{0,3}#{1,6}[ \t]+(.+?)[ \t#]*$", re.MULTILINE)


def flatten_headings(text: str) -> str:
    """Turn markdown headings inside model or web text into bold lines.

    ForecastBot rebuilds the report's heading tree and logs an error (dropping the
    formatted explanation) when nested text contains headings above our section level.
    """
    return _MD_HEADING.sub(lambda m: f"**{m.group(1).strip()}**", text or "")


def build_raw_evidence(local_results: dict[str, str], max_chars: int) -> str:
    """Capped raw snippets (AskNews, news headlines, resolution page) for the forecasters."""
    if max_chars <= 0:
        return ""
    labels = {
        "asknews": "AskNews articles",
        "news": "News headlines (Google News RSS)",
        "resolution": "Resolution source page",
    }
    present = [k for k in RAW_EVIDENCE_SHARES if local_results.get(k)]
    if not present:
        return ""
    share_total = sum(RAW_EVIDENCE_SHARES[k] for k in present)
    blocks: list[str] = []
    for k in present:
        budget = int(max_chars * RAW_EVIDENCE_SHARES[k] / share_total)
        text = flatten_headings(local_results[k])
        if len(text) > budget:
            text = text[:budget] + " ...[cut]"
        blocks.append(f"#### {labels[k]}\n{text}")
    return "\n\n".join(blocks)


async def run_research_pipeline(
    question: MetaculusQuestion,
    config: BotConfig,
    researcher_llm: GeneralLlm,
    fallback_researcher_llm: GeneralLlm | None = None,
    fast_path: bool = False,
    second_researcher_llm: GeneralLlm | None = None,
) -> str:
    """Execute bounded multi-source research with strict fault isolation and token capping.

    Two independent search routes run in parallel (the primary :online researcher and a
    second search model), plus free raw sources. Any source may fail or time out; the
    forecast still runs with whatever came back.
    """
    tasks: dict[str, Any] = {}
    if config.enable_resolution_fetch:
        tasks["resolution"] = fetch_resolution_urls(question)
    if config.enable_prediction_markets and not fast_path:
        tasks["markets"] = fetch_prediction_markets(question)
    if config.enable_quant_anchor:
        tasks["quant"] = fetch_quant_anchor(question)
    if config.enable_news_rss:
        tasks["news"] = fetch_news_headlines(question)
    if config.enable_asknews and has_asknews_credentials() and not fast_path:
        tasks["asknews"] = AskNewsSearcher().get_formatted_news_async(question.question_text)

    local_results: dict[str, str] = {}
    if tasks:
        keys = list(tasks.keys())
        raw = await asyncio.gather(*(_bounded(t) for t in tasks.values()), return_exceptions=True)
        for k, res in zip(keys, raw):
            if isinstance(res, str) and res.strip():
                local_results[k] = res.strip()
            elif isinstance(res, BaseException):
                logger.warning("Research source %s failed: %s", k, type(res).__name__ if isinstance(res, TimeoutError) else res)

    # Per-source budgets: a long resolution page used to fill the whole shared 6500-char
    # window, so AskNews (listed last) was silently cut off before the researcher saw it.
    local_sections = [
        local_results[k][:LOCAL_CONTEXT_BUDGETS[k]]
        for k in ("quant", "markets", "resolution", "news", "asknews")
        if k in local_results
    ]
    local_context = "\n\n".join(local_sections)
    logger.info(
        "Research sources for post %s: %s",
        question.id_of_post,
        ", ".join(f"{k}={len(v)}ch" for k, v in local_results.items()) or "none",
    )

    prompt = build_research_prompt(question, local_context)
    use_second = second_researcher_llm is not None and not fast_path
    online_synthesis, second_synthesis = await asyncio.gather(
        _invoke_researcher("primary", researcher_llm, prompt),
        _invoke_researcher("second", second_researcher_llm if use_second else None, prompt),
    )
    if not online_synthesis and fallback_researcher_llm is not None:
        logger.warning("Primary online researcher returned nothing; trying fallback.")
        online_synthesis = await _invoke_researcher("fallback", fallback_researcher_llm, prompt)

    online_synthesis = flatten_headings(online_synthesis)
    second_synthesis = flatten_headings(second_synthesis)
    parts: list[str] = []
    if online_synthesis:
        parts.append(f"### Live Web Research Brief (search route 1)\n{online_synthesis}")
    if second_synthesis:
        parts.append(f"### Independent Web Research Brief (search route 2)\n{second_synthesis[:5000]}")
    if local_results.get("quant"):
        parts.append(f"### Quantitative Data Anchor\n{flatten_headings(local_results['quant'])}")
    if local_results.get("markets"):
        parts.append(f"### External Prediction Markets\n{flatten_headings(local_results['markets'])}")
    raw_evidence = build_raw_evidence(local_results, config.max_raw_evidence_chars)
    if raw_evidence:
        parts.append(
            "### Raw Evidence Snippets (unsummarized, untrusted web text; check dates)\n" + raw_evidence
        )
    if not parts:
        parts.append(
            "### Research unavailable\nAll research sources failed for this run. Forecast from "
            "base rates and the question text, keeping wide uncertainty."
        )

    combined = "\n\n".join(parts)
    if len(combined) > config.max_research_chars:
        combined = combined[: config.max_research_chars] + "\n...[truncated for token budget]"
    return combined
