"""Best-effort U.S. stock movers scan using Yahoo Finance data."""
from __future__ import annotations

from datetime import datetime, timezone
from io import StringIO
import json
import math
from pathlib import Path
import re
from time import sleep
import argparse

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
MOVERS = ROOT / 'movers.json'
MOVERS_SOURCE_URL = 'https://stoackintel.s3.us-east-2.amazonaws.com/movers.json'
NASDAQ_LISTED = 'https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt'
OTHER_LISTED = 'https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt'


def parse_listing(text, symbol_column='Symbol'):
    """Extract normal U.S. equity symbols from a Nasdaq Trader listing file."""
    rows = pd.read_csv(StringIO(text), sep='|')
    if symbol_column not in rows:
        return []
    if 'Test Issue' in rows:
        rows = rows[rows['Test Issue'].astype(str).str.upper() != 'Y']
    if 'ETF' in rows:
        rows = rows[rows['ETF'].astype(str).str.upper() != 'Y']
    if 'Security Name' in rows:
        excluded_names = r'warrant|\bunit\b|\bright\b|preferred|depositary|notes?|bonds?|etn|fund|trust'
        rows = rows[~rows['Security Name'].astype(str).str.contains(excluded_names, case=False, regex=True)]
    symbols = rows[symbol_column].dropna().astype(str).str.strip().str.upper()
    return sorted({
        symbol for symbol in symbols
        if re.fullmatch(r'[A-Z][A-Z0-9.-]{0,11}', symbol)
        and not (len(symbol) > 4 and symbol.endswith(('U', 'W', 'R')))
    })


def us_equity_symbols(timeout=30):
    nasdaq = requests.get(NASDAQ_LISTED, timeout=timeout)
    other = requests.get(OTHER_LISTED, timeout=timeout)
    nasdaq.raise_for_status()
    other.raise_for_status()
    symbols = set(parse_listing(nasdaq.text)) | set(parse_listing(other.text, 'ACT Symbol'))
    return sorted(symbol.replace('.', '-') for symbol in symbols)


def rank_movers(history, symbols):
    """Rank symbols by current-day percentage rise; include their dollar gain."""
    rows = []
    for symbol in symbols:
        try:
            close = history[symbol]['Close'].dropna().astype(float)
        except (KeyError, TypeError):
            continue
        if close.empty:
            continue
        dates = pd.Index(close.index.date)
        today = dates[-1]
        prior = close[dates < today]
        if prior.empty or close.iloc[-1] <= 0 or prior.iloc[-1] <= 0:
            continue
        price = float(close.iloc[-1])
        dollar_change = price - float(prior.iloc[-1])
        percent_change = dollar_change / float(prior.iloc[-1]) * 100
        if percent_change > 0:
            rows.append({
                'symbol': symbol,
                'price': price,
                'dollar_change': dollar_change,
                'percent_change': percent_change,
            })
    return sorted(rows, key=lambda row: (row['percent_change'], row['dollar_change']), reverse=True)


def rank_growth_research_candidates(movers, limit=10):
    """Return up to ten daily momentum candidates without forecasting returns.

    The inputs are deliberately limited to published price facts so the screen
    remains a research starting point rather than a price-target model.
    """
    candidates = []
    for row in movers:
        try:
            price = float(row['price'])
            percent_change = float(row['percent_change'])
            dollar_change = float(row['dollar_change'])
        except (KeyError, TypeError, ValueError):
            continue
        if percent_change <= 0 or dollar_change <= 0:
            continue
        candidates.append({
            'symbol': str(row.get('symbol', '')).upper(),
            'price': price,
            'percent_change': percent_change,
            'dollar_change': dollar_change,
            'reason': (
                'Screened for positive daily momentum: +{:.2f}% and +'
                + '$'
                + '{:,.2f} today'
            ).format(percent_change, dollar_change),
            'lower_priced': price < 5,
        })
    return sorted(
        candidates,
        key=lambda row: (row['percent_change'], row['dollar_change']),
        reverse=True,
    )[:limit]


def fetch_candidate_headlines(symbols):
    """Get one recent provider headline per candidate for research context.

    Headlines are shown as items to investigate, never as a claimed cause of a
    price move. Calls are intentionally sequential and bounded by the ten
    displayed candidates.
    """
    import yfinance as yf

    headlines = {}
    for symbol in symbols[:10]:
        try:
            items = yf.Ticker(symbol).get_news(count=3) or []
        except Exception:
            continue
        for item in items:
            content = item.get('content') if isinstance(item, dict) else None
            content = content if isinstance(content, dict) else item
            if not isinstance(content, dict):
                continue
            title = str(content.get('title') or '').strip()
            provider = content.get('provider') or {}
            source = (
                str(provider.get('displayName') or '').strip()
                if isinstance(provider, dict) else ''
            ) or str(content.get('publisher') or '').strip() or 'News provider'
            if title:
                headlines[str(symbol).upper()] = {'title': title, 'source': source}
                break
    return headlines


def _year_over_year_change(statement, field):
    """Calculate latest quarterly year-over-year change from an income statement."""
    if statement is None or statement.empty or field not in statement.index:
        return None
    values = []
    for period, value in statement.loc[field].items():
        try:
            value = float(value)
            if not math.isfinite(value) or value == 0:
                continue
            values.append((pd.Timestamp(period), value))
        except (TypeError, ValueError):
            continue
    values.sort(key=lambda item: item[0])
    if len(values) < 5 or values[-5][1] == 0:
        return None
    return (values[-1][1] / values[-5][1] - 1) * 100


def build_fundamental_research_candidates(movers, limit=10, pause_seconds=.25):
    """Enrich a bounded daily-momentum pool with quarterly fundamental facts.

    The source pool is the published top-50 movers; this is not an all-market
    forecast or a claim that any candidate will achieve a particular return.
    """
    import yfinance as yf

    candidates = []
    for row in movers[:50]:
        symbol = str(row.get('symbol', '')).upper()
        if not symbol:
            continue
        try:
            statement = yf.Ticker(symbol).quarterly_income_stmt
            revenue_growth = _year_over_year_change(statement, 'Total Revenue')
            profit_growth = _year_over_year_change(statement, 'Net Income')
        except Exception:
            revenue_growth = profit_growth = None
        momentum = float(row.get('percent_change', 0) or 0)
        score = min(momentum, 30) * .2
        reasons = [f"Daily momentum: {momentum:+.2f}%"]
        if revenue_growth is not None:
            score += max(min(revenue_growth, 100), -100) * .45
            reasons.append(f"Quarterly revenue YoY: {revenue_growth:+.1f}%")
        if profit_growth is not None:
            score += max(min(profit_growth, 100), -100) * .35
            reasons.append(f"Quarterly net profit YoY: {profit_growth:+.1f}%")
        if revenue_growth is not None or profit_growth is not None:
            candidates.append({
                **row,
                'research_score': round(score, 2),
                'revenue_growth_yoy_pct': revenue_growth,
                'profit_growth_yoy_pct': profit_growth,
                'reasons': reasons,
            })
        if pause_seconds:
            sleep(pause_seconds)
    return sorted(
        candidates,
        key=lambda item: (item['research_score'], item['percent_change']),
        reverse=True,
    )[:limit]


def scan_us_movers(batch_size=25, pause_seconds=2, max_symbols=None):
    """Scan listed U.S. equities in batches; Yahoo may throttle or omit symbols."""
    import yfinance as yf

    symbols = us_equity_symbols()
    listed_count = len(symbols)
    if max_symbols is not None:
        symbols = symbols[:max_symbols]
    ranked = []
    failed_batches = 0
    for start in range(0, len(symbols), batch_size):
        batch = symbols[start:start + batch_size]
        try:
            history = yf.download(
                batch,
                period='2d',
                interval='5m',
                group_by='ticker',
                auto_adjust=False,
                threads=False,
                progress=False,
                timeout=30,
            )
            ranked.extend(rank_movers(history, batch))
        except Exception:
            failed_batches += 1
        if pause_seconds and start + batch_size < len(symbols):
            sleep(pause_seconds)
    movers = sorted(ranked, key=lambda row: (row['percent_change'], row['dollar_change']), reverse=True)[:50]
    research_candidates = build_fundamental_research_candidates(movers)
    result = {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'universe_count': len(symbols),
        'listed_count': listed_count,
        'failed_batches': failed_batches,
        'movers': movers,
        'research_candidates': research_candidates,
        'research_method': (
            'Ranks the daily top-50 mover pool using reported quarterly revenue and net-profit '
            'year-over-year growth plus daily price momentum. It is a research screen, not a forecast.'
        ),
        'warning': 'Best-effort Yahoo Finance scan. Results may be delayed, incomplete, or rate-limited.',
    }
    MOVERS.write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result


def load_latest_movers(url=MOVERS_SOURCE_URL, timeout=15):
    """Load the latest published movers file from the public S3 object."""
    try:
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
        result = response.json()
    except (requests.RequestException, ValueError):
        return None
    return result if isinstance(result, dict) else None


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, default=None, help='Only scan the first N symbols (for a quick test).')
    args = parser.parse_args()
    result = scan_us_movers(max_symbols=args.limit)
    print(f"Saved {len(result['movers'])} movers from {result['universe_count']} listed symbols.")
