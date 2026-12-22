"""Build a separate, fact-based U.S. market research screen.

This process is intentionally independent from ``movers.py``.  It starts with
six- and three-month price/volume data across the listed U.S. equity universe,
then checks reported quarterly income statements only for a bounded technical
pool.  It does not produce a price target or a promised return.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from time import sleep

import pandas as pd
import requests

from movers import _year_over_year_change, us_equity_symbols


ROOT = Path(__file__).resolve().parent
RESEARCH_CANDIDATES = ROOT / 'research_candidates.json'
RESEARCH_CANDIDATES_SOURCE_URL = (
    'https://stoackintel.s3.us-east-2.amazonaws.com/research_candidates.json'
)


def rank_market_technical_pool(history, symbols, limit=120):
    """Rank a broad market pool from medium-term price and volume facts."""
    rows = []
    for symbol in symbols:
        try:
            frame = history[symbol]
            close = frame['Close'].dropna().astype(float)
            volume = frame['Volume'].dropna().astype(float)
        except (KeyError, TypeError):
            continue
        if len(close) < 127 or len(volume) < 21 or close.iloc[-1] <= 0:
            continue
        return_6m = (close.iloc[-1] / close.iloc[-127] - 1) * 100
        return_3m = (close.iloc[-1] / close.iloc[-64] - 1) * 100
        average_volume = volume.iloc[-21:-1].mean()
        volume_ratio = volume.iloc[-1] / average_volume if average_volume > 0 else None
        # Medium-term momentum creates a broad research pool; it is not a
        # same-day gainer ranking and has no forecast interpretation.
        technical_score = min(max(return_6m, -100), 250) * .65 + min(max(return_3m, -100), 150) * .35
        rows.append({
            'symbol': symbol,
            'price': float(close.iloc[-1]),
            'return_3m_pct': float(return_3m),
            'return_6m_pct': float(return_6m),
            'volume_ratio': float(volume_ratio) if volume_ratio is not None else None,
            'technical_score': float(technical_score),
        })
    return sorted(rows, key=lambda row: row['technical_score'], reverse=True)[:limit]


def rank_fundamental_candidates(pool, financial_facts, limit=10):
    """Combine reported YoY fundamentals with the independent technical pool."""
    candidates = []
    for row in pool:
        facts = financial_facts.get(row['symbol'])
        if not facts:
            continue
        revenue_growth = facts.get('revenue_growth_yoy_pct')
        profit_growth = facts.get('profit_growth_yoy_pct')
        if revenue_growth is None and profit_growth is None:
            continue
        score = min(max(row['return_6m_pct'], -100), 250) * .15
        score += min(max(row['return_3m_pct'], -100), 150) * .05
        reasons = [
            f"Six-month price return: {row['return_6m_pct']:+.1f}%",
            f"Three-month price return: {row['return_3m_pct']:+.1f}%",
        ]
        if row.get('volume_ratio') is not None:
            reasons.append(f"Latest volume: {row['volume_ratio']:.1f}× the prior 20-day average")
        if revenue_growth is not None:
            score += min(max(revenue_growth, -100), 200) * .45
            reasons.append(f"Reported quarterly revenue YoY: {revenue_growth:+.1f}%")
        if profit_growth is not None:
            score += min(max(profit_growth, -100), 300) * .35
            reasons.append(f"Reported quarterly net profit YoY: {profit_growth:+.1f}%")
        candidates.append({
            **row,
            'research_score': round(score, 2),
            'revenue_growth_yoy_pct': revenue_growth,
            'profit_growth_yoy_pct': profit_growth,
            'reasons': reasons,
        })
    return sorted(candidates, key=lambda row: row['research_score'], reverse=True)[:limit]


def fetch_financial_facts(pool, pause_seconds=.35):
    """Fetch quarterly revenue/profit facts sequentially to respect Yahoo limits."""
    import yfinance as yf

    facts = {}
    for row in pool:
        symbol = row['symbol']
        try:
            statement = yf.Ticker(symbol).quarterly_income_stmt
            facts[symbol] = {
                'revenue_growth_yoy_pct': _year_over_year_change(statement, 'Total Revenue'),
                'profit_growth_yoy_pct': _year_over_year_change(statement, 'Net Income'),
            }
        except Exception:
            facts[symbol] = {}
        if pause_seconds:
            sleep(pause_seconds)
    return facts


def load_latest_research(url=RESEARCH_CANDIDATES_SOURCE_URL, timeout=15):
    """Load the separately published market research file from public S3."""
    try:
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
        result = response.json()
    except (requests.RequestException, ValueError):
        return None
    return result if isinstance(result, dict) else None


def scan_market_research(batch_size=25, pause_seconds=2, pool_size=120, max_symbols=None):
    """Scan listed U.S. equities and save the separate research JSON artifact."""
    import yfinance as yf

    symbols = us_equity_symbols()
    listed_count = len(symbols)
    if max_symbols is not None:
        symbols = symbols[:max_symbols]
    technical_rows = []
    failed_batches = 0
    for start in range(0, len(symbols), batch_size):
        batch = symbols[start:start + batch_size]
        try:
            history = yf.download(
                batch, period='1y', interval='1d', group_by='ticker',
                auto_adjust=False, threads=False, progress=False, timeout=30,
            )
            technical_rows.extend(rank_market_technical_pool(history, batch, limit=len(batch)))
        except Exception:
            failed_batches += 1
        if pause_seconds and start + batch_size < len(symbols):
            sleep(pause_seconds)
    pool = sorted(technical_rows, key=lambda row: row['technical_score'], reverse=True)[:pool_size]
    financial_facts = fetch_financial_facts(pool)
    candidates = rank_fundamental_candidates(pool, financial_facts)
    result = {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'universe_count': len(symbols),
        'listed_count': listed_count,
        'technical_pool_count': len(pool),
        'financials_checked': len(financial_facts),
        'failed_batches': failed_batches,
        'candidates': candidates,
        'method': (
            'Separate U.S. market research screen: batches the listed equity universe for 3- and '
            '6-month price/volume facts, then checks reported quarterly revenue and net-profit YoY '
            'growth for the strongest technical pool. It is not based on daily top gainers, a price '
            'forecast, or a promised return.'
        ),
        'warning': 'Best-effort Yahoo Finance scan. Data may be delayed, incomplete, or rate-limited.',
    }
    RESEARCH_CANDIDATES.write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, default=None, help='Only scan the first N symbols (for a quick local test).')
    parser.add_argument('--pool-size', type=int, default=120, help='Technical pool size before financial fact checks.')
    args = parser.parse_args()
    result = scan_market_research(max_symbols=args.limit, pool_size=args.pool_size)
    print(f"Saved {len(result['candidates'])} research candidates from {result['universe_count']} symbols.")
