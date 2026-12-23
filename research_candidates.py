"""Build a separate, forward-catalyst U.S. market research screen.

This process is intentionally independent from ``movers.py``.  It starts with
six- and three-month price/volume data across the listed U.S. equity universe,
then checks public fundamentals, analyst data, balance-sheet facts and current
news only for a bounded technical/liquidity pool. It does not produce a price
target, investment advice, or a promised return.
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


POSITIVE_NEWS_TERMS = (
    'approval', 'approved', 'contract', 'award', 'partnership', 'launch',
    'raises guidance', 'raised guidance', 'beats', 'beat estimates', 'buyback',
    'acquisition', 'revenue growth', 'record revenue', 'expands', 'expansion',
)
NEGATIVE_NEWS_TERMS = (
    'downgrade', 'cuts guidance', 'cut guidance', 'misses', 'miss estimates',
    'lawsuit', 'investigation', 'offering', 'dilution', 'bankruptcy', 'recall',
    'layoffs', 'warning', 'delisting',
)


def _bounded(value, minimum, maximum):
    """Bound usable numeric factors; return zero for absent/unusable values."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    return min(max(value, minimum), maximum)


def _latest_statement_value(statement, fields):
    """Return the latest usable value from any supplied financial-statement row."""
    if statement is None or statement.empty:
        return None
    for field in fields:
        if field not in statement.index:
            continue
        values = statement.loc[field].dropna()
        if not values.empty:
            try:
                return float(values.iloc[0])
            except (TypeError, ValueError):
                continue
    return None


def summarize_news(items, max_items=3):
    """Return recent headlines and a transparent keyword-based signal count."""
    headlines = []
    positive = negative = 0
    for item in items or []:
        content = item.get('content') if isinstance(item, dict) else None
        content = content if isinstance(content, dict) else item
        if not isinstance(content, dict):
            continue
        title = str(content.get('title') or '').strip()
        if not title:
            continue
        title_lower = title.casefold()
        positive += sum(term in title_lower for term in POSITIVE_NEWS_TERMS)
        negative += sum(term in title_lower for term in NEGATIVE_NEWS_TERMS)
        provider = content.get('provider') or {}
        source = provider.get('displayName') if isinstance(provider, dict) else None
        canonical_url = content.get('canonicalUrl') or {}
        url = canonical_url.get('url') if isinstance(canonical_url, dict) else None
        headlines.append({
            'title': title,
            'source': str(source or content.get('publisher') or 'News provider'),
            'url': str(url or ''),
        })
        if len(headlines) >= max_items:
            break
    return {'headlines': headlines, 'positive_news_terms': positive, 'negative_news_terms': negative}


def six_month_outlook(score, risk_flags, analyst_upside_pct=None):
    """Describe a six-month scenario outlook without claiming a price prediction.

    A score is evidence-weighted, not calibrated probability. The text makes
    the conditions and counter-evidence visible instead of implying certainty.
    """
    if score >= 90 and len(risk_flags) <= 1:
        label = 'Favorable catalyst outlook'
        detail = 'Several available factors are supportive if the identified catalysts materialize.'
    elif score >= 45:
        label = 'Mixed-to-favorable outlook'
        detail = 'Supportive factors exist, but the evidence is incomplete or has material counter-risks.'
    elif score >= 0:
        label = 'Mixed outlook'
        detail = 'Current factors do not establish a clear six-month direction.'
    else:
        label = 'Cautious outlook'
        detail = 'Available risks currently outweigh the supportive factors in this screen.'
    if analyst_upside_pct is not None:
        detail += ' Analyst targets are typically longer-horizon opinions and are not a six-month price forecast.'
    return {'label': label, 'detail': detail}


def rank_fundamental_candidates(pool, financial_facts, limit=10):
    """Rank forward research candidates using public catalysts and risk facts.

    The score prioritizes evidence that can change future expectations, but it
    deliberately does not turn a score into a probability or return forecast.
    """
    candidates = []
    for row in pool:
        facts = financial_facts.get(row['symbol'])
        if not facts:
            continue
        revenue_growth = facts.get('revenue_growth_yoy_pct')
        profit_growth = facts.get('profit_growth_yoy_pct')
        positive_news = _bounded(facts.get('positive_news_terms'), 0, 5)
        negative_news = _bounded(facts.get('negative_news_terms'), 0, 5)
        analyst_upside = facts.get('analyst_upside_pct')
        cash_to_debt = facts.get('cash_to_debt')
        if revenue_growth is None and profit_growth is None and not facts.get('headlines'):
            continue
        score = _bounded(row['return_6m_pct'], -100, 250) * .12
        score += _bounded(row['return_3m_pct'], -100, 150) * .08
        score += _bounded(analyst_upside, -50, 75) * .18
        score += positive_news * 4 - negative_news * 6
        if row.get('volume_ratio') is not None:
            score += _bounded(row['volume_ratio'], 0, 4) * 2
        if cash_to_debt is not None:
            score += _bounded(cash_to_debt, 0, 3) * 3
        reasons = [
            f"Six-month price return: {row['return_6m_pct']:+.1f}%",
            f"Three-month price return: {row['return_3m_pct']:+.1f}%",
        ]
        if row.get('volume_ratio') is not None:
            reasons.append(f"Latest volume: {row['volume_ratio']:.1f}× the prior 20-day average")
        if revenue_growth is not None:
            score += _bounded(revenue_growth, -100, 200) * .34
            reasons.append(f"Reported quarterly revenue YoY: {revenue_growth:+.1f}%")
        if profit_growth is not None:
            score += _bounded(profit_growth, -100, 300) * .28
            reasons.append(f"Reported quarterly net profit YoY: {profit_growth:+.1f}%")
        if analyst_upside is not None:
            reasons.append(f"Published analyst mean target vs. price: {analyst_upside:+.1f}%")
        if cash_to_debt is not None:
            reasons.append(f"Cash-to-debt ratio: {cash_to_debt:.2f}")
        if positive_news:
            reasons.append(f"Recent headlines contain {int(positive_news)} positive catalyst term(s); verify the source.")
        risk_flags = []
        if negative_news:
            risk_flags.append(f"{int(negative_news)} negative-news risk term(s) in recent headlines")
        if profit_growth is not None and profit_growth < 0:
            risk_flags.append('reported quarterly net profit declined year over year')
        if cash_to_debt is not None and cash_to_debt < .5:
            risk_flags.append('cash is less than half of reported debt')
        if analyst_upside is not None and analyst_upside < 0:
            risk_flags.append('published analyst mean target is below current price')
        outlook = six_month_outlook(score, risk_flags, analyst_upside)
        candidates.append({
            **row,
            'research_score': round(score, 2),
            'revenue_growth_yoy_pct': revenue_growth,
            'profit_growth_yoy_pct': profit_growth,
            'reasons': reasons,
            'risk_flags': risk_flags,
            'headlines': facts.get('headlines', []),
            'analyst_upside_pct': analyst_upside,
            'cash_to_debt': cash_to_debt,
            'six_month_outlook': outlook,
        })
    return sorted(candidates, key=lambda row: row['research_score'], reverse=True)[:limit]


def fetch_financial_facts(pool, pause_seconds=.35):
    """Fetch public forward-catalyst and risk facts sequentially for Yahoo limits."""
    import yfinance as yf

    facts = {}
    for row in pool:
        symbol = row['symbol']
        try:
            ticker = yf.Ticker(symbol)
            statement = ticker.quarterly_income_stmt
            balance_sheet = ticker.quarterly_balance_sheet
            news = summarize_news(ticker.get_news(count=8))
            targets = ticker.analyst_price_targets or {}
            current_price = float(row['price'])
            mean_target = targets.get('mean') if isinstance(targets, dict) else None
            analyst_upside = None
            try:
                if float(mean_target) > 0 and current_price > 0:
                    analyst_upside = (float(mean_target) / current_price - 1) * 100
            except (TypeError, ValueError):
                pass
            cash = _latest_statement_value(
                balance_sheet,
                ('Cash Cash Equivalents And Short Term Investments', 'Cash And Cash Equivalents'),
            )
            debt = _latest_statement_value(balance_sheet, ('Total Debt',))
            cash_to_debt = cash / debt if cash is not None and debt not in (None, 0) else None
            facts[symbol] = {
                'revenue_growth_yoy_pct': _year_over_year_change(statement, 'Total Revenue'),
                'profit_growth_yoy_pct': _year_over_year_change(statement, 'Net Income'),
                'analyst_upside_pct': analyst_upside,
                'cash_to_debt': cash_to_debt,
                **news,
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


def scan_market_research(batch_size=25, pause_seconds=2, pool_size=180, max_symbols=None):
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
            'Separate forward-catalyst U.S. research screen: batches the listed equity universe for '
            'liquidity and 3-/6-month price facts, then checks a broad technical pool for reported '
            'quarterly revenue/profit growth, cash-to-debt, analyst mean target versus price when '
            'available, and recent Yahoo news headlines. It is not based on daily top gainers, a '
            'price forecast, a calibrated probability, or a promised return. The six-month outlook '
            'is a conditional scenario summary, not a price target.'
        ),
        'warning': 'Best-effort Yahoo Finance scan. Data may be delayed, incomplete, or rate-limited.',
    }
    RESEARCH_CANDIDATES.write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, default=None, help='Only scan the first N symbols (for a quick local test).')
    parser.add_argument('--pool-size', type=int, default=180, help='Technical pool size before catalyst fact checks.')
    args = parser.parse_args()
    result = scan_market_research(max_symbols=args.limit, pool_size=args.pool_size)
    print(f"Saved {len(result['candidates'])} research candidates from {result['universe_count']} symbols.")
