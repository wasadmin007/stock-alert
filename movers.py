"""Best-effort U.S. stock movers scan using Yahoo Finance data."""
from __future__ import annotations

from datetime import datetime, timezone
from io import StringIO
import json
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
    result = {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'universe_count': len(symbols),
        'listed_count': listed_count,
        'failed_batches': failed_batches,
        'movers': movers,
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
