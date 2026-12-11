"""Daily page-request counter for the Streamlit app."""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parent
REQUEST_COUNTS = ROOT / 'request_counts.json'
APP_TIMEZONE = ZoneInfo('America/Chicago')
_write_lock = threading.Lock()


def _load_counts(path: Path) -> dict[str, int]:
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(day): value for day, value in data.items() if isinstance(value, int) and value >= 0}


def record_daily_request(
    *,
    now: datetime | None = None,
    path: Path = REQUEST_COUNTS,
) -> int:
    """Record a page load and return today's total without storing IP data."""
    current = now.astimezone(APP_TIMEZONE) if now else datetime.now(APP_TIMEZONE)
    day = current.date().isoformat()
    with _write_lock:
        counts = _load_counts(path)
        total = counts.get(day, 0) + 1
        # Retain only today's total; no IP addresses or visitor identifiers are stored.
        updated = {day: total}
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(updated, separators=(',', ':')), encoding='utf-8')
        os.replace(temporary, path)
        return total
