import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from visitors import record_daily_request


class RequestCounterTests(unittest.TestCase):
    def test_count_increments_and_resets_next_day(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'request_counts.json'
            first_day = datetime(2026, 12, 11, 17, tzinfo=timezone.utc)
            second_day = datetime(2026, 12, 12, 17, tzinfo=timezone.utc)

            self.assertEqual(record_daily_request(now=first_day, path=path), 1)
            self.assertEqual(record_daily_request(now=first_day, path=path), 2)
            self.assertEqual(record_daily_request(now=second_day, path=path), 1)
