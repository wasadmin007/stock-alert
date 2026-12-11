import unittest
from unittest.mock import Mock, patch

import pandas as pd

from movers import load_latest_movers, parse_listing, rank_movers


class MoversTests(unittest.TestCase):
    def test_parse_listing_excludes_test_issues_etfs_and_footer(self):
        listing = (
            'Symbol|Security Name|Test Issue|ETF\n'
            'AAPL|Apple Inc.|N|N\n'
            'SPY|SPDR S&P 500 ETF|N|Y\n'
            'AAC.W|Acquisition Corp Warrant|N|N\n'
            'AACPU|Acquisition Corp Unit|N|N\n'
            'TEST|Test security|Y|N\n'
            'File Creation Time: 20261211|\n'
        )
        self.assertEqual(parse_listing(listing), ['AAPL'])

    def test_rank_movers_uses_current_day_change_and_excludes_declines(self):
        index = pd.to_datetime(['2026-12-10 15:55', '2026-12-11 10:00'])
        columns = pd.MultiIndex.from_tuples([
            ('AAPL', 'Close'), ('MSFT', 'Close'),
        ])
        history = pd.DataFrame([[100, 100], [105, 98]], index=index, columns=columns)
        movers = rank_movers(history, ['AAPL', 'MSFT'])
        self.assertEqual(len(movers), 1)
        self.assertEqual(movers[0]['symbol'], 'AAPL')
        self.assertAlmostEqual(movers[0]['percent_change'], 5)
        self.assertAlmostEqual(movers[0]['dollar_change'], 5)

    @patch('movers.requests.get')
    def test_load_latest_movers_reads_published_json(self, mock_get):
        response = Mock()
        response.json.return_value = {'movers': [{'symbol': 'AAPL'}]}
        mock_get.return_value = response

        result = load_latest_movers('https://example.test/movers.json')

        self.assertEqual(result, {'movers': [{'symbol': 'AAPL'}]})
        mock_get.assert_called_once_with('https://example.test/movers.json', timeout=15)
        response.raise_for_status.assert_called_once()


if __name__ == '__main__':
    unittest.main()
