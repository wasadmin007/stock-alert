import unittest

import pandas as pd

from movers import parse_listing, rank_movers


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


if __name__ == '__main__':
    unittest.main()
