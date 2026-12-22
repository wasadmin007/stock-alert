import unittest
from unittest.mock import Mock, patch

import pandas as pd

from movers import build_fundamental_research_candidates, fetch_candidate_headlines, load_latest_movers, parse_listing, rank_growth_research_candidates, rank_movers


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
    def test_growth_research_candidates_use_price_facts_without_return_projection(self):
        candidates = rank_growth_research_candidates([
            {'symbol': 'AAA', 'price': 40, 'percent_change': 12, 'dollar_change': 4.29},
            {'symbol': 'BBB', 'price': 3, 'percent_change': 50, 'dollar_change': 1},
            {'symbol': 'CCC', 'price': 100, 'percent_change': -2, 'dollar_change': -2},
            {'symbol': 'DDD', 'price': 80, 'percent_change': 8, 'dollar_change': 5.93},
        ])
        self.assertEqual([row['symbol'] for row in candidates], ['BBB', 'AAA', 'DDD'])
        self.assertTrue(candidates[0]['lower_priced'])
        self.assertIn('positive daily momentum', candidates[0]['reason'])
    @patch('yfinance.Ticker')
    def test_candidate_headlines_returns_one_provider_headline_per_symbol(self, ticker):
        ticker.side_effect = lambda symbol: Mock(
            get_news=Mock(return_value=[{
                'content': {
                    'title': f'{symbol} announces an update',
                    'provider': {'displayName': 'Example News'},
                },
            }]),
        )
        headlines = fetch_candidate_headlines(['AAA', 'BBB'])
        self.assertEqual(headlines['AAA']['title'], 'AAA announces an update')
        self.assertEqual(headlines['AAA']['source'], 'Example News')
        self.assertEqual(headlines['BBB']['title'], 'BBB announces an update')
    @patch('yfinance.Ticker')
    def test_fundamental_candidates_rank_quarterly_growth_facts(self, ticker):
        periods = pd.to_datetime([
            '2025-09-30', '2025-12-31', '2026-03-31', '2026-06-30', '2026-09-30',
        ])
        strong = pd.DataFrame(
            [ [100, 105, 110, 115, 150], [10, 11, 12, 13, 30] ],
            index=['Total Revenue', 'Net Income'],
            columns=periods,
        )
        weaker = pd.DataFrame(
            [ [100, 105, 110, 115, 120], [10, 11, 12, 13, 14] ],
            index=['Total Revenue', 'Net Income'],
            columns=periods,
        )
        ticker.side_effect = lambda symbol: Mock(
            quarterly_income_stmt=strong if symbol == 'AAA' else weaker,
        )
        candidates = build_fundamental_research_candidates([
            {'symbol': 'AAA', 'price': 20, 'percent_change': 5, 'dollar_change': 1},
            {'symbol': 'BBB', 'price': 20, 'percent_change': 8, 'dollar_change': 1.5},
        ], pause_seconds=0)
        self.assertEqual(candidates[0]['symbol'], 'AAA')
        self.assertAlmostEqual(candidates[0]['revenue_growth_yoy_pct'], 50)
        self.assertAlmostEqual(candidates[0]['profit_growth_yoy_pct'], 200)
        self.assertIn('Quarterly revenue YoY: +50.0%', candidates[0]['reasons'])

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
