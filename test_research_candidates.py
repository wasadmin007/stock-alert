import unittest
from unittest.mock import Mock, patch

import pandas as pd

from research_candidates import (
    load_latest_research,
    rank_fundamental_candidates,
    rank_market_technical_pool,
)


class ResearchCandidatesTests(unittest.TestCase):
    def test_market_pool_uses_medium_term_returns_not_daily_change(self):
        index = pd.date_range('2026-01-01', periods=130, freq='B')
        columns = pd.MultiIndex.from_tuples([
            ('AAA', 'Close'), ('AAA', 'Volume'), ('BBB', 'Close'), ('BBB', 'Volume'),
        ])
        history = pd.DataFrame({
            ('AAA', 'Close'): list(range(100, 230)),
            ('AAA', 'Volume'): [1_000] * 129 + [2_000],
            ('BBB', 'Close'): [100 + (index_value * .5) for index_value in range(130)],
            ('BBB', 'Volume'): [1_000] * 129 + [1_200],
        }, index=index).reindex(columns=columns)

        pool = rank_market_technical_pool(history, ['AAA', 'BBB'])

        self.assertEqual(pool[0]['symbol'], 'AAA')
        self.assertGreater(pool[0]['return_6m_pct'], pool[1]['return_6m_pct'])
        self.assertAlmostEqual(pool[0]['volume_ratio'], 2)

    def test_fundamental_ranking_includes_reported_growth_reasons(self):
        pool = [
            {'symbol': 'AAA', 'price': 20, 'return_3m_pct': 20, 'return_6m_pct': 40, 'volume_ratio': 1.5},
            {'symbol': 'BBB', 'price': 20, 'return_3m_pct': 30, 'return_6m_pct': 50, 'volume_ratio': 1.2},
        ]
        candidates = rank_fundamental_candidates(pool, {
            'AAA': {'revenue_growth_yoy_pct': 100, 'profit_growth_yoy_pct': 200},
            'BBB': {'revenue_growth_yoy_pct': 15, 'profit_growth_yoy_pct': 20},
        })

        self.assertEqual(candidates[0]['symbol'], 'AAA')
        self.assertIn('Quarterly revenue grew 100.0% from a year earlier.', candidates[0]['reasons'])
        self.assertIsNotNone(candidates[0]['six_month_model_scenario'])

    def test_catalyst_score_includes_news_and_risk_flags(self):
        pool = [{'symbol': 'AAA', 'price': 20, 'return_3m_pct': 10, 'return_6m_pct': 20, 'volume_ratio': 2}]
        candidates = rank_fundamental_candidates(pool, {
            'AAA': {
                'revenue_growth_yoy_pct': 30,
                'profit_growth_yoy_pct': -10,
                'analyst_upside_pct': 25,
                'cash_to_debt': .25,
                'positive_news_terms': 2,
                'negative_news_terms': 1,
                'headlines': [{'title': 'AAA wins contract', 'source': 'Example', 'url': ''}],
            },
        })

        self.assertIn('Published analyst mean target vs. price: +25.0%', candidates[0]['reasons'])
        self.assertIn('reported quarterly net profit declined year over year', candidates[0]['risk_flags'])
        self.assertEqual(candidates[0]['headlines'][0]['title'], 'AAA wins contract')
        self.assertEqual(candidates[0]['six_month_outlook']['label'], 'Mixed outlook')

    @patch('research_candidates.requests.get')
    def test_load_latest_research_reads_published_json(self, mock_get):
        response = Mock()
        response.json.return_value = {'candidates': [{'symbol': 'AAA'}]}
        mock_get.return_value = response

        result = load_latest_research('https://example.test/research_candidates.json')

        self.assertEqual(result, {'candidates': [{'symbol': 'AAA'}]})
        mock_get.assert_called_once_with('https://example.test/research_candidates.json', timeout=15)
        response.raise_for_status.assert_called_once()
