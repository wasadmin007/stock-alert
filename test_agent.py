import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import patch
import pandas as pd
import numpy as np
from agent import earnings_context, ensure_adjusted_close, fetch_regional_news, hourly_scenario, lookup_tickers, market_data_symbol, normalize_news, options_expected_move, parse_news_outlook, parse_symbols, percentage_change, regional_news_query, report_is_fresh, statistics

class AgentTests(unittest.TestCase):
    def test_historical_scenarios(self):
        closes = 100 * 1.002 ** np.arange(300)
        report = statistics(pd.DataFrame({'Close':closes,'Volume':[1000]*300}), reference=200)
        self.assertAlmostEqual(report['horizons']['1']['median'],200.4)
        self.assertAlmostEqual(report['horizons']['5']['median'],200*1.002**5)
        self.assertAlmostEqual(report['horizons']['21']['median'],200*1.002**21)
        self.assertEqual(report['horizons']['1']['sharp_decline_frequency_pct'],0)
        self.assertEqual(report['horizons']['5']['observations'],252)
        self.assertEqual(report['horizons']['21']['observations'],252)
        self.assertEqual(report['horizons']['42']['sessions'],42)
        self.assertEqual(report['horizons']['63']['sessions'],63)
        self.assertEqual(report['horizons']['126']['sessions'],126)
        self.assertEqual(report['horizons']['126']['observations'],174)
        self.assertEqual(report['horizons']['252']['sessions'],252)
    def test_declining(self):
        closes = 100 * .94 ** np.arange(100)
        report = statistics(pd.DataFrame({'Close':closes}))
        self.assertEqual(report['horizons']['1']['sharp_decline_frequency_pct'],100)
        self.assertEqual(report['horizons']['5']['sharp_decline_frequency_pct'],100)
        self.assertEqual(report['horizons']['1']['direction'],'down')
    def test_flat(self):
        report=statistics(pd.DataFrame({'Close':[100]*90}))
        self.assertEqual(report['rsi'],50)
        self.assertEqual(report['horizons']['1']['direction'],'flat')
    def test_news(self):
        now=datetime(2026,12,10,tzinfo=timezone.utc)
        article={'content':{'title':'Example','pubDate':'2026-12-09T12:00:00Z','provider':{'displayName':'Publisher'},'canonicalUrl':{'url':'https://example.com'}}}
        old={'title':'Old','providerPublishTime':1}
        out=normalize_news([article,article,old],now)
        self.assertEqual(len(out),1)
        self.assertEqual(out[0]['source'],'Publisher')
    def test_news_is_limited_to_selected_stock(self):
        now=datetime(2026,12,10,tzinfo=timezone.utc)
        relevant={'title':'Nvidia announces new data center chip','pubDate':'2026-12-09T12:00:00Z'}
        unrelated={'title':'Amazon expands cloud services','pubDate':'2026-12-09T12:00:00Z'}
        wrong_related={'title':'Nvidia market update','pubDate':'2026-12-09T12:00:00Z','relatedTickers':['AMD']}
        out=normalize_news([relevant,unrelated,wrong_related],now,symbol='NVDA')
        self.assertEqual([item['title'] for item in out],[relevant['title']])
    def test_unknown_ticker_uses_related_ticker_metadata(self):
        now=datetime(2026,12,10,tzinfo=timezone.utc)
        matching={'content':{'title':'Company announces results','pubDate':'2026-12-09T12:00:00Z','relatedTickers':[{'symbol':'AAPL'}]}}
        unrelated={'content':{'title':'Company announces results','pubDate':'2026-12-09T12:00:00Z','relatedTickers':[{'symbol':'MSFT'}]}}
        out=normalize_news([matching,unrelated],now,symbol='AAPL')
        self.assertEqual([item['title'] for item in out],[matching['content']['title']])
    def test_unknown_ticker_uses_discovered_company_name(self):
        now=datetime(2026,12,10,tzinfo=timezone.utc)
        article={'title':'Acme Robotics wins a major contract','pubDate':'2026-12-09T12:00:00Z'}
        out=normalize_news([article],now,symbol='ACME',company_names=['Acme Robotics, Inc.'])
        self.assertEqual(len(out),1)
    def test_aapl_matches_short_company_name_with_related_ticker_list(self):
        now=datetime(2026,12,10,tzinfo=timezone.utc)
        apple_story={
            'content':{
                'title':'Apple shares rise after product announcement',
                'summary':'Apple investors respond to the announcement.',
                'pubDate':'2026-12-09T12:00:00Z',
                'relatedTickers':[{'symbol':'AAPL'}],
            }
        }
        unrelated={'title':'Microsoft shares rise','pubDate':'2026-12-09T12:00:00Z'}
        out=normalize_news(
            [apple_story, unrelated],
            now,
            symbol='AAPL',
            company_names=['Apple Inc.'],
        )
        self.assertEqual([item['title'] for item in out],[apple_story['content']['title']])
    def test_aapl_short_name_matches_without_related_ticker_metadata(self):
        now=datetime(2026,12,10,tzinfo=timezone.utc)
        article={'title':'Apple reports quarterly results','pubDate':'2026-12-09T12:00:00Z'}
        out=normalize_news([article],now,symbol='AAPL',company_names=['Apple Inc.'])
        self.assertEqual([item['title'] for item in out],[article['title']])
    def test_canada_regional_news_query_uses_canadian_publishers(self):
        query = regional_news_query('SHOP.TO', ['Shopify Inc.'], 'Canada')
        self.assertIn('Shopify Inc.', query)
        self.assertIn('theglobeandmail.com', query)
        self.assertIn('bnnbloomberg.ca', query)
    def test_india_regional_news_rss_is_normalized_and_ticker_matched(self):
        now = datetime(2026, 12, 10, tzinfo=timezone.utc)
        feed = b'''<?xml version="1.0"?><rss><channel><item>
        <title>Reliance Industries announces an update</title>
        <link>https://news.google.com/articles/example</link>
        <pubDate>Tue, 09 Dec 2026 12:00:00 GMT</pubDate>
        <source>Moneycontrol</source>
        </item></channel></rss>'''
        response = SimpleNamespace(content=feed, raise_for_status=lambda: None)
        with patch('agent.requests.get', return_value=response) as get:
            items = fetch_regional_news('RELIANCE.NS', ['Reliance Industries Limited'], 'India', now)
        self.assertEqual(items[0]['title'], 'Reliance Industries announces an update')
        self.assertEqual(items[0]['source'], 'Moneycontrol')
        self.assertEqual(items[0]['id'], 1)
        self.assertEqual(get.call_args.kwargs['params']['gl'], 'IN')
    def test_news_outlook_uses_estimated_close_and_valid_citations(self):
        content='{"estimated_close":101.25,"summary":"A company headline may help shares. [1]","reasons":["Company update may support demand. [1]"],"historical_context":"Past one-day moves had a middle close near 100.50.","risks":"The broader market may still pull the price lower.","news_ids":[1]}'
        outlook=parse_news_outlook(content,{'reference_price':100.0},[{'id':1}])
        self.assertEqual(outlook['estimated_close'],101.25)
        self.assertEqual(outlook['direction'],'up')
        self.assertAlmostEqual(outlook['change_pct'],1.25)
    def test_news_outlook_rejects_unknown_citations(self):
        content='{"estimated_close":101,"summary":"Headline [9]","historical_context":"Past moves were mixed.","news_ids":[9]}'
        with self.assertRaises(ValueError):
            parse_news_outlook(content,{'reference_price':100.0},[{'id':1}])
    def test_report_freshness_uses_30_minute_cutoff(self):
        now=datetime(2026,12,10,12,30,tzinfo=timezone.utc)
        fresh={'generated_utc':(now-timedelta(minutes=29,seconds=59)).isoformat()}
        expired={'generated_utc':(now-timedelta(minutes=30)).isoformat()}
        future={'generated_utc':(now+timedelta(seconds=1)).isoformat()}
        self.assertTrue(report_is_fresh(fresh,now))
        self.assertFalse(report_is_fresh(expired,now))
        self.assertFalse(report_is_fresh(future,now))
        self.assertFalse(report_is_fresh({'generated_utc':'not-a-timestamp'},now))
    def test_report_reuse_depends_only_on_30_minute_age(self):
        now=datetime(2026,12,10,12,30,tzinfo=timezone.utc)
        report={'generated_utc':now.isoformat(),'news_outlook':None}
        self.assertTrue(report_is_fresh(report,now))
        expired={'generated_utc':(now-timedelta(minutes=30)).isoformat(),'news_outlook':None}
        self.assertFalse(report_is_fresh(expired,now))
    def test_tickers(self):
        self.assertEqual(parse_symbols('nvda, AMD NVDA'),['NVDA','AMD'])
        self.assertEqual(parse_symbols('shop, RY SHOP', 'Canada'), ['SHOP', 'RY'])
        self.assertEqual(parse_symbols('reliance, INFY', 'India'), ['RELIANCE', 'INFY'])
        with self.assertRaises(ValueError): parse_symbols('../NVDA')
    def test_bitcoin_alias_resolves_to_yahoo_usd_pair(self):
        self.assertEqual(market_data_symbol('BTC'), 'BTC-USD')
        self.assertEqual(market_data_symbol(' btc '), 'BTC-USD')
        self.assertEqual(market_data_symbol('BTC-USD'), 'BTC-USD')
        self.assertEqual(market_data_symbol('AAPL'), 'AAPL')
        self.assertEqual(market_data_symbol('SHOP', 'Canada'), 'SHOP.TO')
        self.assertEqual(market_data_symbol('shop.to', 'Canada'), 'SHOP.TO')
        self.assertEqual(market_data_symbol('RELIANCE', 'India'), 'RELIANCE.NS')
        self.assertEqual(market_data_symbol('infy.ns', 'India'), 'INFY.NS')
    @patch('yfinance.Search')
    def test_company_lookup_filters_to_selected_market(self, search):
        search.return_value = SimpleNamespace(quotes=[
            {'symbol': 'SHOP', 'quoteType': 'EQUITY', 'shortname': 'Shopify Inc.', 'exchange': 'NMS'},
            {'symbol': 'SHOP.TO', 'quoteType': 'EQUITY', 'shortname': 'Shopify Inc.', 'exchange': 'TOR'},
            {'symbol': 'INFY.NS', 'quoteType': 'EQUITY', 'shortname': 'Infosys Ltd.', 'exchange': 'NSI'},
        ])
        canada = lookup_tickers('Shopify', 'Canada')
        india = lookup_tickers('Infosys', 'India')
        self.assertEqual(canada, [{
            'symbol': 'SHOP', 'data_symbol': 'SHOP.TO',
            'name': 'Shopify Inc.', 'exchange': 'TOR',
        }])
        self.assertEqual(india, [{
            'symbol': 'INFY', 'data_symbol': 'INFY.NS',
            'name': 'Infosys Ltd.', 'exchange': 'NSI',
        }])
    def test_earnings_context_includes_last_and_next_quarter(self):
        dates = pd.to_datetime(['2026-12-01', '2027-01-20'], utc=True)
        earnings = pd.DataFrame({
            'Reported EPS': [1.25, np.nan],
            'EPS Estimate': [1.10, 1.30],
            'Surprise(%)': [13.64, np.nan],
        }, index=dates)
        quarterly_income = pd.DataFrame(
            {pd.Timestamp('2026-09-30'): [25_000_000.0, 3_000_000.0]},
            index=['Total Revenue', 'Net Income'],
        )
        revenue_estimates = pd.DataFrame({'avg': [28_000_000.0]}, index=['+1q'])
        ticker = SimpleNamespace(
            get_earnings_dates=lambda limit: earnings,
            quarterly_income_stmt=quarterly_income,
            get_revenue_estimate=lambda: revenue_estimates,
        )
        result = earnings_context(ticker, datetime(2026, 12, 10, tzinfo=timezone.utc))
        self.assertEqual(result['version'], 4)
        self.assertEqual(result['last']['date'][:10], '2026-12-01')
        self.assertAlmostEqual(result['last']['reported_eps'], 1.25)
        self.assertAlmostEqual(result['last']['estimated_eps'], 1.10)
        self.assertAlmostEqual(result['last']['surprise_pct'], 13.64)
        self.assertEqual(result['next']['date'][:10], '2027-01-20')
        self.assertEqual(result['next']['days_until'], 41)
        self.assertAlmostEqual(result['next']['estimated_eps'], 1.30)
        self.assertAlmostEqual(result['last']['revenue'], 25_000_000.0)
        self.assertAlmostEqual(result['last']['net_profit'], 3_000_000.0)
        self.assertAlmostEqual(result['next']['revenue_estimate'], 28_000_000.0)
    def test_earnings_context_uses_financial_statement_when_past_dates_missing(self):
        quarterly_income = pd.DataFrame(
            {pd.Timestamp('2026-09-30'): [2_500_000_000.0, 320_000_000.0]},
            index=['Total Revenue', 'Net Income'],
        )
        ticker = SimpleNamespace(
            get_earnings_dates=lambda limit: pd.DataFrame(),
            quarterly_income_stmt=quarterly_income,
            get_revenue_estimate=lambda: pd.DataFrame(),
        )
        result = earnings_context(ticker, datetime(2026, 12, 10, tzinfo=timezone.utc))
        self.assertEqual(result['last']['date'][:10], '2026-09-30')
        self.assertAlmostEqual(result['last']['revenue'], 2_500_000_000.0)
        self.assertAlmostEqual(result['last']['net_profit'], 320_000_000.0)
    def test_crypto_history_without_adjusted_close_uses_close(self):
        history = pd.DataFrame({'Close': [42000.0, 43000.0], 'Volume': [1.0, 2.0]})
        prepared = ensure_adjusted_close(history)
        self.assertEqual(prepared['Adj Close'].tolist(), [42000.0, 43000.0])
    def test_percentage_change_requires_enough_history(self):
        self.assertIsNone(percentage_change([100], 1))
        self.assertAlmostEqual(percentage_change([100, 110], 1), 10)
    def test_hourly_scenario_uses_recent_hourly_returns(self):
        hourly = pd.DataFrame({'Close': 100 * 1.001 ** np.arange(80)})
        scenario = hourly_scenario(hourly, 200)
        self.assertAlmostEqual(scenario['median'], 200.2)
        self.assertEqual(scenario['observations'], 79)
    def test_hourly_scenario_needs_enough_bars(self):
        self.assertIsNone(hourly_scenario(pd.DataFrame({'Close': [100] * 24}), 100))
    def test_options_expected_move_uses_nearest_at_money_pair(self):
        calls = pd.DataFrame([
            {'strike': 95, 'bid': 8, 'ask': 9, 'lastPrice': 8.5, 'impliedVolatility': .3},
            {'strike': 100, 'bid': 4, 'ask': 6, 'lastPrice': 5, 'impliedVolatility': .25},
        ])
        puts = pd.DataFrame([
            {'strike': 100, 'bid': 3, 'ask': 5, 'lastPrice': 4, 'impliedVolatility': .28},
        ])
        ticker = SimpleNamespace(
            options=['2026-12-18'],
            option_chain=lambda expiry: SimpleNamespace(calls=calls, puts=puts),
        )
        result = options_expected_move(ticker, 100, datetime(2026, 12, 11, tzinfo=timezone.utc))
        self.assertEqual(result['expiration'], '2026-12-18')
        self.assertAlmostEqual(result['expected_move_dollars'], 9)
        self.assertAlmostEqual(result['expected_move_pct'], 9)

if __name__=='__main__': unittest.main()
