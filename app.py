import json
import os
import streamlit as st
from agent import (
    REPORTS,
    analyze,
    market_data_symbol,
    news_mentions_symbol,
    parse_symbols,
    report_is_fresh,
    save_report,
)
from monitor import evaluate

st.set_page_config(page_title='Stock intelligence', page_icon=':material/monitoring:', layout='wide')


@st.cache_data(ttl=60)
def load_latest_reports():
    latest = {}
    if not REPORTS.exists():
        return latest
    for path in sorted(REPORTS.glob('*.json'), reverse=True):
        try:
            report = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        symbol = str(report.get('symbol', '')).upper()
        if symbol and symbol not in latest and isinstance(report.get('metrics'), dict):
            old_news = report.get('news', [])
            if isinstance(old_news, list):
                related_news = [
                    item for item in old_news
                    if isinstance(item, dict)
                    and news_mentions_symbol(
                        item,
                        report.get('data_symbol', market_data_symbol(symbol)),
                        report.get('company_names', ()),
                    )
                ]
                if len(related_news) != len(old_news):
                    report['ai'] = None
                    report['news_outlook'] = None
                    report.setdefault('warnings', []).append(
                        'Saved AI analysis was cleared because older headlines included unrelated stocks. Re-analyze for a current news-based estimate.'
                    )
                report['news'] = related_news
            latest[symbol] = report
    return latest


st.title('Stock intelligence', icon=':material/monitoring:')
st.caption('US equities · latest completed session · research context, not trading advice')
try:
    ollama_base_url = st.secrets.get('OLLAMA_BASE_URL', os.getenv('OLLAMA_BASE_URL'))
    ollama_api_key = st.secrets.get('OLLAMA_API_KEY', os.getenv('OLLAMA_API_KEY'))
except Exception:
    ollama_base_url = os.getenv('OLLAMA_BASE_URL')
    ollama_api_key = os.getenv('OLLAMA_API_KEY')
ollama_base_url = ollama_base_url or 'http://127.0.0.1:11434'
is_ollama_cloud = ollama_base_url.rstrip('/').casefold() == 'https://ollama.com'
default_model = 'gemma4:31b' if is_ollama_cloud else 'qwen2.5:7b'
user_agent = st.context.headers.get('User-Agent', '').casefold()
mobile_default = any(token in user_agent for token in ('android', 'iphone', 'ipad', 'mobile'))
view_mode = 'Mobile' if mobile_default else 'Desktop'
mobile_results_active = st.session_state.get('mobile_results_active', False)
with st.sidebar:
    if view_mode == 'Desktop':
        stocks = st.text_input('Watchlist', 'NVDA, AMD, MSFT, GOOGL', key='desktop_watchlist')
        enabled = st.checkbox(
            'Use local Ollama for news-based estimate',
            value=False,
            key='desktop_ai_enabled',
            help='Local runs use Ollama on this computer. Streamlit Cloud needs a remotely reachable Ollama server configured in app secrets.',
        )
        model = st.text_input(
            'Ollama model name',
            default_model,
            disabled=not enabled,
            key='desktop_ollama_model',
            help='For Ollama Cloud, use a direct API model name listed by Ollama (for example, gemma4:31b). Local Ollama can use a locally available model such as qwen2.5:7b.',
        )
        desktop_run = st.button('Analyze watchlist', type='primary', icon=':material/refresh:', width='stretch')
        st.caption('For Streamlit Cloud, configure OLLAMA_BASE_URL in app secrets to point to a remote Ollama server. Otherwise, only historical context is shown.')
    else:
        stocks = st.session_state.get('mobile_watchlist', 'NVDA, AMD, MSFT, GOOGL')
        enabled = st.session_state.get('mobile_ai_enabled', False)
        model = st.session_state.get('mobile_ollama_model', default_model)
        desktop_run = False

if view_mode == 'Mobile':
    mobile_run = False
    if mobile_results_active:
        stocks = st.session_state.get('mobile_watchlist', 'NVDA, AMD, MSFT, GOOGL')
        if st.button('Edit watchlist', icon=':material/edit:', width='stretch'):
            st.session_state['mobile_results_active'] = False
            st.rerun()
    else:
        st.subheader('Your watchlist')
        st.session_state.setdefault('mobile_watchlist', 'NVDA, AMD, MSFT, GOOGL')
        st.session_state.setdefault('mobile_ai_enabled', False)
        st.session_state.setdefault('mobile_ollama_model', default_model)
        stocks = st.text_input(
            'Stock symbols',
            key='mobile_watchlist',
            help='Enter ticker symbols separated by commas.',
        )
        enabled = st.toggle(
            'Use Ollama for news-based estimate',
            key='mobile_ai_enabled',
            help='Requires a reachable Ollama server. Configure OLLAMA_BASE_URL in Streamlit Cloud secrets.',
        )
        model = st.text_input(
            'Ollama model name',
            key='mobile_ollama_model',
            disabled=not enabled,
            help='For Ollama Cloud use a direct API model name, such as gemma4:31b.',
        )
        mobile_run = st.button(
            'Analyze watchlist',
            type='primary',
            icon=':material/analytics:',
            width='stretch',
        )
    run = mobile_run
else:
    run = desktop_run

try:
    symbols = parse_symbols(stocks)
except ValueError as exc:
    symbols = []
    st.error(str(exc))

reports = load_latest_reports()
reports.update(st.session_state.get('reports_by_symbol', {}))
for symbol, report in reports.items():
    old_news = report.get('news', [])
    if isinstance(old_news, list):
        related_news = [
            item for item in old_news
            if isinstance(item, dict)
            and news_mentions_symbol(
                item,
                report.get('data_symbol', market_data_symbol(symbol)),
                report.get('company_names', ()),
            )
        ]
        if len(related_news) != len(old_news):
            report['ai'] = None
            report['news_outlook'] = None
        report['news'] = related_news
failures = {}
if run and symbols:
    reused_symbols = []
    refreshed_symbols = []
    for symbol in symbols:
        existing_report = reports.get(symbol)
        expected_data_symbol = market_data_symbol(symbol)
        stored_data_symbol = (
            existing_report.get('data_symbol', existing_report.get('symbol'))
            if existing_report else None
        )
        if (
            existing_report
            and stored_data_symbol == expected_data_symbol
            and report_is_fresh(existing_report)
        ):
            reused_symbols.append(symbol)
            continue
        with st.spinner(f'Analyzing {symbol}…'):
            try:
                report = analyze(
                    symbol,
                    model if enabled else None,
                    ollama_base_url=ollama_base_url,
                    ollama_api_key=ollama_api_key,
                )
                save_report(report)
                reports[symbol] = report
                refreshed_symbols.append(symbol)
            except Exception as exc:
                failures[symbol] = str(exc)
    st.session_state['reports_by_symbol'] = reports
    if view_mode == 'Mobile':
        st.session_state['mobile_results_active'] = True
        mobile_results_active = True
    if reused_symbols:
        st.caption(f"Reused reports less than 30 minutes old: {', '.join(reused_symbols)}")
    if refreshed_symbols:
        st.caption(f"Fetched fresh reports: {', '.join(refreshed_symbols)}")

if symbols:
    if st.session_state.get('news_symbol') not in symbols:
        st.session_state['news_symbol'] = symbols[0]

if symbols and view_mode == 'Mobile' and mobile_results_active:
    st.subheader('Analysis results', icon=':material/phone_iphone:')
    mobile_symbol = st.selectbox('Choose a stock', symbols, key='mobile_stock')
    mobile_report = reports.get(mobile_symbol)
    if mobile_report:
        metrics = mobile_report['metrics']
        st.caption(f"Last completed close · {mobile_report.get('price_session', 'date unavailable')}")
        st.metric(
            'Latest available price',
            f"${metrics.get('latest_price', metrics['reference_price']):,.2f}",
            f"vs. completed close ${metrics['reference_price']:,.2f}",
        )
        quick_metrics = st.columns(2)
        quick_metrics[0].metric('5-day change', f"{metrics['five_day_return_pct']:+.2f}%")
        quick_metrics[1].metric('RSI momentum', f"{metrics['rsi']:.1f} / 100")

        outlook = mobile_report.get('news_outlook')
        if outlook:
            forecast_change = outlook['estimated_close'] - metrics['reference_price']
            forecast_delta = (
                f"${forecast_change:+,.2f} ({outlook['change_pct']:+.2f}%) vs. last close"
            )
            st.subheader('News-based next-day estimate', icon=':material/auto_awesome:')
            st.metric(
                'Estimated closing price',
                f"${outlook['estimated_close']:,.2f}",
                forecast_delta,
                border=True,
            )
            st.write(f"**Why:** {outlook['summary']}")
            st.caption('Experimental estimate, not a reliable or validated forecast.')

            cited_ids = [str(item_id) for item_id in outlook.get('news_ids', [])]
            cited_headlines = {
                str(item.get('id')): item
                for item in mobile_report.get('news', [])
                if item.get('id') is not None
            }
            st.markdown('**Headlines used**')
            if cited_headlines:
                for item_id in cited_ids:
                    item = cited_headlines.get(item_id)
                    if item:
                        st.markdown(f"- **[{item_id}] {item['title']}**")
                    else:
                        st.caption(f'Headline [{item_id}] was cited but is no longer in the current news feed.')
            elif cited_ids:
                for item_id in cited_ids:
                    st.caption(f'Headline [{item_id}] was cited but is no longer in the current news feed.')
            else:
                st.caption('The model did not return any headline references.')
        else:
            if not mobile_report.get('news'):
                st.info(
                    f'No recent headlines matched {mobile_symbol}, so there is no news-based estimate to show.',
                    icon=':material/info:',
                )
            else:
                st.info(
                    'A news-based estimate was not produced. Check the warnings below, then press Analyze watchlist to retry Ollama.',
                    icon=':material/info:',
                )
            for warning in mobile_report.get('warnings', []):
                st.warning(warning)

        day_scenario = metrics['horizons']['1']
        st.markdown('**Possible next-day price range from past moves**')
        st.metric(
            'Lower-side example',
            f"${day_scenario['low']:,.2f}",
            f"${day_scenario['low'] - metrics['reference_price']:+,.2f} from last close",
        )
        st.metric(
            'Middle historical result',
            f"${day_scenario['median']:,.2f}",
            f"{day_scenario['median_return_pct']:+.2f}% from last close",
        )
        st.metric(
            'Upper-side example',
            f"${day_scenario['high']:,.2f}",
            f"${day_scenario['high'] - metrics['reference_price']:+,.2f} from last close",
        )
        st.caption('These are historical examples, not limits or guaranteed predictions.')

        st.subheader(f'{mobile_symbol} news', icon=':material/newspaper:')
        news_items = mobile_report.get('news', [])
        if news_items:
            with st.container(height=480, border=True):
                for item in news_items:
                    st.markdown(f"**{item['title']}**")
                    st.caption(f"[{item['id']}] {item['source']} · {item['published'][:10]}")
                    if item.get('summary'):
                        st.write(item['summary'])
                    if item.get('url'):
                        st.link_button(
                            'Open article', item['url'],
                            icon=':material/open_in_new:', width='stretch',
                        )
        else:
            st.info(f'No recent headlines matched {mobile_symbol}.')

        with st.expander('More analysis and signals'):
            st.write(
                f"20-day average: ${metrics['ma20']:,.2f}. "
                f"50-day average: ${metrics['ma50']:,.2f}. "
                f"20-day price swings: {metrics['volatility_annualized_pct']:.1f}% annualized."
            )
            for flag in metrics['flags']:
                st.warning(flag)
            if not metrics['flags']:
                st.caption('No configured technical flags detected.')
            for event in evaluate(mobile_report):
                if event['direction'] == 'down':
                    st.warning(event['message'])
                else:
                    st.success(event['message'])
            if mobile_report.get('ai'):
                st.markdown('**AI analysis**')
                st.markdown(mobile_report['ai'])
            for warning in mobile_report.get('warnings', []):
                st.warning(warning)
            st.download_button(
                'Download JSON report',
                json.dumps(mobile_report, indent=2),
                file_name=f'{mobile_symbol}_report.json',
                mime='application/json',
                key=f'mobile_download_{mobile_symbol}',
                icon=':material/download:',
                width='stretch',
            )
    else:
        st.info(f'No saved report for {mobile_symbol} yet. Use Analyze watchlist in the sidebar.')

if symbols and view_mode == 'Desktop':
    overview, news_panel = st.columns([2.15, 1], gap='large')
    with overview:
        st.subheader('Watchlist overview', icon=':material/leaderboard:')
        stock_label = 'stock' if len(symbols) == 1 else 'stocks'
        available_reports = sum(symbol in reports for symbol in symbols)
        if available_reports == 0:
            st.info(
                f'{len(symbols)} {stock_label} selected. No report is loaded yet. '
                'Select Analyze watchlist in the sidebar to fetch prices and news.',
                icon=':material/query_stats:',
            )
        else:
            report_label = 'report' if available_reports == 1 else 'reports'
            st.caption(
                f'{available_reports} saved {report_label} for {len(symbols)} {stock_label}. '
                'Select Analyze watchlist to fetch missing data or refresh reports older than 30 minutes.'
            )
        st.caption('Estimated closes are simple references from past price changes, not dependable predictions.')
        for symbol in symbols:
            report = reports.get(symbol)
            with st.container(border=True):
                st.markdown(f'### {symbol}')
                if report:
                    metrics = report['metrics']
                    st.caption(f"Completed close · {report.get('price_session', 'date unavailable')}")
                    metric_cols = st.columns(4)
                    metric_cols[0].metric(
                        'Latest available price',
                        f"${metrics.get('latest_price', metrics['reference_price']):,.2f}",
                        f"vs. close ${metrics['reference_price']:,.2f}",
                    )
                    metric_cols[1].metric('Change over 5 days', f"{metrics['five_day_return_pct']:+.2f}%")
                    metric_cols[2].metric(
                        'Momentum (RSI)',
                        f"{metrics['rsi']:.1f} / 100",
                        help='RSI compares recent upward and downward price moves. It describes momentum; it does not predict the next price.',
                    )
                    metric_cols[3].metric(
                        'Price swings (20 days)',
                        f"{metrics['volatility_annualized_pct']:.1f}%",
                        help='Annualized historical volatility. A higher number means larger recent price swings, not a direction.',
                    )
                    outlook = report.get('news_outlook')
                    if outlook:
                        estimate = outlook['estimated_close']
                        change = estimate - metrics['reference_price']
                        if change > 0:
                            move = f"about ${change:,.2f} higher ({outlook['change_pct']:+.2f}%)"
                        elif change < 0:
                            move = f"about ${abs(change):,.2f} lower ({outlook['change_pct']:+.2f}%)"
                        else:
                            move = 'about unchanged (0.00%)'
                        references = ', '.join(f"[{item_id}]" for item_id in outlook['news_ids'])
                        message = (
                            f"**Next trading session close: ${estimate:,.2f}**\n\n"
                            f"That is {move} than the last close of ${metrics['reference_price']:,.2f}.\n\n"
                            f"**Why:** {outlook['summary']}\n\n"
                            f"**Historical context:** {outlook['historical_context']}\n\n"
                            f"**Headlines used:** {references}\n\n"
                            'Experimental AI estimate, not a reliable or validated forecast.'
                        )
                        if outlook['direction'] == 'up':
                            st.success(message, icon=':material/trending_up:')
                        elif outlook['direction'] == 'down':
                            st.error(message, icon=':material/trending_down:')
                        else:
                            st.info(message, icon=':material/trending_flat:')
                        cited_ids = [str(item_id) for item_id in outlook.get('news_ids', [])]
                        cited_headlines = {
                            str(item.get('id')): item
                            for item in report.get('news', [])
                            if item.get('id') is not None
                        }
                        st.markdown('**Headlines used**')
                        if cited_ids:
                            for item_id in cited_ids:
                                item = cited_headlines.get(item_id)
                                if item:
                                    st.markdown(f"- **[{item_id}] {item['title']}**")
                                else:
                                    st.caption(f'Headline [{item_id}] was cited but is no longer in the current news feed.')
                        else:
                            st.caption('The model did not return any headline references.')
                    else:
                        st.info(
                            'News-based estimate was not produced. Check that the Ollama option is enabled and that this ticker has matched recent headlines. '
                            'For Ollama Cloud, use a Cloud API model name and confirm your account has Cloud API access. '
                            'Historical scenarios are still available below.',
                            icon=':material/info:',
                        )
                        for warning in report.get('warnings', []):
                            st.warning(warning)
                    day_scenario = metrics['horizons']['1']
                    st.markdown('**Next-day price scenarios from past daily moves**')
                    scenario_cols = st.columns(3)
                    scenario_cols[0].metric(
                        'Lower-side scenario',
                        f"${day_scenario['low']:,.2f}",
                        f"-${metrics['reference_price'] - day_scenario['low']:,.2f} from last close",
                        help='10th percentile of recent historical one-day returns. About 10% of sampled past outcomes were lower; this is not a floor.',
                    )
                    scenario_cols[1].metric(
                        'Middle historical result',
                        f"${day_scenario['median']:,.2f}",
                        f"{day_scenario['median_return_pct']:+.2f}% from last close",
                        help='Median of recent historical one-day returns. This is not a forecast.',
                    )
                    scenario_cols[2].metric(
                        'Upper-side scenario',
                        f"${day_scenario['high']:,.2f}",
                        f"+${day_scenario['high'] - metrics['reference_price']:,.2f} from last close",
                        help='90th percentile of recent historical one-day returns. About 10% of sampled past outcomes were higher; this is not a ceiling.',
                    )
                    st.caption(
                        f"Past 252 one-day return windows: the middle 80% fell between "
                        f"${day_scenario['low']:,.2f} and ${day_scenario['high']:,.2f}. "
                        'Actual moves can fall outside this range, especially after major news.'
                    )
                else:
                    st.caption('No saved metrics yet. Analyze the watchlist to load this stock.')
                    metric_cols = st.columns(4)
                    for column, label in zip(metric_cols, ('Close', '5-session return', 'RSI (14)', '20-session volatility')):
                        column.metric(label, '—')
                if symbol in failures:
                    st.warning(f"Latest analysis failed: {failures[symbol]}")

    with news_panel:
        st.subheader('Stock news', icon=':material/newspaper:')
        news_symbol = st.selectbox('Headlines for', symbols, key='news_symbol')
        news_report = reports.get(news_symbol)
        if news_report:
            st.caption(f"{len(news_report.get('news', []))} related headlines · last 7 days")
        else:
            st.caption('Headlines appear after a stock report is available.')
        with st.container(height=680, border=True):
            if news_report and news_report.get('news'):
                for item in news_report['news']:
                    st.markdown(f"**{item['title']}**")
                    st.caption(f"[{item['id']}] {item['source']} · {item['published'][:10]}")
                    if item.get('summary'):
                        st.write(item['summary'])
                    if item.get('url'):
                        st.link_button('Open source', item['url'], icon=':material/open_in_new:', width='stretch')
                    st.space('small')
            else:
                st.info(f'No recent headlines specifically matched {news_symbol}.')

    st.subheader('Analysis details')
    for symbol in symbols:
        report = reports.get(symbol)
        if not report:
            continue
        with st.expander(f"{symbol} · scenarios and signals"):
            metrics = report['metrics']
            st.markdown('**Estimated closes from past price changes**')
            estimate_cols = st.columns(2)
            for column, horizon_key, label in zip(
                estimate_cols,
                ('1', '5'),
                ('Next trading day', 'Next 5 trading days'),
            ):
                horizon = metrics['horizons'][horizon_key]
                column.metric(
                    label,
                    f"${horizon['median']:,.2f}",
                    f"{horizon['median_return_pct']:+.2f}% vs. last close",
                )
                column.caption(
                    f"Middle result: ${horizon['median']:,.2f}. Lower-side scenario: ${horizon['low']:,.2f} "
                    f"(${horizon['low'] - metrics['reference_price']:+,.2f}); upper-side scenario: "
                    f"${horizon['high']:,.2f} (${horizon['high'] - metrics['reference_price']:+,.2f}). "
                    f"These are the 10th and 90th percentiles of {horizon['observations']} past price-change windows. "
                    f"Historically, moves of {horizon['threshold_pct']:.0f}% or more occurred "
                    f"{horizon['sharp_decline_frequency_pct']:.1f}% down and "
                    f"{horizon['sharp_rise_frequency_pct']:.1f}% up. These are historical counts, not odds."
                )
            st.caption('These values describe past price movement, not the maximum possible move or a reliable forecast. News, earnings, and market shocks can push prices outside them.')
            st.markdown('**Recent price signals**')
            st.write(
                f"The last close was ${metrics['adjusted_close']:,.2f}. "
                f"The 20-day average was ${metrics['ma20']:,.2f}; the 50-day average was ${metrics['ma50']:,.2f}."
            )
            for flag in metrics['flags']:
                st.warning(flag)
            if not metrics['flags']:
                st.caption('No configured technical flags detected; this does not mean the stock is safe.')
            for event in evaluate(report):
                if event['direction'] == 'down':
                    st.warning(event['message'])
                else:
                    st.success(event['message'])
            st.caption('Momentum watch signals are heuristic screens, not validated predictions.')
            if report.get('ai'):
                st.markdown('**AI news and scenario analysis**')
                st.markdown(report['ai'])
            else:
                st.caption('No local AI analysis available.')
            for warning in report.get('warnings', []):
                st.warning(warning)
            st.download_button(
                'Download JSON report',
                json.dumps(report, indent=2),
                file_name=f'{symbol}_report.json',
                mime='application/json',
                key=f'download_{symbol}',
                icon=':material/download:',
            )
