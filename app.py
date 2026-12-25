import json
import os
import altair as alt
import pandas as pd
import streamlit as st
from agent import (
    MARKETS,
    REPORTS,
    analyze,
    lookup_tickers,
    market_data_symbol,
    news_mentions_symbol,
    parse_symbols,
    report_is_fresh,
    save_report,
)
from monitor import evaluate
from movers import load_latest_movers
from research_candidates import load_latest_research
from visitors import record_daily_request

st.set_page_config(page_title='Stock Intelligence', page_icon=':material/monitoring:', layout='wide')

CURRENCY_SYMBOLS = {'US': '$', 'Canada': 'C$', 'India': '₹'}


def format_money(value, market='US', signed=False):
    """Format a price in the currency of the selected exchange."""
    symbol = CURRENCY_SYMBOLS.get(market, '$')
    number = f'{float(value):+,.2f}' if signed else f'{float(value):,.2f}'
    return f'{symbol}{number}'


def format_large_money(value, market='US'):
    """Format company-scale financial values in millions or billions."""
    value = float(value)
    symbol = CURRENCY_SYMBOLS.get(market, '$')
    sign = '-' if value < 0 else ''
    magnitude = abs(value)
    if magnitude >= 1_000_000_000:
        return f'{sign}{symbol}{magnitude / 1_000_000_000:.2f}B'
    if magnitude >= 1_000_000:
        return f'{sign}{symbol}{magnitude / 1_000_000:.2f}M'
    return format_money(value, market)


@st.cache_data(ttl='1h', max_entries=100, show_spinner=False)
def lookup_company_tickers(query, market):
    """Cache bounded company-name searches instead of repeating provider calls."""
    return lookup_tickers(query, market)


def resolve_watchlist_symbols(text, market):
    """Resolve comma-separated ticker symbols or company names for analysis."""
    entries = [item.strip() for item in text.replace('\n', ',').split(',') if item.strip()]
    symbols, resolved_names, unresolved = [], [], []
    for entry in entries:
        # Short, all-capital entries are treated as normal ticker symbols. Longer
        # entries such as RELIANCE are looked up so a company name also works.
        if entry == entry.upper() and len(entry) <= 5:
            try:
                symbols.extend(parse_symbols(entry, market))
                continue
            except ValueError:
                pass
        try:
            matches = lookup_company_tickers(entry, market)
        except Exception:
            unresolved.append(f'{entry} (lookup temporarily unavailable)')
            continue
        if not matches:
            unresolved.append(entry)
            continue
        normalized_entry = entry.upper()
        selected = next(
            (
                item for item in matches
                if normalized_entry in {item['symbol'].upper(), item['data_symbol'].upper()}
            ),
            matches[0],
        )
        symbols.append(selected['symbol'])
        if selected['symbol'].casefold() != entry.casefold():
            resolved_names.append(f"{entry} → {selected['symbol']}")
    return list(dict.fromkeys(symbols)), resolved_names, unresolved


def render_ticker_lookup(market, watchlist_key):
    """Render the separate company-name ticker finder."""
    result_key = f'ticker_lookup_results_{market}_{watchlist_key}'
    error_key = f'ticker_lookup_error_{market}_{watchlist_key}'
    with st.expander('Find ticker', icon=':material/search:'):
        st.caption('Enter a company name to find its stock ticker, then select Add.')
        with st.form(f'ticker_lookup_form_{market}_{watchlist_key}', border=False):
            query = st.text_input(
                'Company name',
                key=f'ticker_lookup_query_{market}_{watchlist_key}',
                placeholder='Enter company name, e.g. Nvidia',
            )
            search = st.form_submit_button('Search', icon=':material/search:')
        if search:
            if len(query.strip()) < 2:
                st.session_state[result_key] = []
                st.session_state[error_key] = 'Enter at least two letters of a company name.'
            else:
                try:
                    st.session_state[result_key] = lookup_company_tickers(query, market)
                    st.session_state[error_key] = ''
                except Exception:
                    st.session_state[result_key] = []
                    st.session_state[error_key] = 'Ticker lookup is temporarily unavailable. Try again shortly.'
        if error := st.session_state.get(error_key):
            st.warning(error)
        for item in st.session_state.get(result_key, []):
            name_column, use_column = st.columns([3, 1], vertical_alignment='center')
            name_column.markdown(f"**{item['symbol']}** · {item['name']}")
            if item.get('exchange'):
                name_column.caption(item['exchange'])
            if use_column.button(
                'Add',
                key=f"add_ticker_{market}_{watchlist_key}_{item['data_symbol']}",
                icon=':material/add:',
            ):
                st.session_state['ticker_lookup_pending'] = (watchlist_key, item['symbol'])
                st.rerun()


def apply_watchlist_suggestion(watchlist_key, symbol):
    """Replace the active watchlist entry before its text widget is rendered."""
    current_text = str(st.session_state.get(watchlist_key, ''))
    prefix = current_text.replace('\n', ',').rsplit(',', 1)[0].strip()
    st.session_state[watchlist_key] = f'{prefix}, {symbol}' if prefix else symbol


def render_watchlist_suggestions(market, watchlist_key, text):
    """Offer a ticker replacement for the final comma-separated watchlist entry."""
    lookup_text = text.replace('\n', ',').rsplit(',', 1)[-1].strip()
    if len(lookup_text) < 2:
        return
    try:
        matches = lookup_company_tickers(lookup_text, market)
    except Exception:
        return
    if not matches:
        return
    if lookup_text.upper() in {
        value
        for item in matches
        for value in (item['symbol'].upper(), item['data_symbol'].upper())
    }:
        return
    selected = st.selectbox(
        'Possible companies',
        options=matches,
        index=None,
        placeholder='Select the company you mean',
        format_func=lambda item: (
            f"{item['name']} ({item['symbol']})"
            + (f" · {item['exchange']}" if item.get('exchange') else '')
        ),
        key=f'watchlist_suggestion_{market}_{watchlist_key}',
    )
    if selected:
        st.button(
            'Use selected company',
            key=f'use_watchlist_suggestion_{market}_{watchlist_key}',
            icon=':material/add:',
            width='stretch',
            on_click=apply_watchlist_suggestion,
            args=(watchlist_key, selected['symbol']),
        )


@st.cache_data(ttl=60)
def load_latest_reports(selected_market):
    latest = {}
    if not REPORTS.exists():
        return latest
    for path in sorted(REPORTS.glob('*.json'), reverse=True):
        try:
            report = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        symbol = str(report.get('symbol', '')).upper()
        if (
            symbol
            and report.get('market', 'US') == selected_market
            and symbol not in latest
            and isinstance(report.get('metrics'), dict)
        ):
            old_news = report.get('news', [])
            if isinstance(old_news, list):
                related_news = [
                    item for item in old_news
                    if isinstance(item, dict)
                    and news_mentions_symbol(
                        item,
                    report.get('data_symbol', market_data_symbol(symbol, report.get('market', 'US'))),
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


def render_research_context(report, symbol):
    """Render research inputs without turning them into a trading recommendation."""
    research = report.get('research', {})
    if not research:
        return
    metrics = report['metrics']
    report_market = report.get('market', 'US')
    st.markdown('**Research context and uncertainty**')
    st.caption('These inputs help frame what to investigate. They are not a buy, sell, or price prediction.')
    earnings = research.get('earnings') or {}
    # Preserve the display of reports saved before last-quarter earnings was added.
    next_earnings = earnings if earnings.get('date') else earnings.get('next')
    last_earnings = earnings.get('last')
    earnings_columns = st.columns(2)
    if last_earnings:
        reported_eps = last_earnings.get('reported_eps')
        estimate_eps = last_earnings.get('estimated_eps')
        surprise = last_earnings.get('surprise_pct')
        eps_delta = (
            f"Reported EPS {format_money(reported_eps, report_market)}"
            if reported_eps is not None else 'Reported EPS unavailable'
        )
        earnings_columns[0].metric('Last reported quarter', last_earnings['date'][:10], eps_delta)
        if estimate_eps is not None:
            earnings_columns[0].caption(
                f"EPS estimate: {format_money(estimate_eps, report_market)}"
            )
        if surprise is not None:
            earnings_columns[0].caption(f"EPS surprise: {surprise:+.1f}%")
        if last_earnings.get('revenue') is not None:
            earnings_columns[0].markdown(
                f"**Revenue:** {format_large_money(last_earnings['revenue'], report_market)}"
            )
        else:
            earnings_columns[0].caption('Revenue: Unavailable from the provider')
        if last_earnings.get('net_profit') is not None:
            earnings_columns[0].markdown(
                f"**Net profit:** {format_large_money(last_earnings['net_profit'], report_market)}"
            )
        else:
            earnings_columns[0].caption('Net profit: Unavailable from the provider')
    else:
        earnings_columns[0].metric('Last reported quarter', 'Unavailable')
    if next_earnings:
        earnings_columns[1].metric(
            'Next quarter earnings',
            next_earnings['date'][:10],
            f"{next_earnings.get('days_until', 0)} days away",
        )
        if next_earnings.get('estimated_eps') is not None:
            earnings_columns[1].markdown(
                f"**EPS estimate:** {format_money(next_earnings['estimated_eps'], report_market)}"
            )
        else:
            earnings_columns[1].caption('EPS estimate: Unavailable from the provider')
        if next_earnings.get('revenue_estimate') is not None:
            earnings_columns[1].markdown(
                f"**Revenue estimate:** {format_large_money(next_earnings['revenue_estimate'], report_market)}"
            )
        else:
            earnings_columns[1].caption('Revenue estimate: Unavailable from the provider')
    else:
        earnings_columns[1].metric('Next quarter earnings', 'Unavailable')

    context_columns = st.columns(2)
    option_move = research.get('options_expected_move')
    if option_move:
        context_columns[0].metric(
            f"Options move to {option_move['expiration']}",
            f"±{format_money(option_move['expected_move_dollars'], report_market)}",
            f"±{option_move['expected_move_pct']:.1f}% implied",
            help='Approximation from the nearest at-the-money call and put. It is not a forecast or a guaranteed range.',
        )
    else:
        context_columns[0].metric('Options-implied move', 'Unavailable')
    targets = research.get('analyst_targets')
    if targets:
        context_columns[1].metric(
            'Analyst target mean',
            format_money(targets['mean'], report_market),
            f"{(targets['mean'] / metrics['reference_price'] - 1) * 100:+.1f}% vs. last close",
            help='Published analyst targets can be stale or wrong and are not the app’s target or recommendation.',
        )
    else:
        context_columns[1].metric('Analyst target mean', 'Unavailable')

    market = research.get('market', [])
    if market:
        market_text = ' · '.join(
            f"{item['label']}: {item['one_day_pct']:+.2f}% today, {item['five_day_pct']:+.2f}% over 5 sessions"
            for item in market
        )
        st.caption(f'Market context: {market_text}')
    revisions = research.get('eps_revisions')
    if revisions:
        st.caption(
            f"Next-quarter EPS estimate revisions in the last 30 days: {revisions['up_30d']} up, "
            f"{revisions['down_30d']} down. Revisions are context, not a rating."
        )
    for prompt in research.get('research_prompts', []):
        st.info(prompt, icon=':material/manage_search:')

    related_news = report.get('related_news', [])
    if related_news:
        with st.expander('Related-company news to review'):
            st.caption(
                'These are manually mapped suppliers, customers, competitors, or technology peers. '
                'A related company’s news may have no effect on this stock.'
            )
            for related in related_news:
                st.markdown(f"**{related['symbol']}**")
                for item in related['items']:
                    st.markdown(f"- [{item['title']}]({item['url']})" if item.get('url') else f"- {item['title']}")
                    st.caption(f"{item['source']} · {item['published'][:10]}")


def render_next_hour_scenario(metrics, market):
    scenario = metrics.get('next_hour')
    if not scenario:
        st.info(
            'Next-hour historical scenario is unavailable because the market-data provider did not return enough recent hourly prices.',
            icon=':material/schedule:',
        )
        return
    st.markdown('**Next-hour historical scenario**')
    scenario_columns = st.columns(3)
    scenario_columns[0].metric(
        'Lower-side example',
        format_money(scenario['low'], market),
        f"{format_money(scenario['low'] - scenario['reference_price'], market, signed=True)} from latest price",
    )
    scenario_columns[1].metric(
        'Estimated value',
        format_money(scenario['median'], market),
        f"{scenario['median_return_pct']:+.2f}% from latest price",
        help='Median of recent completed hourly returns. This is a possible estimate based on past data, not a guaranteed prediction.',
    )
    scenario_columns[2].metric(
        'Upper-side example',
        format_money(scenario['high'], market),
        f"{format_money(scenario['high'] - scenario['reference_price'], market, signed=True)} from latest price",
    )
    st.caption(
        f"Based on {scenario['observations']} recent completed hourly moves. "
        'News, market moves, and low liquidity can quickly make this estimate inaccurate.'
    )


def render_next_hour_news_estimate(outlook, metrics, market):
    """Show the separate, news-grounded next-hour estimate when AI is available."""
    if not outlook:
        return
    change = outlook['estimated_close'] - metrics['latest_price']
    st.markdown('**News-based next-hour estimate**')
    st.metric(
        'Estimated price in one hour',
        format_money(outlook['estimated_close'], market),
        f"{format_money(change, market, signed=True)} ({outlook['change_pct']:+.2f}%) vs. latest price",
        border=True,
        help='Possible AI estimate grounded in recent headlines and hourly price history. It is informational only and not guaranteed.',
    )
    st.caption(
        f"Why: {outlook['summary']} Headlines used: "
        f"{', '.join(f'[{item_id}]' for item_id in outlook['news_ids'])}. "
        'Very short-term prices can change abruptly.'
    )


def render_next_week_news_estimate(outlook, metrics, market):
    """Show the same cited AI estimate format for the next five trading sessions."""
    if not outlook:
        return
    change = outlook['estimated_close'] - metrics['reference_price']
    st.subheader('News-based next-week estimate', icon=':material/auto_awesome:')
    st.metric(
        'Estimated closing price',
        format_money(outlook['estimated_close'], market),
        f"{format_money(change, market, signed=True)} ({outlook['change_pct']:+.2f}%) vs. last close",
        border=True,
        help='Possible AI estimate grounded in recent ticker-matched headlines and five-session price history. It is informational only and not guaranteed.',
    )
    st.caption(
        f"Why: {outlook['summary']} Headlines used: "
        f"{', '.join(f'[{item_id}]' for item_id in outlook['news_ids'])}. "
        'Possible price estimate based on available information; not investment advice or a guarantee.'
    )


def render_historical_scenario_card(metrics, horizon_key, label, market):
    """Render the detailed historical-range card used on mobile and desktop."""
    horizon = metrics['horizons'][horizon_key]
    st.markdown(f'**{label}**')
    st.metric(
        'Lower-side example',
        format_money(horizon['low'], market),
        f"{format_money(horizon['low'] - metrics['reference_price'], market, signed=True)} vs. last close",
    )
    st.metric(
        'Middle historical result',
        format_money(horizon['median'], market),
        f"{horizon['median_return_pct']:+.2f}% vs. last close",
    )
    st.metric(
        'Upper-side example',
        format_money(horizon['high'], market),
        f"{format_money(horizon['high'] - metrics['reference_price'], market, signed=True)} vs. last close",
    )
    st.caption(
        f"Based on {horizon['observations']} historical {horizon['sessions']}-session windows. "
        'These are examples from past movements, not limits or guaranteed predictions.'
    )


def render_long_horizon_estimate_table(metrics, market):
    """Render compact 1–6 month possible estimates from historical scenarios."""
    horizon_definitions = (
        ('21', 'Next month'),
        ('42', 'In 2 months'),
        ('63', 'In 3 months'),
        ('126', 'In 6 months'),
        ('252', 'In 1 year'),
    )
    rows = []
    for key, label in horizon_definitions:
        horizon = metrics.get('horizons', {}).get(key)
        if not horizon or any(
            horizon.get(field) is None or not pd.notna(horizon.get(field))
            for field in ('median', 'median_return_pct', 'positive_frequency_pct')
        ):
            continue
        rows.append({
            'Horizon': label,
            'Possible estimate': format_money(horizon['median'], market),
            'Change vs. last close': f"{horizon['median_return_pct']:+.2f}%",
            'Historical positive periods': f"{horizon['positive_frequency_pct']:.0f}%",
        })
    if not rows:
        return
    st.subheader('Longer-term possible estimates', icon=':material/date_range:')
    st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
    st.caption(
        'These are median historical scenarios for each horizon, not news-based price targets or guarantees.'
    )


def render_live_stock_cards(slot, symbols, reports, completed_symbols, failures, current_symbol=''):
    """Paint completed results immediately; reserve remaining cards with skeletons."""
    with slot.container():
        for symbol in symbols:
            with st.container(border=True):
                if symbol in completed_symbols and symbol in reports:
                    report = reports[symbol]
                    metrics = report.get('metrics', {})
                    report_market = report.get('market', 'US')
                    st.subheader(symbol, icon=':material/check_circle:')
                    columns = st.columns(3)
                    columns[0].metric(
                        'Latest price',
                        format_money(metrics.get('latest_price', metrics.get('reference_price', 0)), report_market),
                    )
                    columns[1].metric(
                        'Next-day estimate',
                        'Ready' if report.get('news_outlook') else 'Unavailable',
                    )
                    columns[2].metric(
                        'Next-week estimate',
                        'Ready' if report.get('next_week_news_outlook') else 'Unavailable',
                    )
                elif symbol in failures:
                    st.subheader(symbol, icon=':material/error:')
                    st.error(f"Analysis failed: {failures[symbol]}")
                else:
                    st.subheader(symbol, icon=':material/sync:')
                    if symbol == current_symbol:
                        st.caption('Loading analysis…')
                    if hasattr(st, 'skeleton'):
                        with st.skeleton(height=88):
                            st.empty()
                    else:
                        st.info('Waiting for this stock to load…', icon=':material/hourglass_top:')


def render_news_estimate_message(outlook, metrics, market):
    """Show the full narrative message alongside the compact estimate card."""
    estimate = outlook['estimated_close']
    change = estimate - metrics['reference_price']
    if change > 0:
        move = f"about {format_money(change, market)} higher ({outlook['change_pct']:+.2f}%)"
    elif change < 0:
        move = f"about {format_money(abs(change), market)} lower ({outlook['change_pct']:+.2f}%)"
    else:
        move = 'about unchanged (0.00%)'
    references = ', '.join(f"[{item_id}]" for item_id in outlook['news_ids'])
    message = (
        f"**Next trading session close: {format_money(estimate, market)}**\n\n"
        f"That is {move} than the last close of {format_money(metrics['reference_price'], market)}.\n\n"
        f"**Why:** {outlook['summary']}\n\n"
        f"**Historical context:** {outlook['historical_context']}\n\n"
        f"**Headlines used:** {references}\n\n"
        'Possible AI estimate based on available information; not investment advice or a guarantee.'
    )
    if outlook['direction'] == 'up':
        st.success(message, icon=':material/trending_up:')
    elif outlook['direction'] == 'down':
        st.error(message, icon=':material/trending_down:')
    else:
        st.info(message, icon=':material/trending_flat:')


@st.cache_data(ttl='10m', show_spinner=False)
def load_sidebar_movers():
    """Read the public daily movers file without fetching S3 on every rerun."""
    return load_latest_movers()


@st.cache_data(ttl='30m', show_spinner=False)
def load_growth_research_candidates():
    """Read the separate daily market-research file without repeated S3 calls."""
    return load_latest_research()


@st.cache_data(ttl='5m', show_spinner=False)
def load_price_chart(data_symbol, period, interval):
    """Load a bounded price series for the on-demand chart dialog."""
    import yfinance as yf

    history = yf.Ticker(data_symbol).history(
        period=period, interval=interval, auto_adjust=False, timeout=20,
    )
    if history is None or history.empty or 'Close' not in history:
        return pd.DataFrame(columns=['Date', 'Close'])
    chart = history[['Close']].dropna().reset_index()
    date_column = chart.columns[0]
    return chart.rename(columns={date_column: 'Date'})


@st.dialog('Price chart')
def show_price_chart(symbol, data_symbol, market):
    """Display a compact, on-demand price chart without loading it by default."""
    choices = {
        'Current': ('1d', '5m'),
        '3 months': ('3mo', '1d'),
        '1 year': ('1y', '1d'),
        '3 years': ('3y', '1d'),
        '5 years': ('5y', '1d'),
    }
    period_label = st.segmented_control(
        'Chart period',
        list(choices),
        default='3 months',
        key=f'chart_period_{symbol}',
        required=True,
    )
    period, interval = choices[period_label]
    with st.spinner(f'Loading {symbol} chart…'):
        chart = load_price_chart(data_symbol, period, interval)
    if chart.empty:
        st.info('Price-chart data is unavailable for this period.', icon=':material/show_chart:')
        return
    latest = float(chart['Close'].iloc[-1])
    st.metric(
        'Latest chart price',
        format_money(latest, market),
        f'{period_label} view',
    )
    x_encoding = alt.X('Date:T', title=None)
    y_encoding = alt.Y(
        'Close:Q',
        title=f"Price ({CURRENCY_SYMBOLS.get(market, '$')})",
        scale=alt.Scale(zero=False),
    )
    tooltip = [
        alt.Tooltip('Date:T', title='Date'),
        alt.Tooltip('Close:Q', title='Price', format=',.2f'),
    ]
    nearest = alt.selection_point(
        nearest=True,
        on='pointermove',
        fields=['Date'],
        empty=False,
    )
    price_line = (
        alt.Chart(chart)
        .mark_line(
            color='#2563eb',
            strokeWidth=3,
            interpolate='monotone',
        )
        .encode(x=x_encoding, y=y_encoding)
    )
    hover_target = (
        alt.Chart(chart)
        # A transparent vertical rule captures pointer movement anywhere in
        # the chart height for its date, rather than only on the blue line.
        .mark_rule(opacity=0, strokeWidth=18)
        .encode(x=x_encoding, tooltip=tooltip)
        .add_params(nearest)
    )
    hover_point = (
        alt.Chart(chart)
        .mark_point(color='#2563eb', size=90)
        .encode(
            x=x_encoding,
            y=y_encoding,
            opacity=alt.condition(nearest, alt.value(1), alt.value(0)),
            tooltip=tooltip,
        )
    )
    hover_rule = (
        alt.Chart(chart)
        .mark_rule(color='#94a3b8', strokeDash=[4, 4])
        .encode(x=x_encoding)
        .transform_filter(nearest)
    )
    price_chart = (
        alt.layer(price_line, hover_target, hover_point, hover_rule)
        .properties(height=360)
        .interactive()
    )
    st.altair_chart(price_chart, width='stretch')
    st.caption(
        'Chart prices may be delayed and can differ from the latest trade. '
        'Historical prices are for research only.'
    )


def render_sidebar_movers():
    scan = load_sidebar_movers()
    st.subheader('Daily top gainers', icon=':material/trending_up:')
    if not scan:
        st.caption('The published daily movers file is unavailable. It is normally refreshed at 10:00 AM Eastern.')
        return
    st.caption(
        f"Latest scan: {scan.get('generated_utc', 'unknown time')[:16].replace('T', ' ')} UTC · "
        f"{scan.get('universe_count', 0):,} listed symbols checked"
    )
    movers = scan.get('movers', [])
    if movers:
        display = pd.DataFrame([
            {
                'Ticker': row['symbol'],
                'Price': f"${row['price']:,.2f}",
                'Change $': f"${row['dollar_change']:+,.2f}",
                'Change %': f"{row['percent_change']:+.2f}%",
            }
            for row in movers
        ])
        st.dataframe(display, hide_index=True, height=560)
    else:
        st.caption('The scan returned no positive movers with usable intraday data.')
    if scan.get('failed_batches'):
        st.warning(
            f"{scan['failed_batches']} data batches failed, so this is a partial list.",
            icon=':material/warning:',
        )
    st.caption(scan.get('warning', ''))


def render_growth_research_candidates():
    """Show the separate market-wide research screen, not daily gainers."""
    st.subheader('Six-month catalyst research candidates', icon=':material/manage_search:')
    with st.expander('View research candidates', expanded=False):
        scan = load_growth_research_candidates()
        if not scan:
            st.caption(
                'The separate market-research file is unavailable. Run research_candidates.py '
                'and upload research_candidates.json to S3.'
            )
            return
        st.caption(
            scan.get(
                'method',
                'Separate market research file with quarterly fundamental and medium-term price facts.',
            )
        )
        st.caption(
            f"Latest scan: {scan.get('generated_utc', 'unknown time')[:16].replace('T', ' ')} UTC · "
            f"{scan.get('universe_count', 0):,} symbols scanned · "
            f"{scan.get('financials_checked', 0):,} financial statements checked"
        )
        candidates = scan.get('candidates', [])
        if not candidates:
            st.caption('No candidates with enough reported financial facts were found in this run.')
            return
        for rank, row in enumerate(candidates, start=1):
            st.markdown(f"**{rank}. {row['symbol']}**")
            st.caption(
                f"Current price: {format_money(row['price'])} · Past 3 months: {row['return_3m_pct']:+.1f}% · "
                f"Past 6 months: {row['return_6m_pct']:+.1f}%"
            )
            scenario = row.get('six_month_model_scenario')
            if scenario:
                st.info(
                    (
                        f"Central model value: {format_money(scenario['center_price'])}. "
                        f"Scenario range: {format_money(scenario['low_price'])} to "
                        f"{format_money(scenario['high_price'])}. This range is based on the screen's "
                        f"signals and the stock's past volatility; it is not a guaranteed future price."
                    ),
                    title='Six-month model scenario',
                    icon=':material/timeline:',
                )
            outlook = row.get('six_month_outlook', {})
            if outlook:
                st.info(
                    outlook.get('detail', ''),
                    title=f"Six-month outlook: {outlook.get('label', 'Unavailable')}",
                    icon=':material/insights:',
                )
            for reason in row.get('reasons', []):
                st.caption(reason)
            for risk_flag in row.get('risk_flags', []):
                st.warning(risk_flag, icon=':material/warning:')
            for headline in row.get('headlines', []):
                title = headline.get('title', '')
                source = headline.get('source', 'News provider')
                url = headline.get('url', '')
                if url:
                    st.caption(f"[{title}]({url}) — {source}")
                else:
                    st.caption(f"{title} — {source}")
        if scan.get('failed_batches'):
            st.warning(
                f"{scan['failed_batches']} market-data batches failed, so this is a partial screen.",
                icon=':material/warning:',
            )
        st.caption(scan.get('warning', ''))


st.subheader('Stock intelligence', icon=':material/monitoring:')
request_count = record_daily_request()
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
# News-based estimates are opt-out. Keep the model fixed in code so all
# analyses use the configured local or cloud-appropriate model.
st.session_state.setdefault('mobile_ai_enabled', True)
lookup_autorun_key = None
pending_ticker = st.session_state.pop('ticker_lookup_pending', None)
if pending_ticker:
    if isinstance(pending_ticker, dict):
        watchlist_key = pending_ticker['watchlist_key']
        ticker = pending_ticker['ticker']
        analyze_now = bool(pending_ticker.get('analyze_now'))
    else:
        # Support any active session that was created before the direct-analysis flow.
        watchlist_key, ticker = pending_ticker
        analyze_now = False
    current_watchlist = str(st.session_state.get(watchlist_key, '')).strip()
    st.session_state[watchlist_key] = ticker if analyze_now else (
        f'{current_watchlist}, {ticker}' if current_watchlist else ticker
    )
    if analyze_now:
        lookup_autorun_key = watchlist_key
default_market = os.getenv('STOCK_APP_DEFAULT_MARKET', 'US')
market_options = {'US': 'United States', 'Canada': 'Canada (TSX)', 'India': 'India (NSE)'}
market_examples = {'US': 'NVDA, MSFT', 'Canada': 'SHOP, RY', 'India': 'RELIANCE, INFY'}
if default_market not in market_options:
    default_market = 'US'
market = st.selectbox(
    'Country / market',
    options=list(market_options),
    index=list(market_options).index(default_market),
    format_func=market_options.get,
    key='market_selector',
    help='Enter local exchange tickers: SHOP or RY for Canada, and RELIANCE or INFY for India. The app adds Yahoo market suffixes automatically.',
)
if view_mode == 'Desktop':
    stocks = st.text_input(
        'Watchlist: company names or tickers',
        key='desktop_watchlist',
        placeholder=f"For example: Nvidia, Microsoft or {market_examples[market]}",
        help='Separate stocks with commas. Company names are resolved to their exchange ticker before analysis.',
    )
    render_watchlist_suggestions(market, 'desktop_watchlist', stocks)
    render_ticker_lookup(market, 'desktop_watchlist')
    enabled = st.checkbox(
        'Use local Ollama for news-based estimate',
        value=True,
        key='desktop_ai_enabled',
        help='Local runs use Ollama on this computer. Streamlit Cloud needs a remotely reachable Ollama server configured in app secrets.',
    )
    model = default_model
    st.caption(f'AI model: {model}')
    desktop_run = st.button('Analyze watchlist', type='primary', icon=':material/refresh:', width='stretch')
    desktop_run = desktop_run or lookup_autorun_key == 'desktop_watchlist'
    st.caption('For Streamlit Cloud, configure OLLAMA_BASE_URL in app secrets to point to a remote Ollama server. Otherwise, only historical context is shown.')
else:
    stocks = st.session_state.get('mobile_watchlist', '')
    enabled = st.session_state.get('mobile_ai_enabled', False)
    model = default_model
    desktop_run = False

with st.sidebar:
    if market == 'US':
        render_growth_research_candidates()
        render_sidebar_movers()
    else:
        st.caption('Daily top-gainers data is currently available for U.S. equities only.')

st.caption(f"{MARKETS[market]['label']} · latest completed session · research context, not trading advice")

if view_mode == 'Mobile':
    mobile_run = False
    if mobile_results_active:
        stocks = st.session_state.get('mobile_watchlist', '')
        if st.button('Edit watchlist', icon=':material/edit:', width='stretch'):
            st.session_state['mobile_results_active'] = False
            st.rerun()
    else:
        st.subheader('Your watchlist')
        st.session_state.setdefault('mobile_watchlist', '')
        stocks = st.text_input(
            'Company names or tickers',
            key='mobile_watchlist',
            placeholder=f"For example: Nvidia, Microsoft or {market_examples[market]}",
            help='Separate stocks with commas. Company names are resolved to their exchange ticker before analysis.',
        )
        render_watchlist_suggestions(market, 'mobile_watchlist', stocks)
        render_ticker_lookup(market, 'mobile_watchlist')
        enabled = st.toggle(
            'Use Ollama for news-based estimate',
            key='mobile_ai_enabled',
            help='Requires a reachable Ollama server. Configure OLLAMA_BASE_URL in Streamlit Cloud secrets.',
        )
        model = default_model
        st.caption(f'AI model: {model}')
        mobile_run = st.button(
            'Analyze watchlist',
            type='primary',
            icon=':material/analytics:',
            width='stretch',
        )
        mobile_run = mobile_run or lookup_autorun_key == 'mobile_watchlist'
    run = mobile_run
else:
    run = desktop_run

if stocks.strip():
    symbols, resolved_names, unresolved_names = resolve_watchlist_symbols(stocks, market)
    if resolved_names:
        st.caption(f"Resolved: {', '.join(resolved_names)}")
    if unresolved_names:
        st.warning(
            f"Could not find: {', '.join(unresolved_names)}. "
            'Check the spelling or enter the exchange ticker.'
        )
else:
    symbols = []

reports = load_latest_reports(market)
reports.update({
    symbol: report for symbol, report in st.session_state.get('reports_by_symbol', {}).items()
    if report.get('market', 'US') == market
})
for symbol, report in reports.items():
    old_news = report.get('news', [])
    if isinstance(old_news, list):
        related_news = [
            item for item in old_news
            if isinstance(item, dict)
            and news_mentions_symbol(
                item,
                report.get('data_symbol', market_data_symbol(symbol, report.get('market', market))),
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
    completed_symbols = []
    live_cards_slot = st.empty()
    render_live_stock_cards(live_cards_slot, symbols, reports, completed_symbols, failures, symbols[0])
    for symbol in symbols:
        existing_report = reports.get(symbol)
        expected_data_symbol = market_data_symbol(symbol, market)
        stored_data_symbol = (
            existing_report.get('data_symbol', existing_report.get('symbol'))
            if existing_report else None
        )
        needs_ai_estimate = bool(
            existing_report and enabled and (
                not existing_report.get('news_outlook')
                or not existing_report.get('next_week_news_outlook')
            )
        )
        existing_earnings = (
            existing_report.get('research', {}).get('earnings') or {}
            if existing_report else {}
        )
        needs_earnings_refresh = bool(
            existing_report
            and existing_earnings.get('version') != 4
        )
        if (
            existing_report
            and stored_data_symbol == expected_data_symbol
            and report_is_fresh(existing_report)
            and 'next_hour' in existing_report.get('metrics', {})
            and '252' in existing_report.get('metrics', {}).get('horizons', {})
            and not needs_ai_estimate
            and not needs_earnings_refresh
        ):
            reused_symbols.append(symbol)
            completed_symbols.append(symbol)
            render_live_stock_cards(live_cards_slot, symbols, reports, completed_symbols, failures)
            continue
        render_live_stock_cards(live_cards_slot, symbols, reports, completed_symbols, failures, symbol)
        with st.spinner(f'Analyzing {symbol}…'):
            try:
                report = analyze(
                    symbol,
                    model if enabled else None,
                    ollama_base_url=ollama_base_url,
                    ollama_api_key=ollama_api_key,
                    market=market,
                )
                save_report(report)
                reports[symbol] = report
                refreshed_symbols.append(symbol)
            except Exception as exc:
                failures[symbol] = str(exc)
        completed_symbols.append(symbol)
        # Preserve each completed result immediately so an interrupted or slow
        # later ticker does not hide the work already finished.
        st.session_state['reports_by_symbol'] = reports
        render_live_stock_cards(live_cards_slot, symbols, reports, completed_symbols, failures)
    st.session_state['reports_by_symbol'] = reports
    live_cards_slot.empty()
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
        report_market = mobile_report.get('market', market)
        st.caption(f"Last completed close · {mobile_report.get('price_session', 'date unavailable')}")
        st.metric(
            'Latest available price',
            format_money(metrics.get('latest_price', metrics['reference_price']), report_market),
            f"vs. completed close {format_money(metrics['reference_price'], report_market)}",
        )
        if st.button(
            'Price chart',
            key=f'mobile_price_chart_{mobile_symbol}',
            icon=':material/query_stats:',
            width='stretch',
        ):
            show_price_chart(
                mobile_symbol,
                mobile_report.get('data_symbol', market_data_symbol(mobile_symbol, market)),
                report_market,
            )
        quick_metrics = st.columns(2)
        five_day_change = metrics.get('five_day_return_pct')
        quick_metrics[0].metric(
            '5-day change',
            f"{five_day_change:+.2f}%" if five_day_change is not None else 'Unavailable',
        )
        quick_metrics[1].metric('RSI momentum', f"{metrics['rsi']:.1f} / 100")
        render_next_hour_scenario(metrics, report_market)
        render_next_hour_news_estimate(
            mobile_report.get('next_hour_news_outlook'), metrics, report_market,
        )
        outlook = mobile_report.get('news_outlook')
        if outlook:
            forecast_change = outlook['estimated_close'] - metrics['reference_price']
            forecast_delta = (
                f"{format_money(forecast_change, report_market, signed=True)} ({outlook['change_pct']:+.2f}%) vs. last close"
            )
            st.subheader('News-based next-day estimate', icon=':material/auto_awesome:')
            st.metric(
                'Estimated closing price',
                format_money(outlook['estimated_close'], report_market),
                forecast_delta,
                border=True,
            )
            st.write(f"**Why:** {outlook['summary']}")
            st.caption('Possible price estimate based on available information; not investment advice or a guarantee.')
            render_news_estimate_message(outlook, metrics, report_market)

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

        render_next_week_news_estimate(
            mobile_report.get('next_week_news_outlook'), metrics, report_market,
        )
        render_long_horizon_estimate_table(metrics, report_market)

        st.subheader('Historical price scenarios')
        horizon_labels = {
            '1': 'Next trading day', '5': 'Next trading week',
            '21': 'About one trading month', '126': 'About six trading months',
        }
        for horizon_key in ('1', '5', '21', '126'):
            with st.container(border=True):
                render_historical_scenario_card(metrics, horizon_key, horizon_labels[horizon_key], report_market)

        render_research_context(mobile_report, mobile_symbol)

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
                f"20-day average: {format_money(metrics['ma20'], report_market)}. "
                f"50-day average: {format_money(metrics['ma50'], report_market)}. "
                f"20-day price swings: {metrics['volatility_annualized_pct']:.1f}% annualized."
                if metrics.get('volatility_annualized_pct') is not None
                else '20-day price swings: unavailable due to limited price history.'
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
                symbol_title, chart_action = st.columns([4, 1], vertical_alignment='center')
                symbol_title.markdown(f'### {symbol}')
                if report and chart_action.button(
                    'Price chart',
                    key=f'open_price_chart_{symbol}',
                    icon=':material/query_stats:',
                    width='stretch',
                ):
                    show_price_chart(
                        symbol,
                        report.get('data_symbol', market_data_symbol(symbol, market)),
                        report.get('market', market),
                    )
                if report:
                    metrics = report['metrics']
                    report_market = report.get('market', market)
                    st.caption(f"Completed close · {report.get('price_session', 'date unavailable')}")
                    metric_cols = st.columns(4)
                    metric_cols[0].metric(
                        'Latest available price',
                        format_money(metrics.get('latest_price', metrics['reference_price']), report_market),
                        f"vs. close {format_money(metrics['reference_price'], report_market)}",
                    )
                    five_day_change = metrics.get('five_day_return_pct')
                    metric_cols[1].metric(
                        'Change over 5 days',
                        f"{five_day_change:+.2f}%" if five_day_change is not None else 'Unavailable',
                    )
                    metric_cols[2].metric(
                        'Momentum (RSI)',
                        f"{metrics['rsi']:.1f} / 100",
                        help='RSI compares recent upward and downward price moves. It describes momentum; it does not predict the next price.',
                    )
                    metric_cols[3].metric(
                        'Price swings (20 days)',
                        f"{metrics['volatility_annualized_pct']:.1f}%"
                        if metrics.get('volatility_annualized_pct') is not None else 'Unavailable',
                        help='Annualized historical volatility. A higher number means larger recent price swings, not a direction.',
                    )
                    render_next_hour_scenario(metrics, report_market)
                    render_next_hour_news_estimate(
                        report.get('next_hour_news_outlook'), metrics, report_market,
                    )
                    outlook = report.get('news_outlook')
                    if outlook:
                        estimate = outlook['estimated_close']
                        change = estimate - metrics['reference_price']
                        forecast_delta = (
                            f"{format_money(change, report_market, signed=True)} "
                            f"({outlook['change_pct']:+.2f}%) vs. last close"
                        )
                        st.subheader('News-based next-day estimate', icon=':material/auto_awesome:')
                        st.metric(
                            'Estimated closing price',
                            format_money(estimate, report_market),
                            forecast_delta,
                            border=True,
                        )
                        st.write(f"**Why:** {outlook['summary']}")
                        st.caption('Possible price estimate based on available information; not investment advice or a guarantee.')
                        render_news_estimate_message(outlook, metrics, report_market)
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
                    render_next_week_news_estimate(
                        report.get('next_week_news_outlook'), metrics, report_market,
                    )
                    render_long_horizon_estimate_table(metrics, report_market)
                    st.markdown('**Historical price scenarios**')
                    scenario_labels = {
                        '1': 'Next trading day',
                        '5': 'Next trading week',
                        '21': 'About one trading month',
                        '126': 'About six trading months',
                    }
                    # Two wide cards per row prevent full price values from
                    # truncating on desktop when a stock has a high nominal price.
                    for horizon_pair in (('1', '5'), ('21', '126')):
                        scenario_cols = st.columns(2)
                        for column, horizon_key in zip(scenario_cols, horizon_pair):
                            with column.container(border=True):
                                if horizon_key in metrics.get('horizons', {}):
                                    render_historical_scenario_card(
                                        metrics, horizon_key, scenario_labels[horizon_key], report_market,
                                    )
                                else:
                                    st.caption('Scenario will appear after the next analysis refresh.')
                    render_research_context(report, symbol)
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
            report_market = report.get('market', market)
            st.markdown('**Estimated closes from past price changes**')
            detail_labels = {
                '1': 'Next trading day',
                '5': 'Next trading week',
                '21': 'About one trading month',
                '126': 'About six trading months',
            }
            for horizon_pair in (('1', '5'), ('21', '126')):
                estimate_cols = st.columns(2)
                for column, horizon_key in zip(estimate_cols, horizon_pair):
                    if horizon_key not in metrics.get('horizons', {}):
                        column.caption('Scenario will appear after the next analysis refresh.')
                        continue
                    horizon = metrics['horizons'][horizon_key]
                    column.metric(
                        detail_labels[horizon_key],
                        format_money(horizon['median'], report_market),
                        f"{horizon['median_return_pct']:+.2f}% vs. last close",
                    )
                    column.caption(
                        f"Middle result: {format_money(horizon['median'], report_market)}. Lower-side scenario: {format_money(horizon['low'], report_market)} "
                        f"({format_money(horizon['low'] - metrics['reference_price'], report_market, signed=True)}); upper-side scenario: "
                        f"{format_money(horizon['high'], report_market)} ({format_money(horizon['high'] - metrics['reference_price'], report_market, signed=True)}). "
                        f"These are the 10th and 90th percentiles of {horizon['observations']} past price-change windows. "
                        f"Historically, moves of {horizon['threshold_pct']:.0f}% or more occurred "
                        f"{horizon['sharp_decline_frequency_pct']:.1f}% down and "
                        f"{horizon['sharp_rise_frequency_pct']:.1f}% up. These are historical counts, not odds."
                    )
            st.caption('These values describe past price movement, not the maximum possible move or a reliable forecast. News, earnings, and market shocks can push prices outside them.')
            st.markdown('**Recent price signals**')
            st.write(
                f"The last close was {format_money(metrics['adjusted_close'], report_market)}. "
                f"The 20-day average was {format_money(metrics['ma20'], report_market)}; the 50-day average was {format_money(metrics['ma50'], report_market)}."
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

with st.expander('About us', icon=':material/info:'):
    st.write(
        'Stock Intelligence is a market-research dashboard for reviewing price history, '
        'market context, and recent company news across U.S., Canadian, and Indian equities.'
    )
    st.caption(
        'Forecasts and AI-generated summaries are informational research tools, not investment advice, '
        'trading recommendations, or guarantees of future performance.'
    )

st.caption(f"Requests today: {request_count:,}")
st.caption('© 2026 Stock Intelligence. All rights reserved.')
