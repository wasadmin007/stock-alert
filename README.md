# Local Stock Intelligence Agent

Personal research starter for U.S.-listed equities, TSX-listed Canadian equities, and NSE-listed Indian equities. Runs on your computer, requires internet for market data and news. No broker connection, order execution, or paid AI API required. Optional AI uses Ollama on localhost. The first run does not install or schedule anything automatically.

Each report also includes optional research context: upcoming reported earnings, analyst target and EPS-revision data, an options-implied move, broad-market and sector performance, and selected related-company headlines. Yahoo may not provide every input for every ticker. The related-company list is a small, manually curated starter map—not a complete supply-chain graph—and none of these inputs are buy/sell recommendations or dependable price forecasts.

## macOS / Linux setup

Use Python 3.11 or 3.12. Open Terminal in this extracted `stock-agent` directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1
```

Visit http://localhost:8501 if a browser does not open. Enter a watchlist and click Analyze watchlist.

Use the **Market** dropdown to select **Canada (TSX)** or **India (NSE)**, then enter local tickers without Yahoo suffixes: `SHOP, RY` becomes `SHOP.TO, RY.TO`, while `RELIANCE, INFY` becomes `RELIANCE.NS, INFY.NS`. To open a Canadian-focused entry point directly, run `python -m streamlit run canada_app.py`.

Windows PowerShell: create the venv with `py -3.12 -m venv .venv`, activate with `.\.venv\Scripts\Activate.ps1`, then use the same pip and Streamlit commands.

## Enable local AI

Install Ollama from https://ollama.com/download and start it. In a separate terminal:

```bash
ollama pull qwen2.5:7b
```

A 7B model needs several GB of disk and RAM; use a smaller installed model if necessary. In the app, enable **Use local Ollama AI** and enter the model name. The model sees only the fetched headlines/summaries and computed metrics, not full articles. News input is untrusted; review AI output and source links. The model has no shell, trading or network tools.

## Command-line / scheduled reports

```bash
python agent.py --stocks NVDA,AMD,MSFT,GOOGL --model qwen2.5:7b
```

For TSX-listed Canadian equities, pass the market explicitly; enter tickers without the `.TO` suffix:

```bash
python agent.py --market Canada --stocks SHOP,RY --model qwen2.5:7b
```

For NSE-listed Indian equities:

```bash
python agent.py --market India --stocks RELIANCE,INFY --model qwen2.5:7b
```

Omit `--model` to use numerical analysis and news only. Each report is saved in `reports/` as JSON. An individual ticker failure does not stop the other tickers. Exit status is 1 if any ticker fails.

Optional macOS/Linux cron example: weekdays at 6 PM in the machine's local timezone. Replace `/ABSOLUTE/PATH/stock-agent` with your actual extracted directory. Run `crontab -e` to install manually.

```cron
0 18 * * 1-5 cd /ABSOLUTE/PATH/stock-agent && .venv/bin/python agent.py --stocks NVDA,AMD,MSFT,GOOGL --model qwen2.5:7b >> agent.log 2>&1
```

## Daily U.S. top-gainers list

The left sidebar loads the published scan from `https://stoackintel.s3.us-east-2.amazonaws.com/movers.json` and can show up to 50 U.S. stocks with the largest gain since the prior close, ranked by percentage gain and also showing the dollar gain. It is a best-effort Yahoo Finance scan of the Nasdaq Trader listed-equities files; it excludes ETFs and test symbols. To reduce throttling, the scan requests 25 symbols at a time, processes batches sequentially, and waits two seconds between them. It can still be slow, partial, delayed, or rate-limited.

Run the scan once to create the sidebar data:

```bash
python movers.py
```

To run it on weekdays at 10:00 AM Eastern Time, add this cron entry manually. The machine must be running, awake, and connected to the internet:

```cron
CRON_TZ=America/New_York
0 10 * * 1-5 cd /ABSOLUTE/PATH/stock-agent && .venv/bin/python movers.py >> movers.log 2>&1
```

The S&P 500 is included because it is part of the broader U.S.-listed universe. The table is a market-movement screen, not a recommendation or an indication that the gain will continue.

### Upload the daily scan to S3

Configure the AWS CLI for the restricted `upload` IAM user, then set the bucket name and run the helper:

```bash
chmod +x run_movers_upload.sh
S3_BUCKET=YOUR-BUCKET AWS_PROFILE=upload ./run_movers_upload.sh
```

The helper first runs `movers.py`, then calls `upload_movers_s3.sh`. To upload an already-created result without scanning again:

```bash
S3_BUCKET=YOUR-BUCKET AWS_PROFILE=upload ./upload_movers_s3.sh
```

To run it every day at 10:00 AM Eastern Time, open `crontab -e` and add the following. Replace `YOUR-BUCKET` with your real bucket name. Cron does not load your normal terminal profile, so the `PATH` is set explicitly for the AWS CLI.

```cron
CRON_TZ=America/New_York
PATH=/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin
S3_BUCKET=YOUR-BUCKET
AWS_PROFILE=upload
0 10 * * * /Users/praveenjeendru/stockalert/stock-agent/run_movers_upload.sh >> /Users/praveenjeendru/stockalert/stock-agent/movers.log 2>&1
```

Alternatively, `.github/workflows/daily-movers.yml` runs the scan in GitHub Actions at 10:00 AM America/New_York and uploads `movers.json` in a separate step. Add `AWSACCESSKEYID`, `AWSSECRETACCESSKEY`, and `BUCKETNAME` as secrets in the `prod` environment. The workflow uploads to `us-east-2`.

The machine must be running and awake, have network access, and Ollama must be running for AI output. Cron is not a guaranteed scheduler on a sleeping laptop. The separate monitor.py command below provides automatic alerts. Holiday runs use the last completed session.

## What the numbers mean

- Price reference is the most recent completed US regular trading session's unadjusted close, not a streaming quote. NYSE schedule is used for US equities, including standard early closes. Stale data is rejected; try again after the provider updates.
- Adjusted closing-price history supplies split/dividend-adjusted returns and technical indicators.
- One- and five-session ranges are the 10th/50th/90th percentiles of up to 252 recent historical returns, multiplied by the reference close. The sign of the historical median is displayed as a baseline direction, not a directional prediction. Five-session windows overlap and are not independent.
- Sharp decline and rise frequencies are the fraction of historical close-to-close windows with a loss or gain of at least 5% (one session) or 10% (five sessions). They are not calibrated future probabilities, do not measure intraday drawdown, and are not conditioned on current news. Zero observed events is not zero risk.
- Technical flags are simple heuristics, not a validated risk score. News is limited to the provider's latest 20 items, filtered to the last seven days. A missing headline or a missing flag does not imply safety. The AI is asked to identify potential catalysts with numbered headline references; check them manually.
- No explicit earnings calendar, SEC/IR feeds, options implied volatility, market/sector comparison, or walk-forward backtest in this version. Add these before relying on any risk alerts. Use a licensed data provider if you need guaranteed freshness, commercial use or redistribution.

## Data and testing

- yfinance is an unofficial Yahoo Finance wrapper intended for personal research. Data may be delayed, incomplete, rate-limited or unavailable: https://github.com/ranaroussi/yfinance
- Ollama local chat API: https://github.com/ollama/ollama/blob/main/docs/api/introduction.mdx
- Streamlit: https://docs.streamlit.io/develop/concepts/architecture/run-your-app
- Run `python -m unittest -v` to test deterministic calculations and news normalization. Ten offline unit tests passed when packaged; live Yahoo/Ollama and the browser UI were not exercised in the packaging environment.

This is research software, not financial advice. Never make a trade solely based on the report.

## Upside and downside notifications (v1.1)

From the activated virtual environment, test macOS notifications:

```bash
python monitor.py --channel desktop --test-notification
```

Run a scan every 15 minutes until you press Ctrl+C:

```bash
python monitor.py --stocks NVDA,AMD,MSFT,GOOGL --daily 5 --weekly 10 --channel desktop --interval 15 --model qwen2.5:7b
```

Omit `--model` if Ollama is unavailable. Use `--channel console` on any supported platform. Use `--daily 3 --weekly 7` for smaller move thresholds. The monitor alerts when at least three of five directional momentum rules agree and the historical 10th or 90th percentile scenario reaches the threshold. These rules are unvalidated and may miss sharp moves or generate false alarms. They are not probabilities or recommendations. The most recent completed daily close drives the alert; new headlines or intraday movements alone do not trigger notifications. News and optional AI commentary are attached for context. The next scan happens 15 minutes after the previous scan finishes, not precisely every quarter hour. One alert per symbol, direction, horizon, threshold and completed session is recorded in `alert_state.json`. Run only one monitor instance per directory. Reports accumulate locally; remove old reports periodically if desired. Desktop notifications require macOS notification permissions and an awake machine with internet.

For email, use an SMTP provider supporting implicit TLS (typically port 465). Set SMTP_HOST, SMTP_PORT (optional), SMTP_USER, SMTP_PASSWORD, SMTP_FROM and SMTP_TO in your shell environment. Use a provider-approved app password or SMTP credential, not your normal account password; do not commit credentials. Test with `python monitor.py --channel email --test-notification`, then replace `--channel desktop` with `--channel email` in the monitor command. Email and desktop delivery must be tested on your computer.
