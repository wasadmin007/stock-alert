"""Local bidirectional watch alerts. No trading or calibrated forecasts."""
import argparse
import json
import os
from pathlib import Path
import smtplib
import ssl
import subprocess
import sys
import time
from email.message import EmailMessage
from agent import analyze, parse_symbols, save_report, ROOT

STATE = ROOT / 'alert_state.json'


def evaluate(report, daily=5, weekly=10, min_score=3):
    """Momentum plus historical tail screen; thresholds in percent."""
    m = report['metrics']
    if m.get('limited_history'):
        return []
    p = m['adjusted_close']
    bullish = [(p > m['ma20'], 'above 20-session average'),
               (p > m['ma50'], 'above 50-session average'),
               (m['five_day_return_pct'] >= 2, 'five-session gain >= 2%'),
               (m['rsi'] >= 55, 'RSI >= 55'),
               (m['last_return_pct'] > 0 and (m['volume_ratio'] or 0) >= 1.5, 'up session on elevated volume')]
    bearish = [(p < m['ma20'], 'below 20-session average'),
               (p < m['ma50'], 'below 50-session average'),
               (m['five_day_return_pct'] <= -2, 'five-session loss >= 2%'),
               (m['rsi'] <= 45, 'RSI <= 45'),
               (m['last_return_pct'] < 0 and (m['volume_ratio'] or 0) >= 1.5, 'down session on elevated volume')]
    events = []
    for days, threshold in [(1,daily),(5,weekly)]:
        h = m['horizons'][str(days)]
        price = m['reference_price']
        for direction, signals, bound, sign in [('up',bullish,h['high'],1),('down',bearish,h['low'],-1)]:
            reasons = [reason for active,reason in signals if active]
            tail = sign*(bound/price-1)*100
            if len(reasons) >= min_score and tail + 1e-9 >= threshold:
                target = price*(1+sign*threshold/100)
                message = (f"{report['symbol']}: potential {direction} move watch, {days} trading session(s). "
                           f"Threshold {sign*threshold:+g}% (${target:.2f} from ${price:.2f}); "
                           f"historical tail scenario {sign*tail:+.1f}%; momentum signals {len(reasons)}/5. "
                           f"Completed close: {report['price_session']}. This is not a forecast. "
                           + '; '.join(reasons))
                events.append(dict(direction=direction, days=days, threshold=threshold, message=message))
    return events


def notify(title, body, channel):
    if channel == 'desktop':
        if sys.platform != 'darwin':
            raise RuntimeError('Desktop alerts currently support macOS only; use console or email.')
        script = 'on run argv\n display notification (item 2 of argv) with title (item 1 of argv)\nend run'
        subprocess.run(['osascript','-e',script,title,body[:550]],check=True,timeout=20)
    elif channel == 'email':
        host, sender, receiver = (os.environ[k] for k in ('SMTP_HOST','SMTP_FROM','SMTP_TO'))
        port = int(os.environ.get('SMTP_PORT','465'))
        msg = EmailMessage(); msg['Subject']=title; msg['From']=sender; msg['To']=receiver; msg.set_content(body)
        with smtplib.SMTP_SSL(host,port,context=ssl.create_default_context(),timeout=30) as smtp:
            smtp.login(os.environ['SMTP_USER'],os.environ['SMTP_PASSWORD'])
            smtp.send_message(msg)
    else:
        print(f'{title}\n{body}',flush=True)


def process(report, args, state, notify_fn=notify):
    sent = 0
    for event in evaluate(report,args.daily,args.weekly,args.min_score):
        key = f"{report['symbol']}:{event['direction']}:{event['days']}:{event['threshold']}"
        if state.get(key) == report['price_session']:
            continue
        news = '\n'.join(f"{n['title']} ({n['source']}, {n['published']})\n{n['url']}" for n in report['news'][:5])
        body = event['message'] + '\n\nRecent headlines (not verified as causes):\n' + (news or 'No recent news available')
        if report.get('ai'): body += '\n\nLocal AI analysis (verify against sources):\n'+report['ai']
        if report.get('warnings'): body += '\n\nWarnings: '+ '; '.join(report['warnings'])
        notify_fn(f"{report['symbol']} {event['direction'].upper()} watch ({event['days']}d)",body,args.channel)
        state[key] = report['price_session']; sent += 1
    return sent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stocks',default='NVDA,AMD,MSFT,GOOGL')
    p.add_argument('--daily',type=float,default=5)
    p.add_argument('--weekly',type=float,default=10)
    p.add_argument('--min-score',type=int,default=3,choices=range(1,6))
    p.add_argument('--model',default=None)
    p.add_argument('--channel',choices=['console','desktop','email'],default='console')
    p.add_argument('--interval',type=float,default=0,help='Minutes between scans; 0 runs once')
    p.add_argument('--test-notification',action='store_true')
    args=p.parse_args()
    if not (0 < args.daily < 100 and 0 < args.weekly < 100 and (args.interval==0 or args.interval>=1)):
        p.error('Thresholds must be between 0 and 100; interval must be 0 or at least 1 minute.')
    if args.test_notification:
        notify('Stock agent test','Notification channel test; no stock signal.',args.channel); return 0
    symbols=parse_symbols(args.stocks)
    state=json.loads(STATE.read_text()) if STATE.exists() else {}
    while True:
        failed=False
        for symbol in symbols:
            try:
                report=analyze(symbol,args.model); save_report(report)
                count=process(report,args,state)
                print(f'{symbol}: {count} new alert(s); close {report["price_session"]}',flush=True)
            except Exception as exc:
                failed=True; print(f'{symbol}: {exc}',file=sys.stderr,flush=True)
            finally:
                temp=STATE.with_suffix('.tmp'); temp.write_text(json.dumps(state,indent=2)); temp.replace(STATE)
        if not args.interval: return int(failed)
        time.sleep(args.interval*60)


if __name__=='__main__':
    raise SystemExit(main())
