import unittest
from types import SimpleNamespace
from monitor import evaluate, process


def report(up=True):
    return dict(symbol='NVDA',price_session='2026-12-09',news=[],ai=None,warnings=[],metrics=dict(
        adjusted_close=100,reference_price=100,ma20=90 if up else 110,ma50=85 if up else 115,
        five_day_return_pct=5 if up else -5,rsi=65 if up else 35,last_return_pct=3 if up else -3,volume_ratio=2,
        horizons={'1':{'high':106,'low':94},'5':{'high':112,'low':88}}))

class MonitorTests(unittest.TestCase):
    def test_up(self):
        self.assertEqual([(x['direction'],x['days']) for x in evaluate(report())],[('up',1),('up',5)])
    def test_down(self):
        self.assertEqual([(x['direction'],x['days']) for x in evaluate(report(False))],[('down',1),('down',5)])
    def test_threshold(self):
        self.assertEqual(evaluate(report(),daily=8,weekly=15),[])
    def test_dedup(self):
        state={}; messages=[]; args=SimpleNamespace(daily=5,weekly=10,min_score=3,channel='console')
        send=lambda *a: messages.append(a)
        self.assertEqual(process(report(),args,state,send),2)
        self.assertEqual(process(report(),args,state,send),0)
        self.assertEqual(len(messages),2)
    def test_failure_does_not_mark_sent(self):
        state={}; args=SimpleNamespace(daily=5,weekly=10,min_score=3,channel='console')
        def fail(*a): raise OSError('test')
        with self.assertRaises(OSError): process(report(),args,state,fail)
        self.assertEqual(state,{})
