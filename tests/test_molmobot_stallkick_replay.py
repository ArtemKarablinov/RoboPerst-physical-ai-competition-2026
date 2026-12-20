"""Replay fork-2's logged call sequences (tests/data/stall-call-samples.json) through StallDetector.

Each session holds, per call: `q_at_call` (measured joints), `cmd_chunk` (commanded joints executed in that call's
window) and `grip_cmd`. Stalled sessions must trigger; successes (incl. the nohist run of a stall episode) must not.
"""
import json
import os
import unittest

import numpy as np

from roboperst.molmobot.stall import StallDetector

DATA = os.path.join(os.path.dirname(__file__), 'data', 'stall-call-samples.json')


def replay(session, **kw):
    det = StallDetector(**kw)
    triggers = []
    for i, c in enumerate(session['calls']):
        joints = np.asarray(c['cmd_chunk'], dtype=np.float64).reshape(-1, 7)
        if joints.size == 0:
            continue
        grip = np.full(len(joints), float(c['grip_cmd']))
        if det.observe(i, joints, grip, np.asarray(c['q_at_call']), closed=float(c['grip_cmd']) >= 1) is not None:
            triggers.append((i, float(c['t'])))
            det.reset()
    return triggers


@unittest.skipUnless(os.path.exists(DATA), 'no logged samples')
class LoggedReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(DATA) as f:
            cls.sessions = json.load(f)

    def check(self, **kw):
        out = {}
        for s in self.sessions:
            name = f"{s['run']} {s['worker']}#{s['trial_index']} {s['label']}"
            trig = replay(s, **kw)
            out[name] = trig
            if s['label'] == 'stalled':
                self.assertTrue(trig, f'{name}: no trigger')
            else:
                self.assertEqual(trig, [], f'{name}: false trigger')
        return out

    def test_defaults(self):
        out = self.check()
        for name, trig in out.items():
            print(f'  {name}: first trigger {trig[0] if trig else None}, triggers={len(trig)}')

    def test_cmd_only(self):
        self.check(use_state=False)

    def test_state_only(self):
        self.check(use_cmd=False)


if __name__ == '__main__':
    unittest.main()
