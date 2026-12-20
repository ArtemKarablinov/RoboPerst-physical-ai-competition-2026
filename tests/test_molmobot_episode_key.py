"""stage-src-skccam: the per-session `episode key` log line (prompt + first-call UTC) is log only."""

import copy
import re
import unittest

import numpy as np
from positronic.vendors import molmoact2

from roboperst import molmobot as mb
from roboperst.molmobot import router
from test_molmobot_router import FakeModel

LINE = re.compile(r"^episode key: session=(\S+) first_call_utc=(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z) "
                  r"route=(\S+) prompt=(.*)$")


def make(rule='close_next_to'):
    bot, act = FakeModel('molmobot'), FakeModel('molmoact2')
    return router.RouterModel({router.MOLMOBOT: bot, router.MOLMOACT2: act}, route_rule=rule), bot, act


SESSIONS = [('s1', 'pick up the mug.'), ('s2', 'close the drawer.'), ('s3', 'open the oven.'),
            ('s4', 'Pick up the apple and place it next to the plate')]


def drive(model):
    """Three calls per session, interleaved, with a later prompt that differs from the first."""
    outs = []
    for i in range(3):
        for sid, task in SESSIONS:
            obs = {mb.TASK: task if i == 0 else 'something else', 'x': np.arange(3)}
            outs.append(model(obs, session_id=sid))
    return outs


class EpisodeKeyTests(unittest.TestCase):
    def test_one_line_per_session_at_its_first_call(self):
        model, _, _ = make()
        with self.assertLogs(router.logger, level='INFO') as cm:
            drive(model)
        lines = [r.getMessage() for r in cm.records if r.getMessage().startswith('episode key:')]
        self.assertEqual(len(lines), len(SESSIONS))
        got = [LINE.match(x).groups() for x in lines]
        self.assertEqual([g[0] for g in got], [s for s, _ in SESSIONS])
        self.assertEqual([g[3] for g in got], [repr(t) for _, t in SESSIONS])  # the first prompt, not later ones
        self.assertEqual([g[2] for g in got], [router.route(t, 'close_next_to') for _, t in SESSIONS])

    def test_after_end_session_the_id_is_logged_again(self):
        model, _, _ = make()
        model({mb.TASK: 'pick up the mug.'}, session_id='a')
        model.end_session('a')
        with self.assertLogs(router.logger, level='INFO') as cm:
            model({mb.TASK: 'open the drawer.'}, session_id='a')
        self.assertEqual(sum(r.getMessage().startswith('episode key: session=a ') for r in cm.records), 1)

    def test_molmoact2_task_key_fallback(self):
        model, _, _ = make()
        with self.assertLogs(router.logger, level='INFO') as cm:
            model({molmoact2.TASK: 'close the oven.'}, session_id='c')
        self.assertTrue(any("prompt='close the oven.'" in r.getMessage() for r in cm.records))

    def test_log_only_outputs_routes_and_inputs_unchanged(self):
        """Same outputs, routes, call counts and downstream inputs as with the line removed; obs not mutated."""
        a, bot_a, act_a = make()
        b, bot_b, act_b = make()
        b._log_episode_key = lambda *args, **kw: None  # the skclose path: no episode-key line
        obs_seen = []
        orig = a._log_episode_key

        def spy(obs, sid, name):
            before = copy.deepcopy(obs)
            orig(obs, sid, name)
            obs_seen.append(before.keys() == obs.keys() and all(
                np.array_equal(before[k], obs[k]) if isinstance(obs[k], np.ndarray) else before[k] == obs[k]
                for k in obs))

        a._log_episode_key = spy
        self.assertEqual(drive(a), drive(b))
        self.assertEqual(a.calls, b.calls)
        self.assertEqual(a._routes, b._routes)
        self.assertEqual(bot_a.calls, bot_b.calls)
        self.assertEqual(act_a.calls, act_b.calls)
        self.assertEqual(obs_seen, [True] * len(SESSIONS))

    def test_a_logging_failure_never_fails_the_call(self):
        from unittest import mock

        model, bot, _ = make()
        with mock.patch.object(router.time, 'gmtime', side_effect=RuntimeError('clock')), \
                self.assertLogs(router.logger, level='WARNING') as cm:
            out = model({mb.TASK: 'pick up the mug.'}, session_id='z')
        self.assertEqual(out, [{'model': 'molmobot'}])
        self.assertEqual(bot.calls, [('z', 'pick up the mug.')])
        self.assertTrue(any('episode key: session=z not logged' in r.getMessage() for r in cm.records))

if __name__ == '__main__':
    unittest.main()
