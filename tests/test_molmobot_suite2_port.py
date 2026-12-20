"""stage2-suite-v2 fix 2e: the #26 stall kick on the MolmoBot route only, `stall_kick='off'` == stage2-suite-v1.

- `OffReplayTests`: `suite2_replay_probe.py` run on stage2-suite-v1's source and on this stage's gives the same
  answers, meta and FLUX requests; the one difference allowed is the router's `route_rule` description, which fix 2d
  changed (`robot` sessions go to FLUX). Set `SUITE_V1_SRC` to stage2-suite-v1's `src` (default: the scratch copy
  next to this test tree); the test is skipped when it is absent.
- `FluxSessionsTests`: under `stall_kick='nohist'`, RoboLab and `robot` sessions never reach MolmoBot, so no
  session state and no stall detector is built for them, while a MolmoSpaces session beside them builds one.
- `FactoryTests`: `router_model` hands every `stall_*` argument to `MolmoBotModel`, on the FLUX and the stock path.
"""

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from roboperst import molmobot as mb
from roboperst.molmobot import router
from roboperst.molmobot.model import MolmoBotModel
from suite2_replay_probe import StaticAgent
from test_molmobot_router import FakeModel
from test_molmobot_suite import MOLMO_HW, MS_DESC, RL_DESC, ROBOLAB_HW, obs

HERE = Path(__file__).resolve().parent
PROBE = HERE / 'suite2_replay_probe.py'
V2_SRC = Path(mb.__file__).resolve().parents[2]
V1_SRC = Path(os.environ.get('SUITE_V1_SRC', HERE.parents[1] / 'ovroot-suite' / 'src')).resolve()
ROUTE_RULE_V1 = 'robolab -> flux3; molmo_spaces/unknown: close|next to -> flux3, else molmobot'
ROUTE_RULE_V2 = 'robolab|robot -> flux3; molmo_spaces/unknown: close|next to -> flux3, else molmobot'
ROBOT_DESC = 'franka.fr3.real'


def run_probe(src: Path) -> dict:
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(src), str(HERE)]))
    done = subprocess.run([sys.executable, str(PROBE), str(src / 'roboperst' / 'molmobot')], env=env,
                          capture_output=True, text=True, timeout=300)
    if done.returncode != 0:
        raise AssertionError(f'probe on {src} failed:\n{done.stderr[-3000:]}')
    return json.loads(done.stdout)


@unittest.skipUnless((V1_SRC / 'roboperst' / 'molmobot' / 'suite.py').is_file(), f'no stage2-suite-v1 at {V1_SRC}')
class OffReplayTests(unittest.TestCase):
    def test_off_replays_suite_v1(self):
        self.assertNotEqual(V1_SRC, V2_SRC)
        v1, v2 = run_probe(V1_SRC), run_probe(V2_SRC)
        self.assertEqual(v1['router']['meta'].pop('route_rule'), ROUTE_RULE_V1)
        self.assertEqual(v2['router']['meta'].pop('route_rule'), ROUTE_RULE_V2)
        self.assertEqual(v1['model'], v2['model'])
        self.assertEqual(v1['router'], v2['router'])
        # The probe exercised what it claims: a stalled session long enough to trigger, FLUX and MolmoBot routes.
        self.assertEqual(len(v2['model']['stalled']), 8)
        self.assertNotIn('stall_kick', v2['model']['stalled_meta'])
        self.assertEqual(v2['router']['calls'], {router.MOLMOBOT: 10, router.FLUX3: 20})  # msclose goes to FLUX
        self.assertEqual(v2['router']['bot_agent_calls'], 10)


class FluxSessionsTests(unittest.TestCase):
    def test_nohist_never_builds_a_detector_for_flux_sessions(self):
        agent = StaticAgent()
        bot = MolmoBotModel('ckpt', agent=agent, execute_steps=16, max_joint_delta=None, stall_kick='nohist')
        flux = FakeModel('flux3')
        model = router.RouterModel({router.MOLMOBOT: bot, router.FLUX3: router.FluxRoute(flux)},
                                   route_rule='suite_flux')
        codec = router.droid_flux_suite.instantiate().codec
        flux_cases = [('rl', obs(ROBOLAB_HW, 2, RL_DESC)), ('rlframes', obs(ROBOLAB_HW, 2)),
                      ('robot', obs((480, 640), 2, ROBOT_DESC)), ('robot1', obs(ROBOLAB_HW, 1, ROBOT_DESC))]
        with self.assertLogs(router.logger, 'INFO'):
            for _ in range(8):  # long enough to trigger on a MolmoBot route (n=3)
                for sid, o in flux_cases:
                    model(codec.encode(o), session_id=sid)
            self.assertEqual(agent.calls, 0)
            self.assertEqual(bot._sessions, {})
            model(codec.encode(obs(MOLMO_HW, 2, MS_DESC)), session_id='ms')
        self.assertEqual(model.calls, {router.MOLMOBOT: 1, router.FLUX3: 32})
        self.assertEqual(set(bot._sessions), {'ms'})
        self.assertIsNotNone(bot._sessions['ms'].stall)
        self.assertEqual(bot.meta()['stall_kick'], 'nohist')


STALL = dict(stall_kick='nohist', stall_n=4, stall_eps_cmd=0.03, stall_eps_state=0.04, stall_use_cmd=False,
             stall_use_state=True, stall_nohist_calls=3, stall_noise_scale=2.0, stall_noise_tries=2, stall_max_kicks=5,
             stall_nudge_rad=0.04, stall_nudge_step=0.03, stall_log_calls=True)
DEFAULTS = dict(stall_kick='off', stall_n=3, stall_eps_cmd=0.02, stall_eps_state=0.02, stall_use_cmd=True,
                stall_use_state=True, stall_nohist_calls=2, stall_noise_scale=1.5, stall_noise_tries=3,
                stall_max_kicks=3, stall_nudge_rad=0.05, stall_nudge_step=0.05, stall_log_calls=False)


class FactoryTests(unittest.TestCase):
    def build(self, **kw):
        with mock.patch.object(router, 'MolmoBotModel', return_value=FakeModel('molmobot')) as cls, \
                mock.patch.object(router, 'warmup'), mock.patch.object(router, 'mb_warm_observation'), \
                mock.patch.object(router, 'start_flux_backend', return_value=('proc',)), \
                mock.patch.object(router, 'finish_flux_backend', return_value=FakeModel('flux3')):
            router.router_model.override(route_rule='suite_flux', compile_head=None, **kw).instantiate()
        cls.assert_called_once()
        return cls.call_args.kwargs

    def test_stall_arguments_reach_molmobot(self):
        got = self.build(**STALL)
        self.assertEqual({k: got[k] for k in STALL}, STALL)

    def test_defaults_are_off(self):
        got = self.build()
        self.assertEqual({k: got[k] for k in DEFAULTS}, DEFAULTS)

    def test_defaults_match_the_model(self):
        import inspect

        params = inspect.signature(MolmoBotModel).parameters
        self.assertEqual({k: params[k].default for k in DEFAULTS}, DEFAULTS)

    def test_stock_path_passes_them_too(self):
        try:
            import positronic.vendors.molmoact2.policy  # noqa: F401  (imports torch and transformers)
        except ImportError as e:
            self.skipTest(f'no MolmoAct2 policy module here: {e}')
        with mock.patch.object(router, '_load_molmobot', return_value=FakeModel('molmobot')) as load, \
                mock.patch('positronic.vendors.molmoact2.policy.MolmoAct2Model', return_value=FakeModel('act')), \
                mock.patch('positronic.vendors.molmoact2.policy.warm_observation', return_value={}), \
                mock.patch.object(router, 'warmup'):
            router.router_model.override(route_rule='open_close', **STALL).instantiate()
        self.assertEqual(load.call_args.args[-1], STALL)


if __name__ == '__main__':
    unittest.main()
