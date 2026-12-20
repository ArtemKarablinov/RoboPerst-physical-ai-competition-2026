"""Scripted MolmoBot and router sessions, printed as one JSON document (fix 2e's `off == stage2-suite-v1` gate).

`test_molmobot_suite2_port.OffReplayTests` runs this file twice, once with `stage2-suite-v1`'s source first on
PYTHONPATH and once with this stage's, and requires the two documents to be equal. Everything it calls exists in
both stages and is called with arguments both accept (no `stall_*` argument: the default is `stall_kick='off'`).
The sessions cover the stalled case `stall_kick='nohist'` would kick, the play-speed and RTC paths, interleaved
sessions with `end_session`, and router sessions of every suite whose routing fix 2d left as it was (RoboLab,
MolmoSpaces, no descriptor), whose FLUX requests are hashed field by field.

    PYTHONPATH=<stage src>:<this dir> python suite2_replay_probe.py <expected roboperst.molmobot dir>
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from roboperst import molmobot as mb
from roboperst.molmobot import router
from roboperst.molmobot.model import MolmoBotModel
from test_molmobot_inpaint import A, H, FakeAgent, encoded
from test_molmobot_router import FakeModel
from test_molmobot_suite import MOLMO_HW, MS_DESC, RL_DESC, ROBOLAB_HW, obs


class StaticAgent(FakeAgent):
    """Every chunk holds the arm at `q` (the stall `stall_kick` would kick) after `moving` moving calls."""

    def __init__(self, q=0.0, moving=1):
        super().__init__(np.zeros((H, A)))
        self.q, self.moving, self.calls = q, moving, 0

    def get_action_chunk(self, images, task_description, state, generator=None):
        c = np.zeros((H, A))
        c[:, :7] = self.q
        if self.calls < self.moving:
            c[:, :7] += np.linspace(0.0, 0.1, H)[:, None]
        self.calls += 1
        return c


def plain(x):
    """JSON-safe, exact: arrays become dtype, shape and sha256 of their bytes plus their values as Python floats."""
    if isinstance(x, np.ndarray) or isinstance(x, np.generic):
        a = np.asarray(x)
        return {'dtype': str(a.dtype), 'shape': list(a.shape), 'sha256': hashlib.sha256(a.tobytes()).hexdigest(),
                'values': [float(v) for v in a.ravel()] if a.size <= 64 else None}
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in sorted(x.items(), key=lambda kv: str(kv[0]))}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, float):
        return repr(x)
    return x


def at_state(q=0.0, task='pick up the egg and place it on the bowl.', **kw):
    o = dict(encoded(task, **kw), **{mb.TASK: task})
    state = np.zeros(8, np.float32)
    state[:7] = q
    o[mb.STATE] = state
    return o


def model_sessions():
    out = {}
    m = MolmoBotModel('ckpt', agent=StaticAgent(), execute_steps=H, max_joint_delta=None)
    out['stalled'] = [m(at_state(), session_id='s') for _ in range(8)]
    m.end_session('s')
    out['stalled_meta'] = m.meta()

    m = MolmoBotModel('ckpt', agent=StaticAgent(moving=3), play_speed=1.75, play_speed_open=1.0)
    out['speed'] = [m(at_state(task=t), session_id=t) for t in ('pick up the mug', 'open the drawer') for _ in range(3)]
    out['speed_meta'] = m.meta()

    want = np.zeros((H, A))
    want[:, :7] = 0.1
    m = MolmoBotModel('ckpt', inpaint='rtc', execute_steps=H, max_joint_delta=None, agent=FakeAgent(want))
    first = m(at_state(), session_id='r')
    prefix = {'actions': [dict(a) for a in first[:4]]}
    out['rtc'] = [first] + [m(at_state(prefix=prefix, latency=0.3), session_id='r') for _ in range(3)]
    out['rtc_meta'] = m.meta()

    m = MolmoBotModel('ckpt', agent=StaticAgent(q=0.05, moving=0))
    seq = []
    for i in range(4):
        seq.append(m(at_state(0.05), session_id='a'))
        seq.append(m(at_state(0.05), session_id='b'))
        if i == 1:
            m.end_session('a')
    out['interleaved'] = seq
    out['interleaved_meta'] = m.meta()
    return out


class HashingFlux(FakeModel):
    def __call__(self, o, *, session_id):
        self.calls.append((session_id, plain(dict(o))))
        return [{'model': self.name}]


def router_sessions():
    bot = MolmoBotModel('ckpt', agent=StaticAgent(), execute_steps=H, max_joint_delta=None)
    flux = HashingFlux('flux3')
    model = router.RouterModel({router.MOLMOBOT: bot, router.FLUX3: router.FluxRoute(flux)}, route_rule='suite_flux')
    codec = router.droid_flux_suite.instantiate().codec
    cases = [
        ('rl2', obs(ROBOLAB_HW, 2, RL_DESC)),
        ('rl1', obs(ROBOLAB_HW, 1, RL_DESC)),
        ('rlframes', obs(ROBOLAB_HW, 2)),
        ('ms', obs(MOLMO_HW, 2, MS_DESC)),
        ('msclose', obs(MOLMO_HW, 2, MS_DESC, task='close the drawer')),
        ('msframes', obs(MOLMO_HW, 2)),
    ]
    answers = {sid: [model(codec.encode(o), session_id=sid) for _ in range(5)] for sid, o in cases}
    for sid, _ in cases:
        model.end_session(sid)
    return {'answers': answers, 'flux_calls': flux.calls, 'flux_ended': flux.ended, 'calls': model.calls,
            'meta': model.meta(), 'bot_agent_calls': bot._agent.calls}


def main():
    expected = Path(sys.argv[1]).resolve()
    here = Path(mb.__file__).resolve().parent
    if here != expected:
        raise SystemExit(f'roboperst.molmobot imported from {here}, expected {expected}')
    print(json.dumps({'model': plain(model_sessions()), 'router': plain(router_sessions())}, sort_keys=True))


if __name__ == '__main__':
    main()
