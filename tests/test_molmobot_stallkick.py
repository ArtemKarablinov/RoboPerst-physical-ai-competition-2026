"""Tests of --model.stall_kick (stage-src-stallkick): the stall detector, its guards, and the three kicks.

Everything runs without torch: the model tests use a scripted agent whose chunks the test controls.
"""

import unittest

import numpy as np

from positronic.policy.codecs import ACTION

from roboperst import molmobot as mb
from roboperst.molmobot import router
from roboperst.molmobot import stall
from roboperst.molmobot.model import GRIPPER_QPOS_CLOSED, MolmoBotModel
from roboperst.molmobot.stall import StallDetector, nudge_joints
from test_molmobot_inpaint import A, H, FakeAgent, encoded

OPEN, CLOSED = 0.0, 255.0  # raw gripper commands (clamp: > 128 closes)


def static_chunk(q, grip=OPEN):
    c = np.zeros((H, A))
    c[:, :7] = q
    c[:, 7] = grip
    return c


def moving_chunk(q, grip=OPEN, span=0.1):
    c = static_chunk(q, grip)
    c[:, :7] += np.linspace(0.0, span, H)[:, None]
    return c


class ScriptAgent(FakeAgent):
    """Returns `script(call, n_images, agent)`; records each call's image count and noise scale."""

    def __init__(self, script):
        super().__init__(np.zeros((H, A)))
        self.script = script
        self.n_images = []
        self.scales = []
        self.rtc_noise_scale = 1.0

    def get_action_chunk(self, images, task_description, state, generator=None):
        self.n_images.append(len(images))
        self.scales.append(self.rtc_noise_scale)
        return self.script(len(self.n_images) - 1, len(images), self)


def obs_at(q=0.0, finger=0.0, task='pick up the egg and place it on the bowl.'):
    o = dict(encoded(), **{mb.TASK: task})
    state = np.zeros(8, np.float32)
    state[:7] = q
    state[7] = finger
    o[mb.STATE] = state
    return o


def make(script, **kw):
    kw.setdefault('execute_steps', H)
    kw.setdefault('max_joint_delta', None)
    agent = ScriptAgent(script)
    return MolmoBotModel('ckpt', agent=agent, **kw), agent


def joints_of(actions):
    return np.array([np.asarray(a[ACTION])[:7] for a in actions])


def feed(det, calls, q=None, grip=None, closed=False):
    """Observe `calls` static calls (chunk at the state, constant grip); returns the indices that triggered."""
    out = []
    for c in calls:
        state = np.zeros(7) if q is None else q(c)
        joints = np.repeat(state[None], H, 0)
        g = np.zeros(H) if grip is None else grip(c)
        if det.observe(c, joints, g, state, closed) is not None:
            out.append(c)
            det.reset()
    return out


class DetectorTests(unittest.TestCase):
    def test_first_call_never_triggers(self):
        det = StallDetector(n=1, use_state=False)
        self.assertEqual(feed(det, [0]), [])
        self.assertEqual(feed(det, [1]), [1])

    def test_static_calls_trigger(self):
        # n=3 with the state criterion: call 0 has no delta, so the first window that can stall is calls 1..3.
        self.assertEqual(feed(StallDetector(n=3), range(4)), [3])
        self.assertEqual(feed(StallDetector(n=3, use_state=False), range(4)), [2])

    def test_window_clears_after_a_trigger(self):
        self.assertEqual(feed(StallDetector(n=3), range(10)), [3, 6, 9])

    def test_moving_chunk_resets(self):
        det = StallDetector(n=3)
        for c in range(4):
            joints = np.zeros((H, 7))
            if c == 2:
                joints[:, 0] = np.linspace(0, 0.05, H)
            self.assertIsNone(det.observe(c, joints, np.zeros(H), np.zeros(7), False))
        self.assertEqual(feed(det, range(4, 7)), [5])  # 3..5 static: 3 is static too

    def test_moving_state_resets(self):
        q = lambda c: np.full(7, 0.03 * c)  # noqa: E731
        self.assertEqual(feed(StallDetector(n=3), range(6), q=q), [])
        self.assertEqual(feed(StallDetector(n=3, use_state=False), range(6), q=q), [2, 5])  # the flag works
        small = lambda c: np.full(7, 0.005 * c)  # noqa: E731
        self.assertEqual(feed(StallDetector(n=3), range(4), q=small), [3])

    def test_gripper_change_blocks(self):
        inside = lambda c: np.r_[np.zeros(H // 2), np.ones(H // 2)]  # noqa: E731
        self.assertEqual(feed(StallDetector(n=3), range(6), grip=inside), [])
        across = lambda c: np.full(H, float(c % 2))  # noqa: E731
        self.assertEqual(feed(StallDetector(n=3), range(6), grip=across), [])
        closed = lambda c: np.ones(H)  # noqa: E731
        self.assertEqual(feed(StallDetector(n=3), range(4), grip=closed), [3])  # a parked closed grip still stalls

    def test_carry_never_triggers(self):
        # Only the state criterion: a carry (gripper closed, chunk moving) whose arm barely moved must not trigger.
        det = StallDetector(n=3, use_cmd=False)
        moving = np.zeros((H, 7))
        moving[:, 1] = np.linspace(0, 0.1, H)
        fired = [det.observe(c, moving, np.ones(H), np.zeros(7), True) for c in range(6)]
        self.assertTrue(all(f is None for f in fired))
        det = StallDetector(n=3, use_cmd=False)
        fired = [det.observe(c, moving, np.zeros(H), np.zeros(7), False) for c in range(4)]
        self.assertIsNotNone(fired[3])  # the same with the gripper open is a stall under state-only

    def test_checks(self):
        for kw in ({'n': 0}, {'eps_cmd': 0}, {'eps_state': -1}, {'use_cmd': False, 'use_state': False}):
            with self.assertRaises(ValueError):
                StallDetector(**kw)

    def test_fmt(self):
        det = StallDetector(n=3)
        w = None
        for c in range(4):
            w = det.observe(c, np.zeros((H, 7)), np.zeros(H), np.zeros(7), False) or w
        self.assertEqual(stall.fmt_window(w), 'calls=1..3 cmd=[0.0000,0.0000,0.0000] dq=[0.0000,0.0000,0.0000] grip=0')


class NudgeTests(unittest.TestCase):
    def test_ramp(self):
        state = np.full(7, 0.2)
        joints = np.repeat(state[None], H, 0)
        direction = np.array([0.0, -2.0, 1.0, 0, 0, 0, 0])
        out, grip = nudge_joints(joints, np.ones(H), state, direction, 0.05, 0.02)
        self.assertEqual(len(out), H + 3)  # ceil(0.05 / 0.02) ramp ticks
        self.assertEqual(len(grip), H + 3)
        steps = np.abs(np.diff(np.vstack([state, out]), axis=0)).max(axis=1)
        self.assertLessEqual(steps.max(), 0.02 + 1e-12)
        np.testing.assert_allclose(out[-1] - state, [0, -0.05, 0.025, 0, 0, 0, 0])
        np.testing.assert_array_equal(grip, 1.0)

    def test_no_direction(self):
        self.assertIsNone(nudge_joints(np.zeros((H, 7)), np.zeros(H), np.zeros(7), np.full(7, 1e-4), 0.05, 0.05))


def stuck_after(k, q0=0.0):
    """Moves on the first `k` agent calls, then returns static chunks at the observed pose."""
    return lambda call, n, agent: moving_chunk(q0) if call < k else static_chunk(q0)


class ModelTests(unittest.TestCase):
    def run_session(self, m, calls, q=0.0, finger=0.0, sid='s'):
        return [m(obs_at(q, finger), session_id=sid) for _ in range(calls)]

    def test_off_is_v36(self):
        base, _ = make(stuck_after(1), play_speed=1.75)
        off, _ = make(stuck_after(1), play_speed=1.75, stall_kick='off')
        a, b = self.run_session(base, 8), self.run_session(off, 8)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(joints_of(x), joints_of(y))
        self.assertNotIn('stall_kick', off.meta())

    def test_detect_logs_only(self):
        base, _ = make(stuck_after(1))
        m, agent = make(stuck_after(1), stall_kick='detect')
        with self.assertLogs('roboperst.molmobot.model', level='INFO') as logs:
            out = self.run_session(m, 8)
            m.end_session('s')
        for x, y in zip(self.run_session(base, 8), out):
            np.testing.assert_array_equal(joints_of(x), joints_of(y))
        trig = [line for line in logs.output if 'stall detect: session s call' in line and '-> no kick' in line]
        self.assertEqual(len(trig), 2)  # calls 3 and 6 (window clears after each)
        self.assertIn('call 3 trigger 1 calls=1..3', trig[0])
        self.assertIn('triggers=2 kicks=0 extra_calls=0', logs.output[-1])
        self.assertEqual(len(agent.n_images), 8)
        self.assertEqual(m.meta()['stall_kick'], 'detect')

    def test_nohist(self):
        def script(call, n, agent):
            return moving_chunk(0.0) if n == 2 and call > 0 else static_chunk(0.0)
        m, agent = make(script, stall_kick='nohist', stall_nohist_calls=2)
        with self.assertLogs('roboperst.molmobot.model', level='INFO') as logs:
            out = self.run_session(m, 6)
        # agent calls: 0 (no history yet), 1, 2, 3 (trigger) + re-sample without history, 4 without, 5 with.
        self.assertEqual(agent.n_images, [2, 4, 4, 4, 2, 2, 4])
        self.assertGreater(stall.chunk_range(joints_of(out[3])), 0.05)  # the re-sample is what plays
        self.assertGreater(stall.chunk_range(joints_of(out[4])), 0.05)
        self.assertEqual(stall.chunk_range(joints_of(out[5])), 0.0)
        self.assertTrue(any('stall nohist: session s call 3 kick 1/3' in line and 'nohist_calls=2' in line
                            for line in logs.output))

    def test_noise_retries_until_it_moves(self):
        def script(call, n, agent):
            if agent.rtc_noise_scale != 1.0 and len([s for s in agent.scales if s != 1.0]) >= 2:
                return moving_chunk(0.0)
            return static_chunk(0.0)
        m, agent = make(script, stall_kick='noise', stall_noise_scale=1.5, stall_noise_tries=3)
        with self.assertLogs('roboperst.molmobot.model', level='INFO') as logs:
            out = self.run_session(m, 4)
        self.assertEqual(agent.scales, [1.0, 1.0, 1.0, 1.0, 1.5, 1.5])  # 2 tries: the second moved
        self.assertEqual(agent.rtc_noise_scale, 1.0)  # restored
        self.assertGreater(stall.chunk_range(joints_of(out[3])), 0.05)
        self.assertTrue(any('tries=2 scale=1.5' in line for line in logs.output))

    def test_noise_keeps_the_widest_when_none_moves(self):
        spans = iter([0.001, 0.015, 0.005])

        def script(call, n, agent):
            if agent.rtc_noise_scale != 1.0:
                return moving_chunk(0.0, span=next(spans))
            return static_chunk(0.0)
        m, agent = make(script, stall_kick='noise')
        out = self.run_session(m, 4)
        self.assertEqual(len(agent.scales), 4 + 3)
        self.assertAlmostEqual(stall.chunk_range(joints_of(out[3])), 0.015)

    def test_nudge(self):
        first = moving_chunk(0.0, span=0.3)  # first chunk heads to +0.3 on every joint

        def script(call, n, agent):
            return first if call == 0 else static_chunk(0.0)
        m, _ = make(script, stall_kick='nudge', stall_nudge_rad=0.05, stall_nudge_step=0.02)
        out = self.run_session(m, 4)
        j = joints_of(out[3])
        self.assertEqual(len(j), H + 3)
        steps = np.abs(np.diff(np.vstack([np.zeros(7), j]), axis=0)).max(axis=1)
        self.assertLessEqual(steps.max(), 0.02 + 1e-6)
        np.testing.assert_allclose(j[-1], 0.05, atol=1e-6)  # toward the first commanded pose

    def test_nudge_at_the_first_pose_uses_the_first_motion(self):
        def script(call, n, agent):
            return moving_chunk(0.0, span=0.2) if call == 0 else static_chunk(0.2)
        m, _ = make(script, stall_kick='nudge', stall_nudge_rad=0.05)
        out = [m(obs_at(0.0), session_id='s')]
        out += self.run_session(m, 4, q=0.2)  # the arm reached the first chunk's end pose, then parked
        self.assertEqual(len(out[3]), H)  # call 1 moved (0 -> 0.2), so the first window is calls 2..4
        np.testing.assert_allclose(joints_of(out[4])[-1], 0.25, atol=1e-6)  # on along the first motion

    def test_kick_cap(self):
        m, agent = make(stuck_after(1), stall_kick='noise', stall_max_kicks=3)
        with self.assertLogs('roboperst.molmobot.model', level='INFO') as logs:
            self.run_session(m, 16)
            m.end_session('s')
        kicks = [line for line in logs.output if ' kick ' in line and '/3 ' in line]
        capped = [line for line in logs.output if '(cap 3)' in line]
        self.assertEqual(len(kicks), 3)
        self.assertEqual(len(capped), 2)  # triggers at calls 3, 6, 9 kick; 12, 15 are logged only
        self.assertIn('triggers=5 kicks=3 extra_calls=9', logs.output[-1])

    def test_carry_with_closed_gripper_and_moving_chunk(self):
        def script(call, n, agent):
            return moving_chunk(0.0, grip=CLOSED, span=0.03)
        m, agent = make(script, stall_kick='nohist', stall_use_cmd=False)
        self.run_session(m, 8, finger=GRIPPER_QPOS_CLOSED)  # state static (the sim is not stepped)
        self.assertEqual(agent.n_images, [2] + [4] * 7)  # no kick

    def test_sessions_are_independent(self):
        m, agent = make(stuck_after(0), stall_kick='detect')
        with self.assertLogs('roboperst.molmobot.model', level='INFO') as logs:
            for _ in range(3):
                m(obs_at(), session_id='a')
                m(obs_at(), session_id='b')
            m(obs_at(), session_id='a')
        trig = [line for line in logs.output if 'stall detect' in line]
        self.assertEqual(len(trig), 1)
        self.assertIn('session a call 3', trig[0])

    def test_kick_failure_keeps_the_chunk(self):
        def script(call, n, agent):
            if n == 2 and call > 0:
                raise RuntimeError('boom')
            return static_chunk(0.0)
        m, _ = make(script, stall_kick='nohist')
        with self.assertLogs('roboperst.molmobot.model', level='INFO'):
            out = self.run_session(m, 5)
        self.assertEqual(len(out[3]), H)

    def test_checks(self):
        agent = lambda: ScriptAgent(stuck_after(0))  # noqa: E731
        bad = [
            {'stall_kick': 'kick'},
            {'stall_kick': 'nohist', 'inpaint': 'rtc'},
            {'stall_kick': 'nohist', 'use_history': False},
            {'stall_kick': 'noise', 'zero_noise': True},
            {'stall_kick': 'noise', 'stall_noise_tries': 0},
            {'stall_kick': 'nudge', 'stall_nudge_rad': 0.2},
            {'stall_kick': 'nudge', 'stall_nudge_step': 0.5},
            {'stall_kick': 'detect', 'stall_n': 0},
            {'stall_kick': 'detect', 'stall_use_cmd': False, 'stall_use_state': False},
        ]
        for kw in bad:
            with self.assertRaises(ValueError, msg=str(kw)):
                MolmoBotModel('ckpt', agent=agent(), **kw)
        meta = MolmoBotModel('ckpt', agent=agent(), stall_kick='nohist').meta()
        self.assertEqual((meta['stall_kick'], meta['stall_n'], meta['stall_nohist_calls']), ('nohist', 3, 2))
        self.assertNotIn('stall_noise_scale', meta)

    def test_router_checks_before_loading(self):
        with self.assertRaises(ValueError):
            router.router_model.override(stall_kick='kick').instantiate()
        with self.assertRaises(ValueError):
            router.router_model.override(stall_kick='noise', inpaint='rtc').instantiate()


class ReplayTests(unittest.TestCase):
    """Synthetic per-call sequences shaped like fork-2's stall taxonomy (1.15 s of sim time per call at 1.75x).

    The real logged sequences replace these once the VM is back (`--model.stall_log_calls=true` prints the same
    records); see docs/stage-src-stallkick-20261109.md.
    """

    def replay(self, cmds, dqs, grips, n=3, eps=0.02):
        det = StallDetector(n=n, eps_cmd=eps, eps_state=eps)
        q = np.zeros(7)
        fired = []
        for c, (cmd, dq, g) in enumerate(zip(cmds, dqs, grips)):
            q = q + dq
            joints = np.repeat(q[None], H, 0)
            joints[:, 0] += np.linspace(0, cmd, H)
            if det.observe(c, joints, np.full(H, g), q, g == 1.0) is not None:
                fired.append(c)
                det.reset()
        return fired

    def test_successful_pick_and_place_never_triggers(self):
        # Reach (moving), a slow fine approach, grasp (grip flips), carry, release, retreat.
        cmds = [0.3, 0.25, 0.1, 0.04, 0.03, 0.025, 0.02, 0.2, 0.3, 0.3, 0.1, 0.05, 0.3]
        dqs = [np.full(7, d) for d in (0, 0.2, 0.08, 0.03, 0.025, 0.02, 0.02, 0.1, 0.2, 0.2, 0.06, 0.03, 0.2)]
        grips = [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0]
        self.assertEqual(self.replay(cmds, dqs, grips), [])

    def test_early_park_triggers_within_four_calls(self):
        cmds = [0.01] * 20
        dqs = [np.zeros(7)] + [np.full(7, 0.003)] * 19
        self.assertEqual(self.replay(cmds, dqs, [0] * 20)[:1], [3])  # ~4.6 s into the episode

    def test_park_over_the_receptacle_while_holding(self):
        cmds = [0.3] * 8 + [0.005] * 8
        dqs = [np.full(7, 0.15)] * 8 + [np.full(7, 0.002)] * 8
        fired = self.replay(cmds, dqs, [0] * 3 + [1] * 13)
        self.assertEqual(fired[:1], [10])  # parked with the object at call 8: kicked 3 calls later


if __name__ == '__main__':
    unittest.main()
