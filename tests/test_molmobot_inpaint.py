"""Prefix inpainting (`roboperst.molmobot.inpaint`) on fixed noise.

The sampler tests use numpy arrays (the loop only adds and multiplies), so they run without torch. The
`install` test builds a fake flow model and runs only where torch is installed (the VM).
"""

import math
import unittest

import numpy as np
from positronic import keys

from roboperst import molmobot as mb
from roboperst.molmobot import codecs as mb_codecs
from roboperst.molmobot import inpaint
from positronic.policy.codecs import ACTION

from roboperst.molmobot import model as model_mod
from roboperst.molmobot.model import MolmoBotModel, guard_splice

H, A = 16, 8
STEPS = 5


def fixed_noise(seed=0):
    return np.random.default_rng(seed).standard_normal((1, H, A))


def smooth(x):
    """Neighbour averaging along the horizon: the coupling a DiT has between chunk steps."""
    out = x.copy()
    out[:, 1:-1] = (x[:, :-2] + x[:, 1:-1] + x[:, 2:]) / 3
    return out


def toy_velocity(x0, data, coupling=0.0):
    """Velocity of a toy flow model that knows its noise: it estimates the clean chunk from the current point,
    pulls it toward `data`, mixes in a smoothed version of its own estimate, and heads there from x0."""

    def velocity(x, i):
        t = i / STEPS
        clean = data if t == 0 else (x - (1 - t) * x0) / t
        target = (1 - coupling) * data + coupling * smooth(clean)
        return target - x0

    return velocity


def ramp(start, slope):
    return (start + slope * np.arange(H)[:, None] * np.ones((1, A)))[None]


class WeightTests(unittest.TestCase):
    def test_committed_steps(self):
        self.assertEqual(inpaint.committed_steps(0.0, 10, H), 0)
        self.assertEqual(inpaint.committed_steps(None, 10, H), 0)
        self.assertEqual(inpaint.committed_steps(0.4, 10, H), 6)  # ceil(6.0) stays 6
        self.assertEqual(inpaint.committed_steps(0.41, 10, H), 7)
        self.assertEqual(inpaint.committed_steps(0.9, 10, H), 10)  # capped by the prefix
        self.assertEqual(inpaint.committed_steps(5.0, 40, H), H)  # capped by the horizon
        self.assertEqual(inpaint.committed_steps(0.4, 0, H), 0)

    def test_weights(self):
        w = inpaint.prefix_weights(H, d=4, n_prefix=10, tau=2.0, soft=4)
        np.testing.assert_array_equal(w[:4], 1.0)
        np.testing.assert_allclose(w[4:8], [math.exp(-k / 2.0) for k in range(1, 5)])
        np.testing.assert_array_equal(w[8:], 0.0)
        self.assertTrue(np.all(np.diff(w) <= 0))
        # The soft steps stop where the prefix ends.
        w = inpaint.prefix_weights(H, d=4, n_prefix=6, tau=2.0, soft=4)
        self.assertGreater(w[5], 0)
        np.testing.assert_array_equal(w[6:], 0.0)
        np.testing.assert_array_equal(inpaint.prefix_weights(H, 0, 10), 0.0)


class SamplerTests(unittest.TestCase):
    def setUp(self):
        self.x0 = fixed_noise()
        self.data = ramp(0.5, 0.0)  # what the model wants: hold at 0.5
        self.prefix = ramp(0.0, 0.02)  # what the robot is committed to: a slow ramp from 0
        self.d = 5

    def run_sampler(self, prefix=None, weights=None, coupling=0.0):
        return inpaint.sample(toy_velocity(self.x0, self.data, coupling), self.x0, STEPS, prefix, weights)

    def test_without_prefix_matches_the_upstream_loop(self):
        velocity = toy_velocity(self.x0, self.data, 0.3)
        x = self.x0
        for i in range(STEPS):
            x = x + (1.0 / STEPS) * velocity(x, i)
        np.testing.assert_array_equal(self.run_sampler(coupling=0.3), x)
        weights = inpaint.prefix_weights(H, 0, H)[None, :, None]
        np.testing.assert_array_equal(self.run_sampler(self.prefix, weights, coupling=0.3), x)

    def test_prefix_is_reproduced_exactly(self):
        for d in (1, 5, 9, H):
            weights = inpaint.prefix_weights(H, d, H)[None, :, None]
            out = self.run_sampler(self.prefix, weights, coupling=0.5)
            np.testing.assert_array_equal(out[:, :d], self.prefix[:, :d], err_msg=f'd={d}')

    def test_continuity_at_step_d(self):
        d = self.d
        free = self.run_sampler(coupling=0.5)
        # Naive splice: the robot plays the committed prefix, then the unconditioned chunk from step d.
        naive_jump = np.abs(free[0, d] - self.prefix[0, d - 1]).max()
        for soft in (0, 4):
            weights = inpaint.prefix_weights(H, d, H, tau=2.0, soft=soft)[None, :, None]
            out = self.run_sampler(self.prefix, weights, coupling=0.5)
            jump = np.abs(out[0, d] - out[0, d - 1]).max()
            self.assertLess(jump, naive_jump, f'soft={soft}')
            # Far from the prefix the chunk still goes where the model wants.
            np.testing.assert_allclose(out[0, -1], self.data[0, -1], atol=0.05)
        # Soft guidance smooths the boundary further than the hard pin alone.
        hard = self.run_sampler(self.prefix, inpaint.prefix_weights(H, d, H, soft=0)[None, :, None], coupling=0.5)
        soft = self.run_sampler(self.prefix, inpaint.prefix_weights(H, d, H, soft=4)[None, :, None], coupling=0.5)
        self.assertLess(np.abs(soft[0, d] - soft[0, d - 1]).max(), np.abs(hard[0, d] - hard[0, d - 1]).max())


class ParseTests(unittest.TestCase):
    def test_decoded_commands(self):
        class JointPosition:
            def __init__(self, positions):
                self.positions = np.asarray(positions)

        actions = [{'robot_command': JointPosition(np.arange(7) + k), 'target_grip': float(k % 2)} for k in range(3)]
        out = inpaint.parse_prefix({'actions': actions, 'chunk_offset_sec': 0.2, 'observation_offset_sec': 0.0})
        self.assertEqual(out.shape, (3, 8))
        np.testing.assert_array_equal(out[2], [2, 3, 4, 5, 6, 7, 8, 0])

    def test_wire_envelope_and_vectors(self):
        actions = [{'robot_command': {'__cmd__': {'positions': list(range(7))}}, 'target_grip': 1.0}]
        np.testing.assert_array_equal(inpaint.parse_prefix({'actions': actions})[0], list(range(7)) + [1.0])
        np.testing.assert_array_equal(inpaint.parse_prefix([np.arange(8.0)])[0], np.arange(8.0))

    def test_unusable(self):
        self.assertIsNone(inpaint.parse_prefix(None))
        self.assertIsNone(inpaint.parse_prefix({'actions': []}))
        self.assertIsNone(inpaint.parse_prefix({'actions': [{'other': 1}]}))
        self.assertIsNone(inpaint.parse_prefix({'actions': [np.arange(5.0)]}))


class FakeNormalizer:
    """min_max over the joints and the 0..255 grip, like the checkpoint's action normalizer."""

    low = np.array([-3.0] * 7 + [0.0])
    high = np.array([3.0] * 7 + [255.0])

    def normalize(self, x):
        return 2 * (np.asarray(x) - self.low) / (self.high - self.low) - 1

    def unnormalize(self, x):
        return (np.asarray(x) + 1) / 2 * (self.high - self.low) + self.low


class FakePost:
    action_normalizers = {'synthmanip': FakeNormalizer()}

    def _get_normalizer(self, mapping, repo_id):
        return mapping.get(repo_id)


class FakeAgent:
    """Samples with `inpaint.sample` on fixed noise in a normalized space, as the real wrapper does."""

    n_obs_steps = 2
    action_horizon = H
    norm_repo_id = 'synthmanip'

    def __init__(self, want):
        self.action_postprocessor = FakePost()
        self.rtc_inpaint = None
        self.want = FakeNormalizer().normalize(want)[None]  # (1, H, A) normalized
        self.seen = []

    def get_action_chunk(self, images, task_description, state, generator=None):
        x0 = fixed_noise(len(self.seen))
        self.seen.append(self.rtc_inpaint)
        prefix = weights = None
        if self.rtc_inpaint is not None:
            p, w = self.rtc_inpaint
            prefix, weights = p[None], w[None, :, None]
        out = inpaint.sample(toy_velocity(x0, self.want, 0.5), x0, STEPS, prefix, weights)
        return FakeNormalizer().unnormalize(out[0])


def encoded(task='pick up the mug', prefix=None, latency=None):
    raw = {
        keys.EXTERIOR_IMAGE: np.zeros((8, 8, 3), np.uint8),
        keys.WRIST_IMAGE: np.zeros((8, 8, 3), np.uint8),
        keys.JOINTS: np.zeros(7, np.float32),
        keys.GRIP: np.zeros(1, np.float32),
        keys.TASK: task,
    }
    if prefix is not None:
        raw['action_prefix'] = prefix
    if latency is not None:
        raw['estimated_latency_sec'] = latency
    return mb_codecs.MolmoBotObservationCodec().encode(raw)


class ModelTests(unittest.TestCase):
    def want(self):
        w = np.zeros((H, A))
        w[:, :7] = 0.1  # within one joint step of the zero state, so the step limiter keeps it
        return w

    def test_codec_passes_the_rtc_context(self):
        obs = encoded(prefix={'actions': []}, latency=0.3)
        self.assertEqual(obs[mb.PREFIX], {'actions': []})
        self.assertEqual(obs[mb.LATENCY], 0.3)
        self.assertNotIn(mb.PREFIX, encoded())

    def test_rtc_pins_the_prefix(self):
        agent = FakeAgent(self.want())
        model = MolmoBotModel('ckpt', inpaint='rtc', execute_steps=H, max_joint_delta=None, agent=agent)
        model(encoded(prefix={'actions': []}, latency=0.0), session_id='s')
        self.assertIsNone(agent.seen[-1])
        prefix = [np.r_[np.full(7, 0.05 * k), 1.0] for k in range(10)]
        out = model(encoded(prefix={'actions': prefix}, latency=0.25), session_id='s')
        d = math.ceil(0.25 * 15)
        self.assertIsNotNone(agent.seen[-1])
        got = np.stack([a[ACTION] for a in out])
        np.testing.assert_allclose(got[:d], np.stack(prefix)[:d], atol=1e-9)
        self.assertIsNone(agent.rtc_inpaint)  # cleared after the call

    def test_aligned_pins_the_previous_tail(self):
        agent = FakeAgent(self.want())
        model = MolmoBotModel('ckpt', inpaint='aligned', inpaint_lead_steps=6, execute_steps=H, max_joint_delta=None,
                              agent=agent)
        first = np.stack([a[ACTION] for a in model(encoded(), session_id='s')])
        self.assertIsNone(agent.seen[-1])
        second = np.stack([a[ACTION] for a in model(encoded(), session_id='s')])
        np.testing.assert_allclose(second[:6], first[-6:], atol=1e-9)
        model.end_session('s')
        model(encoded(), session_id='s')
        self.assertIsNone(agent.seen[-1])

    def test_aligned_lead_longer_than_the_played_chunk(self):
        # k = 10, execute 16: a skipped answer plays only 6 actions, so the next call goes out at its start; the
        # robot plays A[10..15] and holds A[15] through the rest of the lead (fork-2 review, 2026-11-06).
        agent = FakeAgent(self.want())
        model = MolmoBotModel('ckpt', inpaint='aligned', inpaint_lead_steps=10, execute_steps=H, max_joint_delta=None,
                              agent=agent)
        first = np.stack([a[ACTION] for a in model(encoded(), session_id='s')])
        second = np.stack([a[ACTION] for a in model(encoded(), session_id='s')])
        np.testing.assert_allclose(second[:10], first[6:], atol=1e-9)  # the first answer plays whole
        third = np.stack([a[ACTION] for a in model(encoded(), session_id='s')])
        want = np.concatenate([second[10:], np.repeat(second[-1:], 4, axis=0)])
        np.testing.assert_allclose(third[:10], want, atol=1e-9)
        with self.assertLogs('roboperst.molmobot.model', level='INFO') as logs:
            model.end_session('s')
        self.assertIn('calls=3 inpainted=2 free=1', logs.output[-1])

    def test_lead_tail(self):
        chunk = np.arange(16 * 2, dtype=float).reshape(16, 2)
        np.testing.assert_array_equal(inpaint.lead_tail(chunk, 6, skipped=True), chunk[10:])
        np.testing.assert_array_equal(inpaint.lead_tail(chunk, 6, skipped=False), chunk[10:])
        np.testing.assert_array_equal(inpaint.lead_tail(chunk, 10, skipped=False), chunk[6:])
        got = inpaint.lead_tail(chunk, 10, skipped=True)
        np.testing.assert_array_equal(got, np.concatenate([chunk[10:], np.repeat(chunk[15:], 4, axis=0)]))
        np.testing.assert_array_equal(inpaint.lead_tail(chunk, 20, skipped=True), np.repeat(chunk[15:], 20, axis=0))

    def test_guard_splice(self):
        joints = np.zeros((6, 7))
        joints[3:] = 1.0  # jumps 0.8 rad from the last command at the splice
        prefix = np.zeros((4, 8))
        prefix[:, :7] = 0.2
        got, excess = guard_splice(joints, prefix, 3, 0.1)
        np.testing.assert_array_equal(got[:3], joints[:3])  # rows before d are never played
        # a = 0.3, o = -0.7, n = 7: g[3 + k] = 1 - 0.7 (1 - k / 7), cut at the chunk's end
        np.testing.assert_allclose(got[3:, 0], [0.3, 0.4, 0.5])
        self.assertAlmostEqual(excess, 0.8)
        same, excess = guard_splice(np.full((6, 7), 0.25), prefix, 3, 0.1)
        self.assertAlmostEqual(excess, 0.05)  # within the limit: unchanged
        np.testing.assert_array_equal(same, np.full((6, 7), 0.25))
        long = np.ones((12, 7))
        got, _ = guard_splice(long, prefix, 3, 0.1)
        np.testing.assert_allclose(got[3:11, 0], [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])  # back on the chunk
        for d in (0, 6, 5 + 1, 9):  # no splice, or past the chunk or the prefix
            self.assertEqual(guard_splice(joints, prefix, d, 0.1)[1], 0.0)

    def test_guard_splice_matches_the_fixture(self):
        # Feed fork-2's sessions chunk by chunk, as the server sees them (docs/splice-guard-20261106.md): each new
        # chunk starts at its splice tick behind `d` never-played rows, and the prefix ends at the guarded command
        # before the splice. The result must equal the reference ramp guard on the whole stream.
        import importlib.util
        import pathlib
        root = pathlib.Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location('splice_guard_sim', root / 'scripts' / 'splice_guard_sim.py')
        sg = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sg)
        z = np.load(root / 'tests' / 'fixtures' / 'splice_guard_sessions.npz', allow_pickle=False)
        for i in range(4):
            c, splices = z[f'c{i}'], sorted(int(s) for s in z[f'splices{i}'] if 0 < int(s) < len(z[f'c{i}']))
            want = sg.guard(c, splices, 0.1, 'ramp')
            g = np.asarray(c, dtype=np.float64).copy()
            d = 3
            for j, s in enumerate(splices):
                end = splices[j + 1] if j + 1 < len(splices) else len(c)
                chunk = np.concatenate([np.full((d, 7), 9.0), c[s:end]])
                prefix = np.zeros((d, 8))
                prefix[d - 1, :7] = g[s - 1]
                got, _ = guard_splice(chunk, prefix, d, 0.1)
                g[s:end] = got[d:]
            np.testing.assert_allclose(g, want, atol=1e-12, err_msg=f'session {i}')

    def test_splice_guard_bounds_the_first_played_step(self):
        # The naive splice (inpainted sampling fails here, so the call is retried free): the model wants 1.0
        # everywhere, the observed state is 0 and the previous chunk commanded 0.05 at the splice. The
        # observed-state limiter alone lets joints[d] reach (d + 1) * 0.2, capped at 1.0: a 0.95 rad splice step.
        want = np.zeros((H, A))
        want[:, :7] = 1.0
        prefix = [np.r_[np.full(7, 0.05), 1.0]] * 10
        d = math.ceil(0.25 * 15)
        outs = {}
        for guard in (None, 0.2):
            agent = FakeAgent(want)
            real = agent.get_action_chunk

            def flaky(real=real, agent=agent, **kwargs):
                if agent.rtc_inpaint is not None:
                    raise RuntimeError('boom')
                return real(**kwargs)

            agent.get_action_chunk = flaky
            model = MolmoBotModel('ckpt', inpaint='rtc', execute_steps=H, max_joint_delta=0.2, splice_guard=guard,
                                  agent=agent)
            model(encoded(), session_id='s')
            with self.assertLogs('roboperst.molmobot.model', level='ERROR'):
                out = model(encoded(prefix={'actions': prefix}, latency=0.25), session_id='s')
            outs[guard] = np.stack([a[ACTION] for a in out])
            if guard is not None:
                with self.assertLogs('roboperst.molmobot.model', level='INFO') as logs:
                    model.end_session('s')
                self.assertIn('calls=2 inpainted=0 free=2 clipped=1 max_excess=0.950', logs.output[-1])
        free, ramped = outs[None], outs[0.2]
        self.assertAlmostEqual(np.abs(free[d, :7] - 0.05).max(), 0.95)
        # a = 0.25, o = -0.75, n = 4: the offset decays to 0 over four ticks, then the chunk plays as is
        np.testing.assert_allclose(ramped[d:d + 5, 0], [0.25, 0.4375, 0.625, 0.8125, 1.0])
        np.testing.assert_array_equal(ramped[d + 4:], free[d + 4:])
        np.testing.assert_array_equal(ramped[:d], free[:d])
        np.testing.assert_array_equal(ramped[:, 7], free[:, 7])

    def test_splice_guard_aligned_anchor(self):
        want = np.zeros((H, A))
        want[:, :7] = 0.1
        model = MolmoBotModel('ckpt', inpaint='aligned', inpaint_lead_steps=6, execute_steps=H, max_joint_delta=None,
                              splice_guard=0.01, agent=FakeAgent(want))
        first = np.stack([a[ACTION] for a in model(encoded(), session_id='s')])
        second = np.stack([a[ACTION] for a in model(encoded(), session_id='s')])
        # the router plays second[6:] right after first[-1]
        self.assertLessEqual(np.abs(second[6, :7] - first[-1, :7]).max(), 0.01 + 1e-9)

    def test_splice_guard_needs_inpaint(self):
        with self.assertRaises(ValueError):
            MolmoBotModel('ckpt', splice_guard=0.2, agent=FakeAgent(self.want()))
        with self.assertRaises(ValueError):
            MolmoBotModel('ckpt', inpaint='rtc', splice_guard=0.0, agent=FakeAgent(self.want()))
        model = MolmoBotModel('ckpt', inpaint='rtc', agent=FakeAgent(self.want()))
        self.assertNotIn('splice_guard', model.meta())

    def test_inpainted_sampling_failure_retries_free(self):
        agent = FakeAgent(self.want())
        real = agent.get_action_chunk

        def flaky(**kwargs):
            if agent.rtc_inpaint is not None:
                raise RuntimeError('boom')
            return real(**kwargs)

        agent.get_action_chunk = flaky
        model = MolmoBotModel('ckpt', inpaint='rtc', execute_steps=H, max_joint_delta=None, agent=agent)
        prefix = [np.r_[np.full(7, 0.05), 1.0]] * 10
        with self.assertLogs('roboperst.molmobot.model', level='ERROR'):
            out = model(encoded(prefix={'actions': prefix}, latency=0.25), session_id='s')
        self.assertEqual(len(out), H)
        self.assertIsNone(agent.rtc_inpaint)

    def test_rtc_reads_wire_commands(self):
        # 0.4.3 RTCSchedule sends decoded client commands; over the wire a JointPosition may arrive typed or in
        # the `__cmd__` envelope (positronic/offboard/protocol.py).
        agent = FakeAgent(self.want())
        model = MolmoBotModel('ckpt', inpaint='rtc', execute_steps=H, max_joint_delta=None, agent=agent)
        joints = [np.full(7, 0.03 * k) for k in range(8)]
        prefix = [{'robot_command': {b'__cmd__': {'type': 'joint_position', 'positions': j}}, 'target_grip': 0.0}
                  for j in joints]
        out = np.stack([a[ACTION] for a in model(encoded(prefix={'actions': prefix}, latency=0.2), session_id='s')])
        np.testing.assert_allclose(out[:3, :7], np.stack(joints)[:3], atol=1e-9)

    def test_planning_failure_falls_back(self):
        agent = FakeAgent(self.want())
        model = MolmoBotModel('ckpt', inpaint='rtc', execute_steps=H, agent=agent)
        bad = [{'robot_command': {'type': 'joint_position', 'positions': 'oops'}, 'target_grip': 0.0}] * 5
        with self.assertLogs('roboperst.molmobot.model', level='ERROR'):
            out = model(encoded(prefix={'actions': bad}, latency=0.3), session_id='s')
        self.assertEqual(len(out), H)
        self.assertIsNone(agent.seen[-1])

    def test_no_inpaint_ignores_the_context(self):
        agent = FakeAgent(self.want())
        model = MolmoBotModel('ckpt', execute_steps=H, agent=agent)
        model(encoded(prefix={'actions': [np.zeros(8)] * 10}, latency=0.5), session_id='s')
        self.assertIsNone(agent.seen[-1])

    # inpaint_align='offset' and state_from='prefix_tail' (docs/rtc-adoption.md, 2026-11-06)

    def offset_prefix(self, n=10, offset=-0.5 / 15):
        actions = [np.r_[np.full(7, 0.05 * k), 1.0] for k in range(n)]
        return {'actions': actions, 'chunk_offset_sec': 0.0, 'observation_offset_sec': offset}

    def test_prefix_shift(self):
        self.assertAlmostEqual(inpaint.prefix_shift({'observation_offset_sec': -0.5 / 15}), 0.5)
        self.assertAlmostEqual(inpaint.prefix_shift({b'observation_offset_sec': -0.02}), 0.3)
        self.assertEqual(inpaint.prefix_shift({'actions': []}), 0.0)
        self.assertEqual(inpaint.prefix_shift({'observation_offset_sec': None}), 0.0)
        self.assertEqual(inpaint.prefix_shift({'observation_offset_sec': float('nan')}), 0.0)
        self.assertEqual(inpaint.prefix_shift([np.zeros(8)]), 0.0)

    def test_align_prefix(self):
        n = 6
        prefix = np.zeros((n, 8))
        prefix[:, :7] = 0.1 * np.arange(n)[:, None]
        prefix[:, 7] = [0, 0, 1, 1, 0, 1]
        np.testing.assert_array_equal(inpaint.align_prefix(prefix, 0.0), prefix)
        got = inpaint.align_prefix(prefix, 0.5)
        self.assertEqual(len(got), n - 1)  # the last row would need position n - 0.5
        np.testing.assert_allclose(got[:, :7], 0.1 * (np.arange(n - 1) + 0.5)[:, None] * np.ones((1, 7)))
        np.testing.assert_array_equal(got[:, 7], prefix[1:, 7])  # floor(j + 0.5) = i + 1
        got = inpaint.align_prefix(prefix, 0.3)
        np.testing.assert_allclose(got[:, 0], 0.1 * (np.arange(n - 1) + 0.3))
        np.testing.assert_array_equal(got[:, 7], prefix[:n - 1, 7])  # floor(j + 0.5) = i
        got = inpaint.align_prefix(prefix, -0.4)  # a position below 0 holds the first action
        np.testing.assert_allclose(got[0, :7], prefix[0, :7])
        self.assertIsNone(inpaint.align_prefix(prefix[:1], 0.5))
        self.assertIsNone(inpaint.align_prefix(prefix[:0], 0.0))

    def test_rtc_offset_pins_on_the_new_timeline(self):
        agent = FakeAgent(self.want())
        model = MolmoBotModel('ckpt', inpaint='rtc', inpaint_align='offset', execute_steps=H, max_joint_delta=None,
                              agent=agent)
        out = model(encoded(prefix=self.offset_prefix(), latency=0.25), session_id='s')
        d = math.ceil(0.25 * 15)
        got = np.stack([a[ACTION] for a in out])
        want = 0.05 * (np.arange(d) + 0.5)[:, None] * np.ones((1, 7))
        np.testing.assert_allclose(got[:d, :7], want, atol=1e-9)
        np.testing.assert_array_equal(got[:d, 7], 1.0)
        self.assertEqual(model.meta()['inpaint_align'], 'offset')
        with self.assertLogs('roboperst.molmobot.model', level='INFO') as logs:
            model.end_session('s')
        self.assertIn('shifted=1 mean_shift=0.500', logs.output[-1])
        # 'index' (the default) keeps the old pinning and ignores the offset
        index = MolmoBotModel('ckpt', inpaint='rtc', execute_steps=H, max_joint_delta=None, agent=FakeAgent(self.want()))
        out = np.stack([a[ACTION] for a in index(encoded(prefix=self.offset_prefix(), latency=0.25), session_id='s')])
        np.testing.assert_allclose(out[:d, 0], 0.05 * np.arange(d), atol=1e-9)
        self.assertNotIn('inpaint_align', index.meta())

    def test_rtc_offset_guard_anchor(self):
        # The guard compares the first free row with the resampled prefix at d - 1, the row played just before it.
        want = np.zeros((H, A))
        want[:, :7] = 1.0
        model = MolmoBotModel('ckpt', inpaint='rtc', inpaint_align='offset', execute_steps=H, max_joint_delta=None,
                              splice_guard=0.1, agent=FakeAgent(want))
        out = np.stack([a[ACTION] for a in model(encoded(prefix=self.offset_prefix(), latency=0.25), session_id='s')])
        d = math.ceil(0.25 * 15)
        self.assertLessEqual(np.abs(out[d, :7] - 0.05 * (d - 0.5)).max(), 0.1 + 1e-9)

    def test_offset_needs_rtc(self):
        with self.assertRaises(ValueError):
            MolmoBotModel('ckpt', inpaint='aligned', inpaint_lead_steps=6, inpaint_align='offset',
                          agent=FakeAgent(self.want()))
        with self.assertRaises(ValueError):
            MolmoBotModel('ckpt', inpaint='rtc', inpaint_align='late', agent=FakeAgent(self.want()))

    def test_state_from_prefix_tail(self):
        agent = FakeAgent(self.want())
        states = []
        real = agent.get_action_chunk

        def record(**kwargs):
            states.append(np.array(kwargs['state']))
            return real(**kwargs)

        agent.get_action_chunk = record
        model = MolmoBotModel('ckpt', inpaint='rtc', inpaint_align='offset', state_from='prefix_tail',
                              execute_steps=H, max_joint_delta=None, agent=agent)
        model(encoded(), session_id='s')  # no prefix: the observed state
        np.testing.assert_array_equal(states[-1], np.zeros(8))
        obs = encoded(prefix=self.offset_prefix(), latency=0.25)
        obs[mb.STATE] = np.r_[np.zeros(7), 0.4].astype(np.float32)
        model(obs, session_id='s')
        d = math.ceil(0.25 * 15)
        np.testing.assert_allclose(states[-1][:7], 0.05 * (d - 0.5), atol=1e-6)  # resampled prefix at d - 1
        self.assertAlmostEqual(float(states[-1][7]), 0.4, places=6)  # the gripper stays observed
        self.assertEqual(float(obs[mb.STATE][0]), 0.0)  # the observation itself is not modified
        self.assertEqual(model.meta()['state_from'], 'prefix_tail')
        with self.assertLogs('roboperst.molmobot.model', level='INFO') as logs:
            model.end_session('s')
        self.assertIn('state_swapped=1 max_state_shift=0.175', logs.output[-1])

    def test_state_from_needs_inpaint(self):
        with self.assertRaises(ValueError):
            MolmoBotModel('ckpt', state_from='prefix_tail', agent=FakeAgent(self.want()))
        with self.assertRaises(ValueError):
            MolmoBotModel('ckpt', inpaint='rtc', state_from='future', agent=FakeAgent(self.want()))
        self.assertNotIn('state_from', MolmoBotModel('ckpt', inpaint='rtc', agent=FakeAgent(self.want())).meta())



class SpeedUpTests(unittest.TestCase):
    """`speed_up` / `--model.play_speed` on fixed chunks."""

    @staticmethod
    def ramp(n=16, step=0.05):
        joints = np.outer(np.arange(1, n + 1), np.full(7, step))  # from 0, `step` rad per tick on every joint
        grip = np.where(np.arange(n) < n // 2, 0.0, 1.0)
        return joints, grip

    def test_factor_one_is_the_identity(self):
        joints, grip = self.ramp()
        j, g, capped = model_mod.speed_up(joints, grip, np.zeros(7), 1.0)
        np.testing.assert_array_equal(j, joints)
        np.testing.assert_array_equal(g, grip)
        self.assertEqual(capped, 0)

    def test_one_and_a_half_on_a_ramp(self):
        joints, grip = self.ramp()
        j, g, capped = model_mod.speed_up(joints, grip, np.zeros(7), 1.5)
        self.assertEqual(len(j), math.ceil(16 / 1.5))  # 11 ticks
        np.testing.assert_allclose(j[-1], joints[-1])  # the same end point
        steps = np.diff(np.vstack([np.zeros(7), j]), axis=0)
        np.testing.assert_allclose(steps[:-1], 0.075)  # 1.5x the 0.05 step
        self.assertLessEqual(float(steps[-1].max()), 0.075 + 1e-12)  # the last tick lands on the end
        self.assertEqual(capped, 0)
        # Row j sits at s = 1.5 (j + 1) - 1; the gripper is the nearest input row's.
        s = 1.5 * np.arange(1, 12) - 1
        want = grip[np.clip(np.floor(np.minimum(s, 15) + 0.5).astype(int), 0, 15)]
        np.testing.assert_array_equal(g, want)
        self.assertTrue(set(np.unique(g)) <= {0.0, 1.0})  # nearest, not interpolated

    def test_rows_lie_on_the_path(self):
        rng = np.random.default_rng(0)
        joints = np.cumsum(rng.uniform(-0.04, 0.04, (16, 7)), axis=0)
        j, _, _ = model_mod.speed_up(joints, np.zeros(16), np.zeros(7), 2.0)
        self.assertEqual(len(j), 8)
        np.testing.assert_allclose(j, joints[1::2])  # integer positions: exactly the input rows

    def test_the_cap_slows_the_tick_not_the_path(self):
        joints, grip = self.ramp(step=0.12)  # 1.5x would be 0.18 > 0.145 rad per tick
        j, _, capped = model_mod.speed_up(joints, grip, np.zeros(7), 1.5)
        steps = np.abs(np.diff(np.vstack([np.zeros(7), j]), axis=0)).max(axis=1)
        self.assertTrue(np.all(steps <= model_mod.FRANKA_MAX_STEP + 1e-9))
        np.testing.assert_allclose(steps[:-1], model_mod.FRANKA_MAX_STEP, atol=1e-9)  # as fast as the cap allows
        np.testing.assert_allclose(j[-1], joints[-1])
        self.assertEqual(len(j), math.ceil(16 * 0.12 / model_mod.FRANKA_MAX_STEP))
        self.assertGreater(capped, 0)
        # The cap never goes below 1x: a plan already faster than the cap plays at its own speed.
        fast, _ = self.ramp(step=0.2)
        j, _, capped = model_mod.speed_up(fast, grip, np.zeros(7), 1.5)
        np.testing.assert_allclose(j, fast)
        self.assertEqual(capped, 16)
        _, _, none = model_mod.speed_up(joints, grip, np.zeros(7), 1.5, max_step=None)
        self.assertEqual(none, 0)

    def test_model_plays_the_chunk_faster(self):
        want = np.zeros((H, A))
        want[:, :7] = np.linspace(0.01, 0.16, H)[:, None]  # a ramp from the zero state, 0.01 rad per tick
        base = MolmoBotModel('ckpt', execute_steps=H, max_joint_delta=None, agent=FakeAgent(want))
        fast = MolmoBotModel('ckpt', execute_steps=H, max_joint_delta=None, play_speed=1.5, agent=FakeAgent(want))
        a = np.stack([x[ACTION] for x in base(encoded(), session_id='s')])
        b = np.stack([x[ACTION] for x in fast(encoded(), session_id='s')])
        self.assertEqual(len(a), H)
        self.assertEqual(len(b), math.ceil(H / 1.5))
        np.testing.assert_allclose(b[-1], a[-1], atol=1e-9)
        self.assertNotIn('play_speed', base.meta())
        self.assertEqual(fast.meta()['play_speed'], 1.5)
        with self.assertLogs('roboperst.molmobot.model', level='INFO') as logs:
            fast.end_session('s')
        self.assertIn(f'ticks_in={H} ticks_out={math.ceil(H / 1.5)} capped=0', logs.output[-1])

    def test_pure_pick_rule(self):
        for task in ('pick up the egg.', 'Pick up the metal lock.', 'pick up the slender wooden bat',
                     '  pick up the onion.', 'pick up the inkwell.', 'pick up a red apple.', 'pick up an egg',
                     'pick up the tomato .'):
            self.assertTrue(model_mod.is_pure_pick(task), task)
        for task in ('pick up the knife and place it on the bowl.', 'pick up the cup and put it in the sink.',
                     'Pick up the gray rod and place it next to the aircraft', 'pick up the mug on the table.',
                     'pick up the cup then wave.', 'pick up the ball near the box.', 'pick up the pen, the cup.',
                     'pick up the on/off switch.', 'pick up the cup into the bin',
                     'open the tall dark refrigerator.', 'close the drawer.', 'place the cup on the bowl.', ''):
            self.assertFalse(model_mod.is_pure_pick(task), task)

    def test_play_speed_pick_per_session(self):
        want = np.zeros((H, A))
        want[:, :7] = np.linspace(0.01, 0.16, H)[:, None]
        m = MolmoBotModel('ckpt', execute_steps=H, max_joint_delta=None, play_speed=1.5, play_speed_pick=2.0,
                          agent=FakeAgent(want))
        pick = dict(encoded(), **{mb.TASK: 'pick up the egg.'})
        place = dict(encoded(), **{mb.TASK: 'pick up the egg and place it on the bowl.'})
        self.assertEqual(len(m(pick, session_id='p')), math.ceil(H / 2.0))
        self.assertEqual(len(m(place, session_id='q')), math.ceil(H / 1.5))
        # Fixed on the first call: a later prompt does not change the session's speed.
        self.assertEqual(len(m(place, session_id='p')), math.ceil(H / 2.0))
        self.assertEqual(m.meta()['play_speed_pick'], 2.0)
        self.assertEqual(m.meta()['play_speed'], 1.5)
        with self.assertLogs('roboperst.molmobot.model', level='INFO') as logs:
            m.end_session('p')
            m.end_session('q')
        self.assertIn('play_speed 2.0: session p', logs.output[0])
        self.assertIn('play_speed 1.5: session q', logs.output[1])
        # play_speed 1 with a pick speed: only pick sessions are resampled.
        m1 = MolmoBotModel('ckpt', execute_steps=H, max_joint_delta=None, play_speed_pick=2.0, agent=FakeAgent(want))
        self.assertEqual(len(m1(place, session_id='a')), H)
        self.assertEqual(len(m1(pick, session_id='b')), math.ceil(H / 2.0))
        self.assertEqual(m1.meta()['play_speed'], 1.0)

    def test_play_speed_pick_off_by_default(self):
        want = np.zeros((H, A))
        m = MolmoBotModel('ckpt', execute_steps=H, max_joint_delta=None, play_speed=1.5, agent=FakeAgent(want))
        self.assertNotIn('play_speed_pick', m.meta())
        pick = dict(encoded(), **{mb.TASK: 'pick up the egg.'})
        self.assertEqual(len(m(pick, session_id='p')), math.ceil(H / 1.5))

    def test_play_speed_checks(self):
        with self.assertRaises(ValueError):
            MolmoBotModel('ckpt', play_speed=0.5, agent=FakeAgent(np.zeros((H, A))))
        with self.assertRaises(ValueError):
            MolmoBotModel('ckpt', inpaint='rtc', play_speed=1.5, agent=FakeAgent(np.zeros((H, A))))
        with self.assertRaises(ValueError):
            MolmoBotModel('ckpt', play_speed=1.5, play_max_step=0.0, agent=FakeAgent(np.zeros((H, A))))
        with self.assertRaises(ValueError):
            MolmoBotModel('ckpt', play_speed_pick=0.5, agent=FakeAgent(np.zeros((H, A))))
        with self.assertRaises(ValueError):
            MolmoBotModel('ckpt', inpaint='rtc', play_speed_pick=2.0, agent=FakeAgent(np.zeros((H, A))))


try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'needs torch')
class InstallTests(unittest.TestCase):
    """`install` on a fake flow model with the upstream `generate_actions` signature and loop."""

    def make_model(self):
        class Config:
            action_horizon, action_dim, flow_matching_num_steps, states_mode = H, A, STEPS, None

        class Flow:
            config = Config()

            def __init__(self):
                self.backbone_kwargs = None

            def generate_actions(self, input_ids, attention_mask=None, images=None, use_cache=False, states=None,
                                 num_steps=None, generator=None):
                x = torch.randn((1, H, A), generator=generator)
                for i in range(num_steps or STEPS):
                    x = x + (1.0 / STEPS) * self.action_expert(x, torch.full((1,), i / STEPS), None)
                return x

            def _get_encoder_attention_mask(self, input_ids, attention_mask):
                return None

            def _run_backbone(self, **kw):
                self.backbone_kwargs = kw
                return None, [torch.zeros(1, 3, 4)]

            def _select_layer_states(self, states):
                return states

            def adapt_state_based_on_mode(self, states):
                return states

            def action_expert(self, x, t, layer_states, **kw):
                return torch.full_like(x, 0.5) - x / (1.0 - t.view(-1, 1, 1) + 0.5)

        return Flow()

    def test_matches_upstream_without_prefix_and_pins_with_it(self):
        flow = self.make_model()
        call = dict(input_ids=torch.zeros(1, 3), images='img', states=torch.zeros(1, 8), num_steps=STEPS)
        upstream = flow.generate_actions(**call, generator=torch.Generator().manual_seed(7))
        inpaint.install(flow)
        same = flow.generate_actions(**call, generator=torch.Generator().manual_seed(7))
        torch.testing.assert_close(same, upstream, rtol=0, atol=0)
        self.assertEqual(flow.backbone_kwargs['images'], 'img')
        self.assertIs(flow.backbone_kwargs['use_cache'], False)  # upstream defaults are passed through

        prefix = np.linspace(-1, 1, H * A).reshape(H, A)
        d = 6
        flow.rtc_inpaint = (prefix, inpaint.prefix_weights(H, d, 10))
        out = flow.generate_actions(**call, generator=torch.Generator().manual_seed(7))
        torch.testing.assert_close(out[0, :d], torch.as_tensor(prefix[:d], dtype=out.dtype), rtol=0, atol=0)

    def test_zero_noise_starts_from_zeros(self):
        flow = self.make_model()
        call = dict(input_ids=torch.zeros(1, 3), images='img', states=torch.zeros(1, 8), num_steps=STEPS)
        inpaint.install(flow)
        self.assertIs(flow.rtc_zero_noise, False)
        noisy = flow.generate_actions(**call, generator=torch.Generator().manual_seed(7))
        flow.rtc_zero_noise = True
        a = flow.generate_actions(**call, generator=torch.Generator().manual_seed(7))
        b = flow.generate_actions(**call, generator=torch.Generator().manual_seed(123))
        torch.testing.assert_close(a, b, rtol=0, atol=0)  # the seed no longer matters
        x = torch.zeros((1, H, A))
        for i in range(STEPS):
            x = x + (1.0 / STEPS) * flow.action_expert(x, torch.full((1,), i / STEPS), None)
        torch.testing.assert_close(a, x, rtol=0, atol=0)  # the upstream Euler loop from x0 = 0
        self.assertFalse(torch.equal(a, noisy))

    def test_zero_noise_flag_installs_the_sampler(self):
        class Agent:
            n_obs_steps = 1

        agent = Agent()
        agent.model = self.make_model()
        upstream = agent.model.generate_actions
        m = MolmoBotModel('ckpt', zero_noise=True, agent=agent)
        self.assertIs(agent.model.rtc_zero_noise, True)
        self.assertNotEqual(agent.model.generate_actions, upstream)
        self.assertIs(m.meta()['zero_noise'], True)

        off = Agent()
        off.model = self.make_model()
        m = MolmoBotModel('ckpt', agent=off)
        self.assertFalse(hasattr(off.model, 'rtc_zero_noise'))  # default: upstream sampler untouched
        self.assertNotIn('zero_noise', m.meta())


if __name__ == '__main__':
    unittest.main()
