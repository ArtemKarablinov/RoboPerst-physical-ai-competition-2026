"""stage-src-s2suite-v4-guard: input tolerance and hold fallbacks (`roboperst.molmobot.guard`, `RouterModel` with
`guard=True`, the `droid_flux_suite_guard` command).

- `NormaliseTests`, `StateFaultTests`, `CheckChunkTests`, `SafeJointsTests`: the helpers.
- `GuardedObsCodecTests` (fix 1): on valid inputs the encoded observation is r3's exactly (a grid of frame sizes,
  camera counts, descriptors and prompts); a failing part writes a fault and leaves the other parts intact; RGBA,
  grayscale and a lone exterior_2 encode as their RGB / exterior equivalents.
- `RouterGuardTests` (fixes 1-3, 5): faults on the session's own route hold without the model, the other route's are
  ignored; model exceptions, OOM, non-finite and out-of-bounds answers hold; the hold's joints, gripper and length;
  a lock-free call never reaches a model; warnings once per session; the `session end:` line.
- `FluxLivenessTests` (fix 4): a dead backend holds FLUX sessions, is restarted once in the background, the encode
  channel's states are forgotten, the new backend serves; a second death or a failed restart holds from then on.
- `GuardCodecTests`: the outermost codec (normalised frames before camside, a codec failure answered with a hold).
- `PipelineTests`: the command and the pipeline; off = r3; on, valid requests give r3's answers, routes and model
  inputs; the fault-injection requests of cases 1-4 give a decoded chunk, never an error.
- `CamsideSwapTests`, `ChannelResetTests`: the two small changes outside router.py.
"""

import collections
import hashlib
import logging
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from positronic import keys
from positronic.policy.codecs import ACTION
from positronic.vendors import flux3_action

from roboperst import molmobot as mb
from roboperst.molmobot import camside, guard, router
from roboperst.molmobot.flux_client import ENCODE_PENDING, ENCODE_READY, EncodeChannel
from test_molmobot_hold_v3 import Clock, FakeChannel, FakeFlux
from test_molmobot_router import FakeModel
from test_molmobot_suite import MOLMO_HW, MS_DESC, RL_DESC, ROBOLAB_HW, obs

JOINTS = np.array([0.1, -0.2, 0.3, -2.0, 0.5, 1.6, 0.7], np.float32)  # a Franka pose inside the limits


def flux_obs(task='close the drawer', grip=0.25, joints=JOINTS):
    """The router's combined observation as the FLUX route sees it."""
    return {
        'observation/joint_position': joints.copy(),
        'observation/gripper_position': np.array([grip], np.float32),
        'observation/wrist_image_left': np.zeros((4, 4, 3), np.uint8),
        'observation/exterior_image_1_left': np.zeros((4, 4, 3), np.uint8),
        'observation/exterior_image_2_left': np.zeros((4, 4, 3), np.uint8),
        'prompt': task,
        mb.TASK: task,
    }


def plain(x):
    """Comparable form of an encoded observation or answer (arrays as (dtype, shape, bytes))."""
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, np.ndarray) or type(x).__module__ == 'numpy':
        a = np.ascontiguousarray(np.asarray(x))
        return (str(a.dtype), a.shape, hashlib.sha1(a.tobytes()).hexdigest()[:16])
    if hasattr(x, '__dict__') and not isinstance(x, type):
        return (type(x).__name__, plain(vars(x)))
    return x


def chunk(rows=8, joints=JOINTS, grip=1.0):
    return [{ACTION: np.append(joints, np.float32(grip)).astype(np.float32)} for _ in range(rows)]


class ChunkModel(FakeModel):
    """Answers `rows` valid actions (joints JOINTS + 0.01 * call, grip `grip`), or raises `error`, or answers `out`."""

    def __init__(self, name, rows=8, grip=1.0):
        super().__init__(name)
        self.rows, self.grip, self.error, self.out = rows, grip, None, None

    def __call__(self, obs, *, session_id):
        self.calls.append((session_id, obs.get(mb.TASK)))
        if self.error is not None:
            raise self.error
        if self.out is not None:
            return self.out
        return chunk(self.rows, JOINTS + 0.01 * len(self.calls), self.grip)


class FluxChunk(FakeFlux):
    def call_within(self, obs, *, session_id, seconds):
        self.within.append((session_id, round(seconds, 6)))
        if self.error is not None:
            raise self.error
        self.calls.append((session_id, obs.get(mb.TASK)))
        return chunk(self.rows, JOINTS, self.grip)


def make(guard_on=True, flux=None, bot=None, channel=None, **kw):
    bot = bot or ChunkModel(router.MOLMOBOT)
    flux = flux or FluxChunk(rows=32, grip=0.9)
    model = router.RouterModel({router.MOLMOBOT: bot, router.FLUX3: flux}, route_rule='suite_flux',
                               encode_channel=channel, hold=True, clock=Clock(), guard=guard_on, **kw)
    return model, bot, flux


def mb_obs(task='pick up the mug', joints=JOINTS, grip=0.5):
    """The combined observation as the MolmoBot route sees it (r3's codec on valid inputs)."""
    from roboperst.molmobot.model import GRIPPER_QPOS_CLOSED

    o = flux_obs(task, grip, joints)
    o[mb.STATE] = np.append(joints, np.float32(grip * GRIPPER_QPOS_CLOSED)).astype(np.float32)
    o[mb.SUITE] = 'molmo_spaces'
    return o


def logs(cm):
    return [r.getMessage() for r in cm.records]


# -- helpers ------------------------------------------------------------------------------------------------------------
class NormaliseTests(unittest.TestCase):
    def test_three_channels_pass_as_the_same_object(self):
        f = np.zeros((4, 5, 3), np.uint8)
        self.assertIs(guard.normalise_frame(f), f)
        self.assertIsNone(guard.normalise_frame(None))
        o = {keys.EXTERIOR_IMAGE: f, keys.WRIST_IMAGE: f, 'x': 1}
        out, changed = guard.normalise_frames(o)
        self.assertIs(out, o)
        self.assertEqual(changed, [])

    def test_rgba_and_grayscale(self):
        rgb = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
        rgba = np.concatenate([rgb, np.full((4, 5, 1), 255, np.uint8)], axis=2)
        np.testing.assert_array_equal(guard.normalise_frame(rgba), rgb)
        g = np.arange(20, dtype=np.uint8).reshape(4, 5)
        for gray in (g, g[:, :, None]):
            out = guard.normalise_frame(gray)
            self.assertEqual(out.shape, (4, 5, 3))
            for c in range(3):
                np.testing.assert_array_equal(out[:, :, c], g)

    def test_other_shapes_are_left_alone(self):
        for v in (np.zeros((2, 3, 5)), np.zeros(7), 'text', 3):
            self.assertIs(guard.normalise_frame(v), v)

    def test_frames_copy_only_when_changed(self):
        rgba = np.zeros((4, 5, 4), np.uint8)
        o = {keys.WRIST_IMAGE: rgba, keys.EXTERIOR_IMAGE: np.zeros((4, 5, 3), np.uint8)}
        out, changed = guard.normalise_frames(o)
        self.assertIsNot(out, o)
        self.assertEqual(changed, [keys.WRIST_IMAGE])
        self.assertIs(o[keys.WRIST_IMAGE], rgba)  # the caller's dict is not touched
        self.assertEqual(out[keys.WRIST_IMAGE].shape, (4, 5, 3))

    def test_with_exterior(self):
        e2 = np.zeros((4, 5, 3), np.uint8)
        o = {keys.EXTERIOR_IMAGE_2: e2}
        out = guard.with_exterior(o, keys.EXTERIOR_IMAGE)
        self.assertIs(out[keys.EXTERIOR_IMAGE], e2)
        self.assertNotIn(keys.EXTERIOR_IMAGE, o)
        full = {keys.EXTERIOR_IMAGE: e2, keys.EXTERIOR_IMAGE_2: e2}
        self.assertIs(guard.with_exterior(full, keys.EXTERIOR_IMAGE), full)
        empty = {}
        self.assertIs(guard.with_exterior(empty, keys.EXTERIOR_IMAGE), empty)


class StateFaultTests(unittest.TestCase):
    def test_valid(self):
        self.assertIsNone(guard.state_fault({keys.JOINTS: JOINTS, keys.GRIP: np.array([0.3])}))
        self.assertIsNone(guard.state_fault({keys.JOINTS: list(JOINTS), keys.GRIP: 0.3}))

    def test_faults(self):
        ok = {keys.JOINTS: JOINTS, keys.GRIP: np.array([0.3])}
        cases = {
            'robot_state.q missing': {keys.GRIP: 0.3},
            'grip missing': {keys.JOINTS: JOINTS},
            'has 6 values': {**ok, keys.JOINTS: JOINTS[:6]},
            'has 8 values': {**ok, keys.JOINTS: np.append(JOINTS, 0)},
            'q not finite': {**ok, keys.JOINTS: np.where(np.arange(7) == 2, np.nan, JOINTS)},
            'grip not finite': {**ok, keys.GRIP: np.array([np.inf])},
            'grip empty': {**ok, keys.GRIP: np.array([])},
            'unreadable': {**ok, keys.JOINTS: ['a'] * 7},
        }
        for want, o in cases.items():
            got = guard.state_fault(o)
            self.assertIsNotNone(got, want)
            self.assertIn(want.split()[-1] if want != 'robot_state.q missing' else 'missing', got)


class CheckChunkTests(unittest.TestCase):
    def test_valid(self):
        self.assertIsNone(guard.check_chunk(chunk()))
        self.assertIsNone(guard.check_chunk(chunk(grip=0.0)))
        lim = np.append(guard.Q_MAX + 0.09, 1.0)
        self.assertIsNone(guard.check_chunk([{ACTION: lim}]))
        # r3, policy (a): beyond the Panda-FR3 limits is not garbage (MolmoBot sends joint 6 = 3.33; the sim clamps)
        self.assertIsNone(guard.check_chunk([{ACTION: np.append(guard.Q_MAX + 0.5, 1.0)}]))
        self.assertIsNone(guard.check_chunk([{ACTION: np.append(np.full(7, 6.28), 1.0)}]))

    def test_rejected(self):
        nan = chunk()
        nan[3] = {ACTION: np.full(8, np.nan)}
        far = chunk()
        far[1] = {ACTION: np.append(np.where(np.arange(7) == 2, 7.0, JOINTS), 1.0)}  # beyond 2 pi: wrong units
        grip = chunk(grip=3.0)
        short = [{ACTION: np.zeros(7)}]
        for out, cause in ((nan, 'nonfinite'), (far, 'range'), (grip, 'range'), (short, 'shape'), ([], 'shape'),
                           (None, 'shape'), ([{'x': 1}], 'shape')):
            got = guard.check_chunk(out)
            self.assertIsNotNone(got, cause)
            self.assertEqual(got[0], cause)


class LimitEventsTests(unittest.TestCase):
    def test_inside_is_empty(self):
        self.assertEqual(guard.limit_events(chunk()), {})
        self.assertEqual(guard.limit_events([{ACTION: np.append(guard.Q_MAX, 1.0)}]), {})

    def test_reports_the_farthest_value_per_joint(self):
        out = chunk(rows=4)
        for i, v in enumerate((3.2, 3.33, 3.1)):
            out[i] = {ACTION: np.append(np.where(np.arange(7) == 6, v, JOINTS), 1.0)}
        out[3] = {ACTION: np.append(np.where(np.arange(7) == 3, 0.2, JOINTS), 1.0)}  # joint 3's max is -0.0698
        got = guard.limit_events(out)
        self.assertEqual(sorted(got), [3, 6])
        self.assertAlmostEqual(got[6], 3.33, places=5)
        self.assertAlmostEqual(got[3], 0.2, places=5)

    def test_never_raises(self):
        self.assertEqual(guard.limit_events(None), {})
        self.assertEqual(guard.limit_events([{'x': 1}]), {})


class SafeJointsTests(unittest.TestCase):
    def test_first_readable_candidate(self):
        q, filled = guard.safe_joints([None, JOINTS, JOINTS + 1], None)
        np.testing.assert_allclose(q, JOINTS, rtol=0, atol=1e-7)
        self.assertEqual(filled, 0)

    def test_fill_from_last_known_then_home(self):
        bad = JOINTS.astype(np.float64).copy()
        bad[2] = np.nan
        last = np.full(7, 9.0)
        q, filled = guard.safe_joints([bad], last)
        self.assertEqual((q[2], filled), (9.0, 1))
        q, filled = guard.safe_joints([bad[:5]], None)
        np.testing.assert_allclose(q[[2, 5, 6]], guard.HOME_JOINTS[[2, 5, 6]])
        self.assertEqual(filled, 3)
        q, filled = guard.safe_joints([None, 'x'], None)
        np.testing.assert_allclose(q, guard.HOME_JOINTS)
        self.assertEqual(filled, 7)


# -- fix 1: the observation codec ---------------------------------------------------------------------------------------
def r3_codec():
    return router.droid_flux_suite.instantiate().codec


def v4_obs_codec():
    return router.router_flux_suite_guard_obs.instantiate()


class GuardedObsCodecTests(unittest.TestCase):
    def test_valid_inputs_encode_as_r3(self):
        a, b = router.router_flux_suite_obs.instantiate(), v4_obs_codec()
        n = 0
        for hw in (MOLMO_HW, ROBOLAB_HW, (224, 224), (480, 640), (720, 1280)):
            for ext in (1, 2):
                for desc in (None, '', MS_DESC, RL_DESC, 'remote.franka.real'):
                    for task in ('pick up the mug', 'close the drawer', 'put it next to the cup', ''):
                        o = obs(hw, ext, desc, task)
                        o.update({'call_id': 3, 'call_timings': {}, 'robot_state.dq': np.zeros(7, np.float32)})
                        self.assertEqual(plain(a.encode(dict(o))), plain(b.encode(dict(o))), (hw, ext, desc, task))
                        n += 1
        self.assertEqual(n, 200)

    def test_meta_spec_and_decode_as_r3(self):
        a, b = router.router_flux_suite_obs.instantiate(), v4_obs_codec()
        self.assertEqual(a.meta, b.meta)
        for c in (a, b):  # neither has a wire spec (MolmoBot's codec has none); the server never sends it
            with self.assertRaises(NotImplementedError):
                c.to_spec()
        self.assertEqual(plain(a.decode(chunk())), plain(b.decode(chunk())))
        fa, fb = r3_codec(), router.droid_flux_suite_guard.instantiate().codec
        self.assertEqual(fa.meta, fb.meta)
        self.assertEqual(plain(fa.decode(chunk())), plain(fb.decode(chunk())))
        ra, rb = router.droid_flux_suite.instantiate(), router.droid_flux_suite_guard.instantiate()
        self.assertEqual(ra.meta(), rb.meta())
        self.assertEqual(ra.local.to_spec(), rb.local.to_spec())
        self.assertEqual(ra.compress_images, rb.compress_images)

    def test_missing_wrist_is_a_fault_of_both_routes(self):
        o = obs(MOLMO_HW, 2, MS_DESC, 'close the drawer')
        del o[keys.WRIST_IMAGE]
        e = v4_obs_codec().encode(o)
        self.assertEqual(sorted(e[guard.FAULTS]), ['flux3', 'molmobot'])
        self.assertEqual(e[mb.TASK], 'close the drawer')
        self.assertEqual(e[mb.SUITE], 'molmo_spaces')
        np.testing.assert_array_equal(e[guard.HOLD_JOINTS], o[keys.JOINTS])

    def test_a_failing_part_leaves_the_others(self):
        c = v4_obs_codec()
        o = obs(ROBOLAB_HW, 2, RL_DESC, 'pick up the mug')
        with mock.patch.object(type(c._mb), 'encode', side_effect=ValueError('bad')):
            e = c.encode(dict(o))
        self.assertEqual(e[guard.FAULTS], {'molmobot': 'ValueError: bad'})
        ref = router.router_flux_suite_obs.instantiate().encode(dict(o))
        for k in router.FLUX_FIELDS:
            self.assertEqual(plain(e[k]), plain(ref[k]), k)
        with mock.patch.object(type(c._flux._dup), 'encode', side_effect=KeyError('x')), \
                mock.patch.object(type(c._flux._both), 'encode', side_effect=KeyError('x')):
            e = c.encode(dict(o))
        self.assertEqual(list(e[guard.FAULTS]), ['flux3'])
        for k in (mb.EXO_IMAGE, mb.WRIST_IMAGE, mb.STATE, mb.TASK):
            self.assertEqual(plain(e[k]), plain(ref[k]), k)

    def test_rgba_and_grayscale_encode_as_rgb(self):
        c = v4_obs_codec()
        for hw in (MOLMO_HW, ROBOLAB_HW):
            ref = c.encode(obs(hw, 2, None))
            o = obs(hw, 2, None)
            o[keys.EXTERIOR_IMAGE] = np.concatenate([o[keys.EXTERIOR_IMAGE], np.zeros((*hw, 1), np.uint8)], axis=2)
            o[keys.WRIST_IMAGE] = o[keys.WRIST_IMAGE][:, :, 0]  # gray: all three channels were equal
            e = c.encode(o)
            self.assertNotIn(guard.FAULTS, e)
            self.assertEqual(plain({k: v for k, v in e.items() if k != mb.SUITE_INPUTS}),
                             plain({k: v for k, v in ref.items() if k != mb.SUITE_INPUTS}))

    def test_a_lone_exterior_2_serves_both_routes(self):
        c = v4_obs_codec()
        o = obs(MOLMO_HW, 2, MS_DESC)
        del o[keys.EXTERIOR_IMAGE]
        e = c.encode(o)
        self.assertNotIn(guard.FAULTS, e)
        self.assertEqual(int(e[mb.EXO_IMAGE][0, 0, 0]), 20)
        for f in (flux3_action.EXTERIOR_IMAGE_1, flux3_action.EXTERIOR_IMAGE_2):
            a = np.asarray(e[f])
            self.assertEqual(int(a[a.shape[0] // 2, a.shape[1] // 2, 0]), 20, f)
        o = obs(ROBOLAB_HW, 2, RL_DESC)  # RoboLab, both exteriors -> r3's both-views encode is unchanged
        del o[keys.EXTERIOR_IMAGE]
        self.assertNotIn(guard.FAULTS, c.encode(o))

    def test_state_faults(self):
        c = v4_obs_codec()
        for mutate in (lambda o: o.pop(keys.JOINTS), lambda o: o.pop(keys.GRIP),
                       lambda o: o.__setitem__(keys.JOINTS, np.full(7, np.nan, np.float32)),
                       lambda o: o.__setitem__(keys.JOINTS, np.zeros(9, np.float32))):
            o = obs(MOLMO_HW, 2, MS_DESC)
            mutate(o)
            e = c.encode(o)
            self.assertIn('state', e[guard.FAULTS])

    def test_a_third_exterior_is_ignored(self):
        o = obs(MOLMO_HW, 2, MS_DESC)
        o['image.exterior_3'] = np.full((*MOLMO_HW, 3), 40, np.uint8)
        e = v4_obs_codec().encode(dict(o))
        self.assertNotIn(guard.FAULTS, e)
        ref = router.router_flux_suite_obs.instantiate().encode(dict(o))
        self.assertEqual(plain(e), plain(ref))


# -- fixes 1-3, 5: the router -------------------------------------------------------------------------------------------
class RouterGuardTests(unittest.TestCase):
    def call(self, model, o, sid):
        return model(o, session_id=sid)

    def test_valid_answers_and_routes_as_r3(self):
        outs = {}
        for on in (False, True):
            model, bot, flux = make(guard_on=on)
            got = []
            for sid, o in (('m', mb_obs()), ('f', flux_obs())):
                model.prepare(sid, {keys.TASK: o[mb.TASK]})
                for _ in range(3):
                    got.append(plain(model(dict(o), session_id=sid)))
            outs[on] = (got, dict(model._routes), dict(model.calls), bot.calls, flux.calls)
        self.assertEqual(outs[False], outs[True])

    def test_r3_flux_holds_are_unchanged(self):
        res = {}
        for on in (False, True):
            ch = FakeChannel(state=ENCODE_PENDING)
            model, _, flux = make(guard_on=on, channel=ch)
            model.prepare('f', {keys.TASK: 'close the drawer', 'descriptor': RL_DESC})
            with self.assertLogs(router.logger, 'WARNING') as cm:
                out = model(flux_obs(), session_id='f')
            res[on] = (plain(out), [m.split(' elapsed')[0] for m in logs(cm)], flux.calls)
        self.assertEqual(res[False], res[True])

    def test_faults_hold_only_on_their_own_route(self):
        model, bot, flux = make()
        o = mb_obs()
        o[guard.FAULTS] = {'flux3': 'KeyError'}
        model(o, session_id='m')
        self.assertEqual(len(bot.calls), 1)
        o = flux_obs()
        o[guard.FAULTS] = {'molmobot': 'KeyError'}
        model(o, session_id='f')
        self.assertEqual(len(flux.calls), 1)
        for sid, base, fault, m in (('m2', mb_obs, 'molmobot', bot), ('f2', flux_obs, 'flux3', flux),
                                    ('m3', mb_obs, 'state', bot), ('f3', flux_obs, 'codec', flux)):
            n = len(m.calls)
            o = base()
            o[guard.FAULTS] = {fault: 'x'}
            out = model(o, session_id=sid)
            self.assertEqual(len(m.calls), n, sid)
            self.assertIsNone(guard.check_chunk(out))
            np.testing.assert_array_equal(out[0][ACTION][:7], JOINTS)

    def test_a_fault_request_from_the_guard_codec_holds(self):
        model, bot, flux = make()
        req = guard.fault_fields({keys.TASK: 'close the drawer', keys.JOINTS: JOINTS, keys.GRIP: [0.4]},
                                 {'codec': 'boom'})
        out = model(req, session_id='c')
        self.assertEqual(model._routes['c'], router.FLUX3)  # routed by the task the fault request carries
        self.assertEqual((len(out), bot.calls, flux.calls), (32, [], []))
        np.testing.assert_allclose(out[0][ACTION], np.append(JOINTS, 0.4), atol=1e-7)

    def test_exceptions_hold_with_one_traceback_per_kind(self):
        model, bot, flux = make()
        bot.error = RuntimeError('kaput')
        with self.assertLogs(router.logger, 'WARNING') as cm:
            for _ in range(3):
                out = model(mb_obs(), session_id='m')
                self.assertIsNone(guard.check_chunk(out))
        tb = [r for r in cm.records if r.exc_info]
        self.assertEqual(len(tb), 1)
        self.assertEqual(model.hold_causes['m'], collections.Counter(exception=3))
        flux.error = ConnectionError('gone')  # inside r3's FLUX hold path
        out = model(flux_obs(), session_id='f')
        self.assertEqual(len(out), 32)
        self.assertEqual(model.hold_causes['f'], collections.Counter(flux_error=1))

    def test_oom_empties_the_cache(self):
        model, bot, _ = make()

        class OutOfMemoryError(RuntimeError):
            pass

        bot.error = OutOfMemoryError('CUDA out of memory. Tried to allocate 2.00 GiB')
        with mock.patch.object(guard, 'free_cuda') as free, self.assertLogs(router.logger, 'WARNING'):
            model(mb_obs(), session_id='m')
            bot.error = None
            out = model(mb_obs(), session_id='m')
        free.assert_called_once()
        self.assertEqual(model.hold_causes['m'], collections.Counter(oom=1))
        self.assertEqual(len(bot.calls), 2)  # it keeps serving
        self.assertGreater(float(out[0][ACTION][0]), float(JOINTS[0]))

    def test_bad_answers_hold(self):
        model, bot, flux = make()
        for out, cause in ((chunk(grip=np.nan), 'nonfinite'), (chunk(joints=JOINTS + 9), 'range'), ([], 'shape')):
            bot.out = out
            with self.assertLogs(router.logger, 'WARNING'):
                got = model(mb_obs(), session_id='m')
            self.assertIsNone(guard.check_chunk(got))
            self.assertEqual(model.hold_causes['m'][cause], 1)
        flux.rows = 4
        flux.error = None
        orig = flux.call_within
        flux.call_within = lambda o, *, session_id, seconds: [{ACTION: np.full(8, np.inf)}]
        out = model(flux_obs(), session_id='f')
        self.assertEqual(model.hold_causes['f'], collections.Counter(nonfinite=1))
        self.assertIsNone(guard.check_chunk(out))
        flux.call_within = orig

    def test_hold_content(self):
        model, bot, flux = make()
        model(mb_obs(), session_id='m')  # answers 8 rows, grip 1.0
        bot.error = RuntimeError('x')
        with self.assertLogs(router.logger, 'WARNING'):
            out = model(mb_obs(joints=JOINTS + 0.5), session_id='m')
        self.assertEqual(len(out), 8)
        np.testing.assert_allclose(out[-1][ACTION], np.append(JOINTS + 0.5, 1.0), atol=1e-6)
        # first call of a MolmoBot session: 16 rows, measured gripper
        with self.assertLogs(router.logger, 'WARNING'):
            out = model(mb_obs(grip=0.25), session_id='m2')
        self.assertEqual(len(out), router.MOLMOBOT_HOLD_CHUNK)
        self.assertAlmostEqual(float(out[0][ACTION][7]), 0.25, places=6)
        # a FLUX session: the last answer's length and gripper
        model(flux_obs(), session_id='f')
        o = flux_obs()
        o[guard.FAULTS] = {'state': 'robot_state.q not finite'}
        o['observation/joint_position'] = np.where(np.arange(7) == 1, np.nan, JOINTS + 0.2).astype(np.float32)
        with self.assertLogs(router.logger, 'WARNING') as cm:
            out = model(o, session_id='f')
        self.assertEqual(len(out), 32)
        q = out[0][ACTION][:7]
        self.assertAlmostEqual(float(q[1]), float(JOINTS[1]), places=6)  # from the last finite measurement
        self.assertAlmostEqual(float(q[0]), float(JOINTS[0] + 0.2), places=6)
        self.assertAlmostEqual(float(out[0][ACTION][7]), 0.9, places=6)
        self.assertTrue(any('filled=1' in m for m in logs(cm)))

    def test_lock_free_calls_never_reach_a_model(self):
        model, bot, _ = make()
        model.prepare('m', {keys.TASK: 'pick up the mug'})
        model(mb_obs(), session_id='m')
        model.force_hold('m', 'lock wait over 9.000 s')
        out = model(mb_obs(), session_id='m')
        self.assertEqual(len(bot.calls), 1)
        self.assertEqual(model.hold_causes['m'], collections.Counter(lock_free=1))
        self.assertIsNone(guard.check_chunk(out))

    def test_input_fault_warns_once_per_session(self):
        model, _, _ = make()
        with self.assertLogs(router.logger, 'DEBUG') as cm:
            for sid in ('a', 'a', 'a', 'b'):
                o = mb_obs()
                o[guard.FAULTS] = {'molmobot': "KeyError: 'image.wrist'"}
                model(o, session_id=sid)
        warn = [r for r in cm.records if r.levelno >= logging.WARNING and 'guard hold' in r.getMessage()]
        self.assertEqual([r.getMessage().split()[2] for r in warn], ['session=a', 'session=b'])

    def test_session_end_line(self):
        model, bot, _ = make()
        model(mb_obs(), session_id='m')
        bot.error = RuntimeError('x')
        with self.assertLogs(router.logger, 'WARNING'):
            model(mb_obs(), session_id='m')
        with self.assertLogs(router.logger, 'INFO') as cm:
            model.end_session('m')
            model(flux_obs(), session_id='f')
            model.end_session('f')
        ends = [m for m in logs(cm) if m.startswith('session end:')]
        self.assertEqual(ends, ["session end: session=m route=molmobot calls=2 holds=1 causes={'exception': 1} limits=0",
                                'session end: session=f route=flux3 calls=1 holds=0 causes={} limits=0'])
        self.assertNotIn('m', model.hold_causes)

    def test_off_logs_no_session_end_line(self):
        model, _, _ = make(guard_on=False)
        model(mb_obs(), session_id='m')
        with self.assertLogs(router.logger, 'INFO') as cm:
            router.logger.info('x')
            model.end_session('m')
        self.assertFalse(any(m.startswith('session end:') for m in logs(cm)))


# -- fix 4: FLUX liveness ----------------------------------------------------------------------------------------------
class Backend:
    def __init__(self):
        self.code = None

    def poll(self):
        return self.code


class DeadFlux(FluxChunk):
    def __init__(self, **kw):
        super().__init__(**kw)
        self._backend = Backend()
        self.closed = False

    def close(self):
        self.closed = True


class HoldDtypeTests(unittest.TestCase):
    """r3 fix: a hold keeps the float dtype of the session's answers (MolmoBot float64, FLUX float32), because
    positronic's episode recorder fixes each signal's dtype at its first value and raises on a change, which ends the
    eval worker (seen 4 times in the 13 Nov FLUX raw-vs-JPEG pair, on cause=range holds of MolmoBot sessions)."""

    @staticmethod
    def f64_chunk(rows=16, joints=JOINTS, grip=1.0):
        return [{ACTION: np.append(np.asarray(joints, np.float64), grip).astype(np.float64)} for _ in range(rows)]

    @staticmethod
    def recorder():
        try:
            from positronic.dataset.vector import SimpleSignalWriter
        except ImportError:  # pragma: no cover - the stage venv has positronic
            raise unittest.SkipTest('positronic not importable')
        import tempfile
        return SimpleSignalWriter(Path(tempfile.mkdtemp()) / 'robot_command.joints.parquet')

    def feed(self, writer, out):
        for step in out:  # as the harness records the decoded joint command, one value per action
            writer._normalize_value(np.asarray(step[ACTION])[:7].copy())

    def test_molmobot_hold_after_a_float64_answer_is_float64(self):
        model, bot, _ = make()
        bot.out = self.f64_chunk()
        first = model(mb_obs(), session_id='m')
        self.assertEqual(first[0][ACTION].dtype, np.float64)
        bad = self.f64_chunk()
        bad[3][ACTION][6] = np.nan
        bot.out = bad
        with self.assertLogs(router.logger, 'WARNING'):
            held = model(mb_obs(), session_id='m')
        self.assertEqual(model.hold_causes['m'], collections.Counter(nonfinite=1))
        self.assertEqual({s[ACTION].dtype for s in held}, {np.dtype(np.float64)})
        np.testing.assert_array_equal(held[0][ACTION][:7], JOINTS.astype(np.float64))
        bot.out = self.f64_chunk()
        after = model(mb_obs(), session_id='m')
        w = self.recorder()
        for out in (first, held, after):
            self.feed(w, out)

    def test_hold_first_takes_the_route_dtype(self):
        model, bot, flux = make()
        o = mb_obs()
        o[guard.FAULTS] = {'image': 'bad jpeg'}
        held = model(o, session_id='m')
        self.assertEqual(held[0][ACTION].dtype, np.float64)
        bot.out = self.f64_chunk()
        w = self.recorder()
        self.feed(w, held)
        self.feed(w, model(mb_obs(), session_id='m'))
        o = flux_obs()
        o[guard.FAULTS] = {'codec': 'x'}
        fheld = model(o, session_id='f')
        self.assertEqual(fheld[0][ACTION].dtype, np.float32)
        w = self.recorder()
        self.feed(w, fheld)
        self.feed(w, model(flux_obs(), session_id='f'))

    def test_flux_holds_stay_float32(self):
        model, _, flux = make()
        a = model(flux_obs(), session_id='f')
        flux.error = RuntimeError('x')
        with self.assertLogs(router.logger, 'WARNING'):
            h = model(flux_obs(), session_id='f')
        self.assertEqual((a[0][ACTION].dtype, h[0][ACTION].dtype), (np.dtype(np.float32), np.dtype(np.float32)))
        w = self.recorder()
        self.feed(w, a)
        self.feed(w, h)

    def test_the_recorder_does_reject_a_dtype_change(self):
        w = self.recorder()
        w._normalize_value(np.zeros(7, np.float64))
        with self.assertRaisesRegex(ValueError, 'dtype'):
            w._normalize_value(np.zeros(7, np.float32))

    def test_end_session_forgets_the_dtype(self):
        model, bot, _ = make()
        bot.out = self.f64_chunk()
        model(mb_obs(), session_id='m')
        self.assertIn('m', model._answer_dtype)
        model.end_session('m')
        self.assertNotIn('m', model._answer_dtype)

    def test_guard_off_records_nothing(self):
        model, bot, _ = make(guard_on=False)
        bot.out = self.f64_chunk()
        model(mb_obs(), session_id='m')
        self.assertEqual(model._answer_dtype, {})


class RangePolicyTests(unittest.TestCase):
    """r3, policy (a): a joint beyond the Panda-FR3 limits goes out unchanged, as in r3, logged per answer (session,
    joint, value) and counted in `session end:`. Garbage (beyond 2 pi, non-finite, a bad shape, a gripper outside
    [-0.5, 1.5]) still holds."""

    def crash_chunk(self):  # the 13 Nov crash answers: MolmoBot float64, joint 6 = 3.33 in one action
        out = HoldDtypeTests.f64_chunk()
        out[12][ACTION][6] = 3.329
        return out

    def test_out_of_limit_answer_goes_out_unchanged(self):
        got = {}
        for on in (False, True):
            model, bot, _ = make(guard_on=on)
            bot.out = self.crash_chunk()
            with self.assertLogs(router.logger, 'INFO') as cm:
                out = model(mb_obs(), session_id='m')
                model.end_session('m')
            got[on] = (plain(out), bot.calls)
            if on:
                self.assertEqual(model.hold_count, 0)
                lines = [m for m in logs(cm) if m.startswith('guard limit:')]
                self.assertEqual(lines, ['guard limit: session=m route=molmobot call=1 joints={6: 3.329} events=1'])
                ends = [m for m in logs(cm) if m.startswith('session end:')]
                self.assertEqual(ends, ['session end: session=m route=molmobot calls=1 holds=0 causes={} limits=1'])
        self.assertEqual(got[False], got[True])

    def test_flux_answers_are_counted_too(self):
        model, _, flux = make()
        flux.rows = 32
        with mock.patch.object(type(flux), 'call_within', lambda self, o, *, session_id, seconds: chunk(
                32, np.where(np.arange(7) == 0, 3.0, JOINTS), 0.9)), self.assertLogs(router.logger, 'INFO') as cm:
            out = model(flux_obs(), session_id='f')
        self.assertEqual(model.limit_events['f'], 1)
        self.assertAlmostEqual(float(out[0][ACTION][0]), 3.0, places=6)
        self.assertTrue(any(m.startswith('guard limit: session=f route=flux3') for m in logs(cm)))

    def test_garbage_still_holds(self):
        for mutate, cause in ((lambda a: a.__setitem__(2, 7.0), 'range'), (lambda a: a.__setitem__(7, 3.0), 'range'),
                              (lambda a: a.__setitem__(4, np.inf), 'nonfinite')):
            model, bot, _ = make()
            out = HoldDtypeTests.f64_chunk()
            mutate(out[5][ACTION])
            bot.out = out
            with self.assertLogs(router.logger, 'WARNING'):
                model(mb_obs(), session_id='m')
            self.assertEqual(model.hold_causes['m'], collections.Counter({cause: 1}))
            self.assertEqual(model.limit_events['m'], 0)

    def test_the_crash_answers_replay_through_the_recorder(self):
        """The 4 crash requests of 13 Nov, replayed: answer, the out-of-limit answer, answer, then a hold, all through
        positronic's recorder for every answer field."""
        model, bot, _ = make()
        writers = {}
        for out in ((bot.__setattr__('out', HoldDtypeTests.f64_chunk()), model(mb_obs(), session_id='m'))[1],
                    (bot.__setattr__('out', self.crash_chunk()), model(mb_obs(), session_id='m'))[1],
                    (bot.__setattr__('error', RuntimeError('x')), model(mb_obs(), session_id='m'))[1]):
            AnswerFormTests.record(writers, out)
        self.assertEqual(model.hold_causes['m'], collections.Counter(exception=1))


class AnswerFormTests(unittest.TestCase):
    """Coordinator, 13 Nov: every answer of a session (model, hold, hold-first, after a backend restart) has the
    route's stock form: the same keys, and for every key the same dtype and shape, so positronic's recorder (which
    fixes both at the first value of each signal) takes all of them."""

    @staticmethod
    def form(out):
        return [tuple(sorted((k, str(np.asarray(v).dtype), np.asarray(v).shape) for k, v in step.items()))
                for step in out]

    @staticmethod
    def record(writers, out):
        for step in out:
            for k, v in step.items():
                if k not in writers:
                    writers[k] = HoldDtypeTests.recorder()
                writers[k]._normalize_value(np.asarray(v).copy())

    def check(self, stock, outs):
        want = set(self.form(stock))
        self.assertEqual(len(want), 1, want)
        writers = {}
        self.record(writers, stock)
        for label, out in outs:
            self.assertEqual(set(self.form(out)), want, label)
            self.record(writers, out)

    def test_molmobot_route(self):
        model, bot, _ = make()
        o = mb_obs()
        o[guard.FAULTS] = {'image': 'bad jpeg'}
        first = model(o, session_id='m')  # hold first
        bot.out = HoldDtypeTests.f64_chunk(rows=13)  # the stock answer: float64 (8,), speed-up length
        stock = model(mb_obs(), session_id='m')
        outs = [('hold first', first)]
        bot.out, bot.error = None, RuntimeError('x')
        with self.assertLogs(router.logger, 'WARNING'):
            outs.append(('exception', model(mb_obs(), session_id='m')))

        class OutOfMemoryError(RuntimeError):
            pass

        bot.error = OutOfMemoryError('CUDA out of memory')
        with mock.patch.object(guard, 'free_cuda'), self.assertLogs(router.logger, 'WARNING'):
            outs.append(('oom', model(mb_obs(), session_id='m')))
        bot.error = None
        bad = HoldDtypeTests.f64_chunk()
        bad[2][ACTION][1] = np.nan
        bot.out = bad
        with self.assertLogs(router.logger, 'WARNING'):
            outs.append(('nonfinite', model(mb_obs(), session_id='m')))
        o = mb_obs()
        o[guard.FAULTS] = {'state': 'x'}
        outs.append(('state fault', model(o, session_id='m')))
        bot.out = RangePolicyTests().crash_chunk()
        outs.append(('out of limits', model(mb_obs(), session_id='m')))
        bot.out = HoldDtypeTests.f64_chunk()
        outs.append(('answer', model(mb_obs(), session_id='m')))
        self.check(stock, outs)

    def test_flux_route_across_a_backend_restart(self):
        old, new = DeadFlux(rows=32, grip=0.9), DeadFlux(rows=32, grip=0.1)
        ch = FakeChannel(state=ENCODE_READY)
        ch.reset_states = mock.Mock()
        model = router.RouterModel({router.MOLMOBOT: ChunkModel(router.MOLMOBOT), router.FLUX3: router.FluxRoute(old)},
                                   route_rule='suite_flux', encode_channel=ch, hold=True, clock=Clock(), guard=True,
                                   flux_restart=lambda: new)
        o = flux_obs()
        o[guard.FAULTS] = {'codec': 'x'}
        outs = [('hold first', model(o, session_id='f'))]
        stock = model(flux_obs(), session_id='f')
        old._backend.code = 1
        with self.assertLogs(router.logger, 'WARNING'):
            outs.append(('flux down', model(flux_obs(), session_id='f')))
            deadline = time.monotonic() + 5
            while model._flux_state != 'up' and time.monotonic() < deadline:
                time.sleep(0.01)
        self.assertEqual(model.flux_restarts, 1)
        outs.append(('after restart', model(flux_obs(), session_id='f')))
        new.error = RuntimeError('x')
        with self.assertLogs(router.logger, 'WARNING'):
            outs.append(('flux error', model(flux_obs(), session_id='f')))
        self.check(stock, outs)


class FluxLivenessTests(unittest.TestCase):
    def setUp(self):
        self.old = DeadFlux(rows=32, grip=0.9)
        self.new = DeadFlux(rows=32, grip=0.1)
        self.gate = threading.Event()
        self.restarts = 0
        self.fail = False

    def restart(self):
        self.restarts += 1
        self.gate.wait(5)
        if self.fail:
            raise RuntimeError('no GPU')
        return self.new

    def make(self):
        ch = FakeChannel(state=ENCODE_READY)
        ch.reset_states = mock.Mock()
        model = router.RouterModel({router.MOLMOBOT: ChunkModel(router.MOLMOBOT),
                                    router.FLUX3: router.FluxRoute(self.old)}, route_rule='suite_flux',
                                   encode_channel=ch, hold=True, clock=Clock(), guard=True,
                                   flux_restart=self.restart)
        return model, ch

    def test_alive_and_replace(self):
        r = router.FluxRoute(self.old)
        self.assertTrue(r.alive())
        self.old._backend.code = -9
        self.assertFalse(r.alive())
        self.assertIs(r.replace(self.new), self.old)
        self.assertTrue(r.alive())
        self.assertTrue(router.FluxRoute(FakeModel('x')).alive())

    def test_dead_backend_holds_restarts_once_and_resumes(self):
        model, ch = self.make()
        raw = {keys.TASK: 'close the drawer', 'descriptor': RL_DESC}
        self.assertIsNone(model.hold_now('f', raw))
        model(flux_obs(), session_id='f')
        self.old._backend.code = 1
        with self.assertLogs(router.logger, 'WARNING') as cm:
            reason = model.hold_now('f', raw)
            self.assertTrue(reason.startswith('flux down'))
            out = model(flux_obs(), session_id='f')  # answered without the lock
            self.assertEqual(model.hold_now('m', {keys.TASK: 'pick up the mug', 'descriptor': MS_DESC}), None)
            out2 = model(flux_obs(), session_id='f')  # still restarting
            self.gate.set()
            deadline = time.monotonic() + 5
            while model._flux_state != 'up' and time.monotonic() < deadline:
                time.sleep(0.01)
        self.assertEqual((model._flux_state, self.restarts, model.flux_restarts), ('up', 1, 1))
        self.assertEqual(len(self.old.calls), 1)
        self.assertEqual((len(out), len(out2)), (32, 32))
        self.assertTrue(self.old.closed)
        ch.reset_states.assert_called_once()
        self.assertEqual(model.hold_causes['f'], collections.Counter(flux_down=2))
        self.assertTrue(any('restarting it once' in m for m in logs(cm)))
        out = model(flux_obs(), session_id='f')
        self.assertEqual(len(self.new.calls), 1)
        self.assertAlmostEqual(float(out[-1][ACTION][7]), 0.1, places=6)
        # a second death is not restarted
        self.new._backend.code = 1
        with self.assertLogs(router.logger, 'WARNING'):
            self.assertTrue(model.hold_now('f', raw).startswith('flux down'))
            model(flux_obs(), session_id='f')
        self.assertEqual((model._flux_state, self.restarts), ('failed', 1))

    def test_failed_restart_holds_from_then_on(self):
        model, _ = self.make()
        self.fail = True
        self.gate.set()
        self.old._backend.code = 1
        with self.assertLogs(router.logger, 'WARNING'):
            model(flux_obs(), session_id='f')
            deadline = time.monotonic() + 5
            while model._flux_state == 'restarting' and time.monotonic() < deadline:
                time.sleep(0.01)
            out = model(flux_obs(), session_id='f')
        self.assertEqual(model._flux_state, 'failed')
        self.assertEqual(len(out), 32)
        self.assertEqual(self.old.calls, [])

    def test_molmobot_sessions_are_served_while_flux_is_down(self):
        model, _ = self.make()
        self.old._backend.code = 1
        bot = model._models[router.MOLMOBOT]
        with self.assertLogs(router.logger, 'WARNING'):
            model(flux_obs(), session_id='f')
        out = model(mb_obs(), session_id='m')
        self.assertEqual(len(bot.calls), 1)
        self.assertEqual(len(out), 8)
        self.gate.set()

    def test_a_failed_flux_call_checks_the_backend(self):
        model, _ = self.make()
        self.old.error = ConnectionError('closed')
        self.old._backend.code = 1
        with self.assertLogs(router.logger, 'WARNING'):
            model(flux_obs(), session_id='f')  # r3 hold path: the error holds; the next call sees the dead backend
            model(flux_obs(), session_id='f')
        self.assertEqual(model.flux_restarts, 1)
        self.gate.set()


# -- the outermost codec ------------------------------------------------------------------------------------------------
class Inner:
    def __init__(self, fail=None):
        self.fail = fail
        self.encoded = []

    def wrap(self, function):
        def call(obs):
            if self.fail:
                raise self.fail
            self.encoded.append(obs)
            return ('dec', function({'enc': obs}))
        return call

    def decode(self, data):
        return ('dec', data)

    meta = {'m': 1}
    training_encoder = 'te'

    def encode(self, data):
        return {'enc': data}

    def to_spec(self):
        return {'spec': 1}


class GuardCodecTests(unittest.TestCase):
    def test_passes_through(self):
        inner = Inner()
        c = guard.GuardCodec(inner)
        self.assertIs(c.inner, inner)
        self.assertEqual((c.meta, c.training_encoder, c.to_spec(), c.encode({'a': 1}), c.decode(2)),
                         ({'m': 1}, 'te', {'spec': 1}, {'enc': {'a': 1}}, ('dec', 2)))
        o = {keys.WRIST_IMAGE: np.zeros((2, 2, 3), np.uint8)}
        self.assertEqual(c.wrap(lambda e: 'ok')(o), ('dec', 'ok'))
        self.assertIs(inner.encoded[0], o)

    def test_frames_are_normalised_first(self):
        inner = Inner()
        c = guard.GuardCodec(inner)
        with self.assertLogs(guard.logger, 'WARNING') as cm:
            call = c.wrap(lambda e: 'ok')
            for _ in range(2):
                call({keys.WRIST_IMAGE: np.zeros((2, 2, 4), np.uint8)})
        self.assertEqual(inner.encoded[0][keys.WRIST_IMAGE].shape, (2, 2, 3))
        self.assertEqual(len([m for m in logs(cm) if 'normalised' in m]), 1)

    def test_a_codec_failure_asks_the_model_for_a_hold(self):
        c = guard.GuardCodec(Inner(fail=KeyError('image.wrist')))
        seen = []
        with self.assertLogs(guard.logger, 'WARNING') as cm:
            out = c.wrap(lambda req: seen.append(req) or 'hold')({keys.TASK: 'close it', keys.JOINTS: JOINTS})
        self.assertEqual(out, ('dec', 'hold'))
        self.assertEqual(seen[0][guard.FAULTS], {'codec': "KeyError: 'image.wrist'"})
        self.assertEqual(seen[0][mb.TASK], 'close it')
        self.assertTrue(cm.records[0].exc_info)

    def test_a_failing_hold_raises_the_original_error(self):
        c = guard.GuardCodec(Inner(fail=ValueError('first')))

        def model(req):
            raise RuntimeError('second')

        with self.assertLogs(guard.logger, 'WARNING'), self.assertRaisesRegex(ValueError, 'first'):
            c.wrap(model)({})


# -- the command and the pipeline ---------------------------------------------------------------------------------------
def fake_load(path, sha256=None):
    s = mock.Mock(return_value=-20.0)
    s.sha256 = 'f' * 64
    return s


def board(hw=MOLMO_HW, desc=MS_DESC, task='pick up the mug'):
    o = obs(hw, 2, desc, task)
    o.update({'call_id': 1, 'call_timings': {}, 'robot_state.dq': np.zeros(7, np.float32),
              'robot_state.ee_pose': np.zeros(7, np.float32), 'robot_state.status': 0})
    return o


def injections():
    """The requests of fault-injection cases 1-4 that the CPU can build (the frame and state cases)."""
    out = []
    for hw in (MOLMO_HW, ROBOLAB_HW):
        for desc in ('remote.unknown.rig', None, '', 'missing'):
            o = board(hw, None if desc == 'missing' else desc, 'close the drawer')
            if desc == 'missing':
                o.pop('descriptor', None)
            out.append((f'descriptor {desc!r} {hw}', o))
    for hw in ((224, 224), (480, 640), (720, 1280)):
        out.append((f'frames {hw}', board(hw, None)))
    o = board()
    del o[keys.EXTERIOR_IMAGE_2]
    out.append(('one exterior', o))
    o = board()
    o['image.exterior_3'] = o[keys.EXTERIOR_IMAGE].copy()
    out.append(('third exterior', o))
    for task in ('pick up the mug', 'close the drawer'):
        o = board(task=task)
        del o[keys.WRIST_IMAGE]
        out.append((f'no wrist ({task})', o))
        o = board(task=task)
        o[keys.EXTERIOR_IMAGE] = np.concatenate([o[keys.EXTERIOR_IMAGE], np.zeros((*MOLMO_HW, 1), np.uint8)], 2)
        out.append((f'rgba ({task})', o))
        o = board(task=task)
        o[keys.WRIST_IMAGE] = o[keys.WRIST_IMAGE][:, :, 0]
        out.append((f'gray ({task})', o))
        o = board(task=task)
        del o[keys.JOINTS]
        out.append((f'no q ({task})', o))
        o = board(task=task)
        o[keys.JOINTS] = np.where(np.arange(7) == 3, np.nan, o[keys.JOINTS]).astype(np.float32)
        out.append((f'nan q ({task})', o))
        o = board(task=task)
        o[keys.JOINTS] = np.zeros(6, np.float32)
        out.append((f'short q ({task})', o))
    for task in ('', 'x' * 2000, 'ferme le tiroir', 'wipe the table', 'stack the blocks'):
        out.append((f'task {task[:20]!r}', board(task=task)))
    return out


class PipelineTests(unittest.TestCase):
    def setUp(self):
        p = mock.patch.object(camside.TorchPairScorer, 'load', side_effect=fake_load)
        p.start()
        self.addCleanup(p.stop)

    def test_command(self):
        cmd = router.COMMANDS['droid_flux_suite_guard']
        self.assertEqual(cmd.kwargs['model'].kwargs['route_rule'], 'suite_flux_lab')  # r6: fork-2's lab rule
        self.assertIs(cmd.kwargs['model'].kwargs['guard'], True)
        self.assertIs(cmd.kwargs['pipeline'].kwargs['guard'], True)
        r3 = router.COMMANDS['droid_flux_suite']
        self.assertIs(r3.kwargs['model'].kwargs['guard'], False)
        self.assertNotIn('guard', r3.kwargs['pipeline'].kwargs)

    def test_guard_needs_a_flux_rule(self):
        with self.assertRaisesRegex(ValueError, 'FLUX rules'):
            router.router_model.override(route_rule='close_next_to', guard=True).instantiate()

    def test_off_is_r3(self):
        for kw in ({}, {'camside': 'w.pt', 'camside_margin': 15.0}):
            c = router.droid_flux_suite.override(**kw).instantiate().codec
            self.assertNotIsInstance(c, guard.GuardCodec)
            on = router.droid_flux_suite_guard.override(**kw).instantiate()
            self.assertIsInstance(on.codec, router.CallTimingsLogCodec)  # r5: the log-only line, outermost
            self.assertIsInstance(on.codec.inner, guard.GuardCodec)
            if kw:
                self.assertIsInstance(on.codec.inner.inner, camside.CameraSideCodec)
            off = router.droid_flux_suite.override(**kw).instantiate()
            self.assertEqual(on.meta(), off.meta())
            self.assertEqual(on.local.to_spec(), off.local.to_spec())

    def drive(self, deployment, guard_on, requests):
        bot, flux = ChunkModel(router.MOLMOBOT), FluxChunk(rows=32, grip=0.9)
        model = router.RouterModel({router.MOLMOBOT: bot, router.FLUX3: flux}, route_rule='suite_flux', hold=True,
                                   clock=Clock(), guard=guard_on)
        seen, outs = [], []
        for i, (name, o) in enumerate(requests):
            sid = f's{i}'

            def infer(enc, sid=sid):
                seen.append((sid, plain(dict(enc))))
                return model(enc, session_id=sid)

            call = deployment.codec.wrap(infer)
            for _ in range(2):
                outs.append(plain(call(dict(o))))
            model.end_session(sid)
        return outs, seen, dict(bot=len(bot.calls), flux=len(flux.calls)), model

    def test_valid_requests_as_r3(self):
        reqs = [(t, board(hw, d, t)) for hw, d in ((MOLMO_HW, MS_DESC), (ROBOLAB_HW, RL_DESC), (MOLMO_HW, None))
                for t in ('pick up the mug', 'close the drawer', 'put the cup next to the bowl', 'open the oven')]
        for kw in ({}, {'camside': 'w.pt', 'camside_margin': 15.0}):
            off = self.drive(router.droid_flux_suite.override(**kw).instantiate(), False, reqs)
            on = self.drive(router.droid_flux_suite_guard.override(**kw).instantiate(), True, reqs)
            self.assertEqual(on[0], off[0])
            self.assertEqual(on[1], off[1])
            self.assertEqual(on[2], off[2])

    def test_injected_requests_answer_a_chunk(self):
        dep = router.droid_flux_suite_guard.override(camside='w.pt', camside_margin=15.0).instantiate()
        reqs = injections()
        self.assertEqual(len(reqs), 30)
        with self.assertLogs(level='DEBUG') as cm:
            outs, _, counts, model = self.drive(dep, True, reqs)
        self.assertEqual(len(outs), 2 * len(reqs))
        for (name, _), out in zip([r for r in reqs for _ in range(2)], outs):
            self.assertIsInstance(out, list, name)
            self.assertGreater(len(out), 0, name)
        errors = [r for r in cm.records if r.levelno >= logging.ERROR and 'camside' not in r.getMessage()]
        self.assertEqual(errors, [])
        ends = [r.getMessage() for r in cm.records if r.getMessage().startswith('session end:')]
        self.assertEqual(len(ends), len(reqs))
        held = {n for (n, _), e in zip(reqs, ends) if 'holds=0' not in e}
        self.assertEqual(held, {n for n, _ in reqs if n.startswith(('no wrist', 'no q', 'nan q', 'short q'))})

    def test_injected_requests_fail_r3(self):
        """The same requests through r3: these are the ones the guard turns from errors into holds."""
        dep = router.droid_flux_suite.instantiate()
        model = router.RouterModel({router.MOLMOBOT: ChunkModel(router.MOLMOBOT),
                                    router.FLUX3: FluxChunk()}, route_rule='suite_flux', hold=True, clock=Clock())
        failed = []
        for name, o in injections():
            try:
                dep.codec.wrap(lambda enc: model(enc, session_id=name))(dict(o))
            except Exception:  # noqa: BLE001
                failed.append(name)
        self.assertTrue({'no wrist (pick up the mug)', 'no wrist (close the drawer)', 'no q (pick up the mug)',
                         'rgba (pick up the mug)', 'gray (pick up the mug)', 'short q (pick up the mug)'}
                        <= set(failed), failed)


class CamsideSwapTests(unittest.TestCase):
    def test_a_bad_swap_frame_keeps_todays_frame(self):
        inner = r3_codec()
        c = camside.CameraSideCodec(inner, lambda a, b: -20.0, keys.EXTERIOR_IMAGE, 15.0)
        seen = []
        o = board()
        o[keys.EXTERIOR_IMAGE_2] = np.zeros((4, 4), np.uint8)  # 2-D: not a frame for MolmoBot
        with self.assertLogs(camside.logger, 'ERROR') as cm:
            call = c.wrap(lambda enc: seen.append(enc) or chunk())
            call(dict(o))
            call(dict(o))
        self.assertEqual(int(seen[0][mb.EXO_IMAGE][0, 0, 0]), 10)
        self.assertEqual(len([m for m in logs(cm) if 'swap frame' in m]), 1)

    def test_a_good_swap_is_unchanged(self):
        c = camside.CameraSideCodec(r3_codec(), lambda a, b: -20.0, keys.EXTERIOR_IMAGE, 15.0)
        seen = []
        c.wrap(lambda enc: seen.append(enc) or chunk())(board())
        self.assertEqual(int(seen[0][mb.EXO_IMAGE][0, 0, 0]), 20)


class ChannelResetTests(unittest.TestCase):
    def test_reset_forgets_states(self):
        ch = EncodeChannel(1, connect_timeout=0.05)
        try:
            ch.submit('s', 'close the drawer')
            self.assertIsNotNone(ch.state('close the drawer'))
            with self.assertLogs('roboperst.molmobot.flux_client', 'WARNING'):
                ch.reset_states()
            self.assertIsNone(ch.state('close the drawer'))
        finally:
            ch.close()



# -- addition 1 (13 Nov): a frame that does not decode ------------------------------------------------------------------
def jpeg_obs(bad=None, key=keys.WRIST_IMAGE, task='pick up the mug', hw=MOLMO_HW):
    """A board request with every frame JPEG-encoded as the evaluator sends it; `bad` = 'truncated' or 'random'
    breaks the frame at `key`."""
    from positronic_model_server.serialization import _FRAMES, encode_jpeg

    o = board(hw, MS_DESC, task)
    for k in (keys.EXTERIOR_IMAGE, keys.EXTERIOR_IMAGE_2, keys.WRIST_IMAGE):
        o[k] = encode_jpeg(o[k], 90)
    if bad == 'truncated':
        buf = o[key][_FRAMES][0]
        o[key][_FRAMES] = [buf[:len(buf) // 3]]
    elif bad == 'random':
        o[key][_FRAMES] = [np.random.default_rng(0).integers(0, 256, 4000, dtype=np.uint8).tobytes()]
    return o


class TolerantDecodeTests(unittest.TestCase):
    def message(self, obs):
        from positronic.offboard import server as pserver
        from positronic_model_server import protocol

        return pserver.serialise({protocol.SESSION_ID: 's', protocol.OBSERVATION: obs})

    def test_valid_messages_decode_as_the_server(self):
        from positronic.offboard import server as pserver

        for o in (jpeg_obs(), board(), {'task': 'x'}):
            m = self.message(o)
            self.assertEqual(plain(guard.deserialise_tolerant(m)), plain(pserver.deserialise(m)))
        m = self.message(board())
        self.assertEqual(plain(guard.deserialise_tolerant(m + b'')), plain(pserver.deserialise(m)))

    def test_a_broken_frame_is_none_with_its_reason(self):
        from positronic.offboard import server as pserver

        for bad in ('truncated', 'random'):
            m = self.message(jpeg_obs(bad))
            with self.assertRaises(Exception):
                pserver.deserialise(m)  # r3: the whole message fails, and with it the session
            req = guard.deserialise_tolerant(m)
            o = req['observation']
            self.assertIsNone(o[keys.WRIST_IMAGE])
            self.assertEqual(list(o[guard.IMAGE_FAULTS]), [keys.WRIST_IMAGE])
            self.assertEqual(o[keys.EXTERIOR_IMAGE].shape, (*MOLMO_HW, 3))

    def test_other_decode_failures_still_raise(self):
        from positronic.offboard import server as pserver

        m = pserver.serialise({'observation': {'x': np.zeros(3)}})
        bad = m.replace(b'<f8', b'<q9')  # a dtype numpy does not know: not a frame
        with self.assertRaises(Exception):
            guard.deserialise_tolerant(bad)

    def test_image_faults_hold_on_both_routes(self):
        c = v4_obs_codec()
        for task, route in (('pick up the mug', router.MOLMOBOT), ('close the drawer', router.FLUX3)):
            req = guard.deserialise_tolerant(self.message(jpeg_obs('random', task=task)))['observation']
            e = c.encode(req)
            self.assertIn('image', e[guard.FAULTS])
            model, bot, flux = make()
            with self.assertLogs(router.logger, 'WARNING') as cm:
                out = model(e, session_id='s')
            self.assertEqual(model._routes['s'], route)
            self.assertEqual((bot.calls, flux.calls), ([], []))
            self.assertEqual(model.hold_causes['s'], collections.Counter(image=1))
            self.assertTrue(len(out) > 0 and np.all(np.isfinite(out[0][ACTION])))  # the board fixture's q is no Franka pose
            np.testing.assert_allclose(out[0][ACTION][:7], np.arange(7) / 10, atol=1e-6)
            self.assertTrue(any('cause=image' in m and 'image.wrist' in m for m in logs(cm)))

    def test_tolerant_frames_follows_the_guard(self):
        self.assertTrue(make()[0].tolerant_frames)
        self.assertFalse(make(guard_on=False)[0].tolerant_frames)


class ServerJpegTests(unittest.TestCase):
    """Through the priority server: a broken frame answers a hold and the session goes on (r3: the session ends)."""

    def serve(self, guard_on):
        import asyncio

        from positronic.offboard import server as pserver
        from positronic_model_server import protocol
        from roboperst.molmobot.gpulock import PriorityPolicyServer
        from test_molmobot_gpulock import FakeConnection, wait_until

        model, bot, _ = make(guard_on=guard_on)
        dep = (router.droid_flux_suite_guard if guard_on else router.droid_flux_suite).instantiate()
        server = PriorityPolicyServer(lambda: model, dep, promote_after_sec=None)
        server._model = model

        async def main():
            conn = FakeConnection('c')
            task = asyncio.create_task(server._serve_session(conn))
            await wait_until(lambda: conn.sent)
            sid = conn.sent[0][protocol.SESSION_ID]
            for bad in ('truncated', None, 'random', None):
                conn.inbox.put_nowait(pserver.serialise({protocol.SESSION_ID: sid,
                                                         protocol.OBSERVATION: jpeg_obs(bad)}))
                n = len(conn.sent)
                await wait_until(lambda: len(conn.sent) > n or task.done())
                if task.done():
                    break
            if not task.done():
                conn.end()
            await asyncio.wait_for(task, 5)
            return conn.sent[1:], bot

        return asyncio.run(asyncio.wait_for(main(), 10))

    def test_guard_holds_and_goes_on(self):
        from positronic_model_server import protocol

        with self.assertLogs(level='WARNING'):
            sent, bot = self.serve(True)
        results = [m for m in sent if protocol.RESULT in m]
        self.assertEqual(len(results), 4)
        self.assertFalse([m for m in sent if protocol.ERROR in m])
        self.assertEqual(len(bot.calls), 2)  # the two valid calls reached MolmoBot
        for m in results:
            self.assertGreater(len(m[protocol.RESULT]), 0)

    def test_r3_ends_the_session(self):
        from positronic_model_server import protocol

        with self.assertLogs(level='ERROR'):
            sent, bot = self.serve(False)
        self.assertEqual([m for m in sent if protocol.RESULT in m], [])
        self.assertEqual(bot.calls, [])


# -- addition 2 (13 Nov, revised after case 4): the prompt cap on both routes (switch, off by default) -------------
class PromptCapTests(unittest.TestCase):
    def test_cap_prompt(self):
        t = 'pick up the red mug and place it in or on the white plate near the sink'
        self.assertIs(router.cap_prompt(t, 0), t)
        self.assertIs(router.cap_prompt(t, 500), t)
        self.assertIs(router.cap_prompt(None, 10), None)
        self.assertEqual(router.cap_prompt(t, 40), 'pick up the red mug and place it in or')
        self.assertEqual(router.cap_prompt('x' * 50, 10), 'x' * 10)  # no space: a hard cut
        self.assertEqual(router.cap_prompt('pick up the mug now', 15), 'pick up the mug')  # cut on a space

    def test_off_by_default(self):
        model, bot, flux = make()
        long = 'pick up the mug ' * 125
        model(mb_obs(task=long), session_id='m')
        self.assertEqual(bot.calls[0][1], long)

    def test_both_routes_cut_once_logged_route_from_the_whole_prompt(self):
        ch = FakeChannel(state=ENCODE_READY, on_submit=ENCODE_READY)  # the encode is done by the call
        model, bot, flux = make(prompt_cap=40, channel=ch)
        long = 'pick up the red mug and place it in or on the white plate near the sink'
        with self.assertLogs(router.logger, 'WARNING') as cm:
            for _ in range(2):
                model(mb_obs(task=long), session_id='m')
        self.assertEqual(bot.calls[0][1], 'pick up the red mug and place it in or')
        self.assertEqual(len([m for m in logs(cm) if 'prompt cut' in m]), 1)
        model(mb_obs(task='pick up the mug'), session_id='m2')
        self.assertEqual(bot.calls[-1][1], 'pick up the mug')
        far = 'pick up the cup and put it on the shelf, then place it next to the kettle'  # FLUX only by its tail
        model.prepare('f', {keys.TASK: far, 'descriptor': MS_DESC})
        o = flux_obs(task=far)
        seen = []
        orig = flux.call_within
        flux.call_within = lambda obs, *, session_id, seconds: seen.append(obs['prompt']) or orig(
            obs, session_id=session_id, seconds=seconds)
        with self.assertLogs(router.logger, 'WARNING'):
            model(o, session_id='f')
        self.assertEqual(model._routes['f'], router.FLUX3)  # routed by the whole prompt's "next to"
        self.assertEqual(seen, [router.cap_prompt(far, 40)])
        self.assertEqual(ch.submits[0][1], router.cap_prompt(far, 40))  # the encode channel gets the same caption
        self.assertEqual(model._captions['f'], router.cap_prompt(far, 40))

    def test_switch_checks(self):
        with self.assertRaises(ValueError):
            make(prompt_cap=-1)
        with self.assertRaisesRegex(ValueError, 'needs guard'):
            router.router_model.override(route_rule='suite_flux', prompt_cap=200).instantiate()


# -- case 4 finding (13 Nov): a timed-out FLUX call must not wait for the busy backend's close frame ----------------
class FluxAbortTests(unittest.TestCase):
    def test_a_call_to_a_blocked_backend_ends_within_its_bound(self):
        from test_molmobot_flux_client import FluxBackend, _flux_obs
        from roboperst.molmobot import flux_client

        b = FluxBackend('serve,block')
        self.addCleanup(b.close)
        b.model.set_call_timeout(0.5)
        t0 = time.monotonic()
        with self.assertRaises(flux_client.FluxCallTimeout):
            b.route(_flux_obs('close the drawer'), session_id='s')
        self.assertLess(time.monotonic() - t0, 2.0)  # r3: about 10.5 s, the websocket's close_timeout on top

    def test_no_close_wait(self):
        from roboperst.molmobot import flux_client

        class WS:
            close_timeout = 10

        class Conn:
            _websocket = WS()

        c = Conn()
        flux_client._no_close_wait(c)
        self.assertEqual(c._websocket.close_timeout, 0)
        flux_client._no_close_wait(object())  # no websocket: nothing happens


if __name__ == '__main__':
    unittest.main()
