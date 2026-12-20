"""Camera-side codec (idea C adapter, fork-1): flag off, per-session choice, MolmoBot-only swap, fallback, the
vendored fork-2 module and the weights loader (torch tests run where torch is installed, i.e. on the VM)."""

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from positronic import keys
from positronic.vendors import molmoact2

from roboperst import molmobot as mb
from roboperst.molmobot import camside, router
from test_molmobot_router import raw_obs

L, R = keys.EXTERIOR_IMAGE_2, keys.EXTERIOR_IMAGE  # the local sim (HB50, lbcal): left shoulder in image.exterior_2
REPO = Path(os.environ.get('ROBOPERST_REPO', '.'))
STAGE_CS = Path(camside.__file__).resolve().parent.parent / 'camside.py'
HAS_TORCH = importlib.util.find_spec('torch') is not None


def px(img):
    return int(np.asarray(img)[0, 0, 0])


class PixelScorer:
    """margin = (first pixel of image.exterior - first pixel of image.exterior_2) / 10: 200 reads as the left
    camera, 50 as the right, so the left in image.exterior gives +15."""

    def __init__(self, fail=False, value=None):
        self.fail, self.value, self.calls = fail, value, 0

    def __call__(self, exterior, exterior_2):
        self.calls += 1
        if self.fail:
            raise ValueError('bad frame')
        if self.value is not None:
            return self.value
        return (px(exterior) - px(exterior_2)) / 10


class Inner:
    """A stand-in router codec: encodes like the router (MolmoBot reads `source`, MolmoAct2 both exteriors) and
    records the raw observation and what reaches the wrapped function."""

    def __init__(self, source=L):
        self.source, self.raw, self.enc = source, [], []

    def wrap(self, function):
        def call(obs):
            self.raw.append(dict(obs))
            enc = {mb.EXO_IMAGE: obs[self.source], 'ma': (obs.get(R), obs.get(L))}
            self.enc.append(enc)
            return function(enc)

        return call


def obs(left_in, left=200, right=50):
    other = R if left_in == L else L
    return {left_in: np.full((4, 4, 3), left, np.uint8), other: np.full((4, 4, 3), right, np.uint8)}


class DecisionTests(unittest.TestCase):
    def make(self, source=L, margin=5.0, **kw):
        self.inner, self.scorer = Inner(source), PixelScorer(**kw)
        self.got = []
        c = camside.CameraSideCodec(self.inner, self.scorer, source, margin)
        return c, c.wrap(lambda enc: self.got.append(enc) or 'ok')

    def exo(self):
        return [px(e[mb.EXO_IMAGE]) for e in self.got]

    def test_left_already_in_the_source_key_is_kept(self):
        c, call = self.make()
        self.assertEqual(call(obs(L)), 'ok')
        self.assertEqual(self.exo(), [200])
        self.assertEqual(c.counts, {'sessions': 1, 'swapped': 0, 'kept': 1, 'low_margin': 0, 'errors': 0})

    def test_left_in_the_other_key_swaps_molmobot_for_the_whole_session(self):
        c, call = self.make()
        call(obs(R))
        # Later frames that would score the other way do not change the session's choice.
        call(obs(L))
        call(obs(L))
        self.assertEqual(self.exo(), [200, 50, 50])
        self.assertEqual(self.scorer.calls, 1)
        self.assertEqual(c.counts['swapped'], 1)

    def test_molmoact2_input_and_the_raw_observation_keep_todays_mapping(self):
        c, call = self.make()
        o = obs(R)
        call(o)
        self.assertEqual([px(x) for x in self.got[0]['ma']], [200, 50])  # (exterior, exterior_2) as they arrived
        self.assertEqual((px(self.inner.raw[0][R]), px(self.inner.raw[0][L])), (200, 50))
        self.assertEqual((px(o[R]), px(o[L])), (200, 50))  # the caller's observation is not mutated
        self.assertEqual(px(self.inner.enc[0][mb.EXO_IMAGE]), 50)  # nor is the inner codec's encoded dict

    def test_source_key_exterior(self):
        c, call = self.make(source=R)
        call(obs(R))
        c2, got = camside.CameraSideCodec(Inner(R), PixelScorer(), R, 5.0), []
        c2.wrap(lambda enc: got.append(enc))(obs(L))
        self.assertEqual((self.exo(), [px(e[mb.EXO_IMAGE]) for e in got]), ([200], [200]))
        self.assertEqual((c.counts['kept'], c2.counts['swapped']), (1, 1))

    def test_low_margin_keeps_the_mapping(self):
        c, call = self.make(margin=20.0)  # |15| < 20
        call(obs(R))
        self.assertEqual(self.exo(), [50])
        self.assertEqual(c.counts['low_margin'], 1)

    def test_margin_at_the_threshold_decides(self):
        c, call = self.make(value=5.0)
        call(obs(R))
        self.assertEqual(c.counts['swapped'], 1)

    def test_a_scoring_error_keeps_the_mapping_and_does_not_fail(self):
        for kw, detail in (({'fail': True}, 'bad frame'), ({'value': float('nan')}, 'NaN')):
            c, call = self.make(**kw)
            self.assertEqual(call(obs(R)), 'ok')
            self.assertEqual(self.exo(), [50])
            self.assertEqual(c.counts['errors'], 1)
            self.assertEqual((c.records[0]['choice'], c.records[0]['reason']), ('kept', 'error'))
            self.assertIn(detail, c.records[0]['detail'])

    def test_a_single_exterior_frame_keeps_the_mapping(self):
        for drop in (R, L):
            o = obs(R)
            o.pop(drop)
            if drop == R:
                o[R] = None  # a key present with no frame counts as absent
            c, got = camside.CameraSideCodec(Inner(L if drop == R else R), PixelScorer(), L, 5.0), []
            with self.assertLogs(camside.logger, 'ERROR') as log:
                c.wrap(lambda enc: got.append(enc))(o)
            self.assertEqual((c.records[0]['reason'], c.counts['errors']), ('single_exterior', 1))
            self.assertIn('single_exterior', log.output[0])

    def test_no_exterior_frame_is_a_missing_key(self):
        c = camside.CameraSideCodec(Inner(), PixelScorer(), L, 5.0)
        self.assertEqual(c.decide({keys.WRIST_IMAGE: 1})[1]['reason'], 'missing_key')
        self.assertEqual(c.decide(None)[1]['reason'], 'error')  # not a mapping at all
        self.assertEqual(c.counts['errors'], 2)

    def test_every_session_is_logged_with_scope_and_margin(self):
        c, call = self.make()
        with self.assertLogs(camside.logger, 'INFO') as log:
            call(obs(R))
        r = c.records[0]
        self.assertEqual((r['scope'], r['margin_exterior_minus_exterior_2'], r['choice']), ('molmobot', 15.0, 'swapped'))
        self.assertGreaterEqual(r['score_ms'], 0)
        self.assertIn("'margin_exterior_minus_exterior_2': 15.0", log.output[0])

    def test_scope_all_swaps_the_raw_frames_for_both_routes(self):
        inner, got = Inner(L), []
        c = camside.CameraSideCodec(inner, PixelScorer(), L, 5.0, scope='all')
        call = c.wrap(lambda enc: got.append(enc))
        o = obs(R)
        call(o)
        call(obs(L))  # the session's choice holds
        self.assertEqual(px(got[0][mb.EXO_IMAGE]), 200)
        self.assertEqual([px(x) for x in got[0]['ma']], [50, 200])  # MolmoAct2 follows: (exterior, exterior_2) traded
        self.assertEqual([px(x) for x in got[1]['ma']], [200, 50])
        self.assertEqual((px(o[R]), px(o[L])), (200, 50))  # the caller's observation is not mutated
        self.assertEqual(c.records[0]['scope'], 'all')

    def test_scope_all_kept_session_is_untouched(self):
        inner, got = Inner(L), []
        c = camside.CameraSideCodec(inner, PixelScorer(), L, 5.0, scope='all')
        o = obs(L)
        c.wrap(lambda enc: got.append(enc))(o)
        self.assertIs(inner.raw[0][L], o[L])
        self.assertEqual(c.counts['kept'], 1)

    def test_first_input_probe_hashes_the_fed_frame_against_the_left_frame(self):
        for source, left_in, scope in ((L, R, 'molmobot'), (L, L, 'molmobot'), (R, L, 'molmobot'), (L, R, 'all')):
            inner, got = Inner(source), []
            c = camside.CameraSideCodec(inner, PixelScorer(), source, 5.0, scope)
            call = c.wrap(lambda enc: got.append(enc))
            o = obs(left_in)
            o[left_in] = o[left_in].copy()
            o[left_in][1, 1] = 7  # make the two frames' bytes differ beyond the first pixel
            call(o)
            call(obs(left_in))
            rec = c.records[0]
            self.assertEqual(rec['left_key'], left_in, (source, left_in, scope))
            self.assertTrue(rec['fed_is_left'], rec)
            self.assertEqual(rec['fed_key_sha1'], camside.frame_sha1(o[left_in])[:16])
            self.assertEqual(rec['fed_key_sha1'], camside.frame_sha1(got[0][mb.EXO_IMAGE])[:16])

    def test_probe_on_a_fallback_session_has_no_left_hash(self):
        c, call = self.make(fail=True)
        call(obs(R))
        rec = c.records[0]
        self.assertNotIn('left_key', rec)
        self.assertNotIn('fed_is_left', rec)
        self.assertIn('fed_key_sha1', rec)

    def test_sessions_are_independent(self):
        inner, got = Inner(L), []
        c = camside.CameraSideCodec(inner, PixelScorer(), L, 5.0)
        a, b = (c.wrap(lambda enc: got.append(enc)) for _ in range(2))
        a(obs(R))
        b(obs(L))
        a(obs(L))
        b(obs(R))
        self.assertEqual([px(e[mb.EXO_IMAGE]) for e in got], [200, 200, 50, 50])
        self.assertEqual((c.counts['sessions'], c.counts['swapped'], c.counts['kept']), (2, 1, 1))

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            camside.CameraSideCodec(Inner(), PixelScorer(), keys.WRIST_IMAGE, 5.0)
        with self.assertRaises(ValueError):
            camside.CameraSideCodec(Inner(), PixelScorer(), L, -1.0)
        with self.assertRaises(ValueError):
            camside.CameraSideCodec(Inner(), PixelScorer(), L, 5.0, scope='molmoact2')


class VendoredModuleTests(unittest.TestCase):
    @unittest.skipUnless((REPO / 'src/roboperst/camside.py').exists(), 'repo not found (set ROBOPERST_REPO)')
    def test_stage_copy_is_byte_identical_to_fork2s_module(self):
        self.assertEqual(STAGE_CS.read_bytes(), (REPO / 'src/roboperst/camside.py').read_bytes())

    def test_file_sha256(self):
        with tempfile.TemporaryDirectory() as t:
            p = os.path.join(t, 'x')
            Path(p).write_bytes(b'abc')
            self.assertEqual(camside.file_sha256(p),
                             'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad')


class Evil:
    def __reduce__(self):
        return (print, ('camside: unpickled code ran',))


@unittest.skipUnless(HAS_TORCH, 'torch not installed (runs on the VM)')
class TorchScorerTests(unittest.TestCase):
    def setUp(self):
        import torch

        from roboperst import camside as cs

        torch.manual_seed(0)
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, 'w.pt')
        torch.save(cs.CamSide().state_dict(), self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_load_checks_the_sha256(self):
        s = camside.TorchPairScorer.load(self.path)
        self.assertEqual(s.sha256, camside.file_sha256(self.path))
        camside.TorchPairScorer.load(self.path, s.sha256.upper())
        with self.assertRaises(ValueError):
            camside.TorchPairScorer.load(self.path, '0' * 64)

    def test_pickled_code_is_refused(self):
        import torch

        p = os.path.join(self.tmp.name, 'evil.pt')
        torch.save({'x': Evil()}, p)
        with self.assertRaises(Exception):
            camside.TorchPairScorer.load(p)

    def test_board_frames_score_antisymmetrically(self):
        rng = np.random.default_rng(0)
        a, b = (rng.integers(0, 256, (352, 624, 3), dtype=np.uint8) for _ in range(2))
        s = camside.TorchPairScorer.load(self.path)
        m = s(a, b)
        self.assertIsInstance(m, float)
        self.assertAlmostEqual(m, -s(b, a), places=4)
        self.assertAlmostEqual(s(a, a[:, ::-1]), -s(a[:, ::-1], a), places=4)


def cs(deployment):
    """The deployment's codec. stage2-suite-v3-hold r3 has no `InputsLogCodec` (skccam2's request-inputs codec): the
    suite tag already logs the raw descriptor, frame shapes and keys on the `Session ->` line."""
    return deployment.codec


class RouterPipelineTests(unittest.TestCase):
    """The router wiring, with the weights loader patched to the pixel scorer (no torch needed)."""

    def setUp(self):
        p = mock.patch.object(camside.TorchPairScorer, 'load', side_effect=self.fake_load)
        p.start()
        self.addCleanup(p.stop)
        self.loads = []

    def fake_load(self, path, sha256=None):
        self.loads.append((path, sha256))
        s = PixelScorer()
        s.sha256 = 'f' * 64
        return s

    def board_obs(self, left_key):
        o = raw_obs('pick up the mug')
        other = R if left_key == L else L
        o[left_key], o[other] = np.full((48, 64, 3), 200, np.uint8), np.full((48, 64, 3), 50, np.uint8)
        return o

    def test_flag_off_builds_no_camside_codec(self):
        for p in (router.droid, router.droid_exterior_2):
            self.assertNotIsInstance(cs(p.instantiate()), camside.CameraSideCodec)
        self.assertEqual(self.loads, [])

    def test_flag_on_wraps_with_the_routes_key(self):
        c = cs(router.droid_exterior_2.override(camside='w.pt', camside_sha256='ab' * 32).instantiate())
        self.assertIsInstance(c, camside.CameraSideCodec)
        self.assertEqual((c._source_key, c._other_key, c._margin), (L, R, 5.0))
        self.assertEqual(self.loads, [('w.pt', 'ab' * 32)])
        self.assertEqual(c._scope, 'molmobot')
        c = cs(router.droid.override(camside='w.pt').instantiate())
        self.assertEqual((c._source_key, c._other_key), (R, L))

    def test_scope_is_one_setting(self):
        on = router.droid_exterior_2.override(camside='w.pt', camside_scope='all').instantiate()
        off = router.droid_exterior_2.instantiate()
        self.assertEqual(cs(on)._scope, 'all')
        o = self.board_obs(R)  # left camera in image.exterior: a swapped session
        enc, today = self.encoded(on, o), self.encoded(off, self.board_obs(L))
        self.assertEqual(px(enc[mb.EXO_IMAGE]), 200)
        for x, y in zip(enc[molmoact2.IMAGES], today[molmoact2.IMAGES], strict=True):
            np.testing.assert_array_equal(x, y)  # MolmoAct2 now sees the base order too
        with self.assertRaises(ValueError):
            router.droid_exterior_2.override(camside='w.pt', camside_scope='ma').instantiate()

    def test_bad_left_key_is_refused(self):
        with self.assertRaises(ValueError):
            router.droid.override(camside='w.pt', camside_left_key='image.wrist').instantiate()

    def test_meta_and_client_stack_are_unchanged(self):
        on = router.droid_exterior_2.override(camside='w.pt').instantiate()
        off = router.droid_exterior_2.instantiate()
        self.assertEqual(on.meta(), off.meta())
        self.assertEqual(on.local.to_spec(), off.local.to_spec())

    def encoded(self, deployment, o):
        got = []
        deployment.codec.wrap(lambda enc: got.append(enc) or [])(o)
        return got[0]

    def test_which_key_molmobot_reads_under_each_pipeline(self):
        """Flag off: `droid` (every board image, MOLMOBOT_PIPELINE=droid) feeds MolmoBot image.exterior;
        `droid_exterior_2` (our local HB50 / lbcal setting) feeds it image.exterior_2."""
        o = raw_obs('pick up the mug')
        o[R], o[L] = np.full((48, 64, 3), 11, np.uint8), np.full((48, 64, 3), 22, np.uint8)
        self.assertEqual(px(self.encoded(router.droid.instantiate(), o)[mb.EXO_IMAGE]), 11)
        self.assertEqual(px(self.encoded(router.droid_exterior_2.instantiate(), o)[mb.EXO_IMAGE]), 22)

    def test_molmobot_gets_the_left_camera_and_molmoact2_keeps_todays_mapping(self):
        """The gate in miniature, under both pipelines: either slot order gives MolmoBot the left frame; MolmoAct2 is
        untouched. Under `droid` the swap is margin <= -5 (left in image.exterior_2), under `droid_exterior_2` it is
        margin >= +5 (left in image.exterior)."""
        for pipe, swap_when_left_in in ((router.droid, L), (router.droid_exterior_2, R)):
            on, off = pipe.override(camside='w.pt').instantiate(), pipe.instantiate()
            for left_key in (L, R):
                o = self.board_obs(left_key)
                enc, today = self.encoded(on, o), self.encoded(off, o)
                self.assertEqual(px(enc[mb.EXO_IMAGE]), 200, (pipe, left_key))
                for x, y in zip(enc[molmoact2.IMAGES], today[molmoact2.IMAGES], strict=True):
                    np.testing.assert_array_equal(x, y)
                for k in today:
                    if k != mb.EXO_IMAGE:
                        self.assertIn(k, enc)
                rec = cs(on).records[-1]
                want = 'swapped' if left_key == swap_when_left_in else 'kept'
                self.assertEqual(rec['choice'], want, (pipe, left_key, rec))
                self.assertEqual(rec['margin_exterior_minus_exterior_2'] > 0, left_key == R)
                self.assertTrue(rec['fed_is_left'], rec)
            self.assertEqual((cs(on).counts['swapped'], cs(on).counts['kept']), (1, 1))

    def test_stage2_suite_pipeline_swaps_molmobot_only(self):
        """stage2-suite-v3-hold r3: under `droid_flux_suite` camside changes only MolmoBot's frame; every FLUX request
        field and the suite tag are as without camside, for MolmoSpaces and RoboLab requests alike."""
        flux_keys = [k for k in router.FLUX_FIELDS if k != 'prompt']
        for desc in ('remote.molmo_spaces.droid', 'remote.robolab.droid'):
            for left_key in (L, R):
                o = self.board_obs(left_key)
                o['descriptor'] = desc
                on = router.droid_flux_suite.override(camside='w.pt', camside_margin=15.0).instantiate()
                off = router.droid_flux_suite.instantiate()
                enc, today = self.encoded(on, o), self.encoded(off, o)
                self.assertEqual(px(enc[mb.EXO_IMAGE]), 200, (desc, left_key))
                for k in flux_keys:
                    np.testing.assert_array_equal(enc[k], today[k])
                for k in (mb.SUITE, mb.SUITE_EVIDENCE, mb.SUITE_INPUTS):
                    self.assertEqual(enc[k], today[k])
                self.assertEqual(cs(on).records[-1]['choice'], 'swapped' if left_key == L else 'kept')


if __name__ == '__main__':
    unittest.main()
