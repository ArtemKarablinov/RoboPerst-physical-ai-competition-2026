"""stage-src-s2suite-v4-guard r6 (fork-1, 20 Nov): RoboLab caption pre-encode at start-up, and fresh submits for BFL's
LRU caption cache (`flux_action/ctx_cache.py`, the BFL layer of r6).

- `WorkerPreloadTests`: `EncodeWorker.preload` puts every caption in BFL's context cache through BFL's own
  `_contexts`, in chunks that fit the ahead table (115 captions through a 64-entry table), batched by the encode loop,
  with no in-call encode; cached captions count as ready; an encoder failure is reported per caption; no adapter is
  an error; the table is empty afterwards.
- `ChannelPreloadTests`: the same over a real socket through `EncodeChannel.preload`: every ready caption is marked
  ready on the router's side; a dead worker gives None within the timeout.
- `RouterPreloadTests`: `preload_flux_captions` sends the shipped FLUX warm prompts (the MolmoSpaces warm tasks that
  route to FLUX plus the 115 RoboLab captions), cut as a call's caption is; `router_model` runs it after strict is on
  and before it returns the model (so before the server binds and reports ready); the guard command turns preload
  and fresh submit on; preload needs the encode port.
- `FreshSubmitTests`: with `fresh_submit`, a new FLUX session asks the worker again even for a caption marked ready
  (BFL may have evicted it); without it, as r5.
"""

import concurrent.futures
import json
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

from roboperst.molmobot import flux_backend as fb
from roboperst.molmobot import router
from roboperst.molmobot.flux_client import ENCODE_READY, EncodeChannel
from test_molmobot_encode_ahead import AheadCase, FakePolicy, FakeTensor, captured_log
from test_molmobot_hold_v3 import FakeChannel, FakeFlux, make_router

PACKAGE = Path(router.__file__).resolve().parent
ROBOLAB = PACKAGE / 'warm_tasks_robolab.json'
RAW_CLOSE = {'task': 'close the drawer'}


def robolab_captions():
    data = json.loads(ROBOLAB.read_text())
    return [e['task'] for e in data['episodes']]


class BflPolicy(FakePolicy):
    """`FakePolicy` with BFL's `_contexts` (policy.py, upstream path): the captions not cached go to the module's
    `text_contexts` (the launcher's hook once installed) in one call, and their contexts are cached."""

    def __init__(self, encoder, policy_module, **kw):
        super().__init__(encoder, **kw)
        self.policy_module = policy_module
        self.contexts_calls = []

    def _contexts(self, captions, device, *, fixed_length=None):
        keys = {c: c if fixed_length is None else (c, fixed_length) for c in captions}
        todo = sorted(c for c in set(captions) if keys[c] not in self._ctx_cache)
        self.contexts_calls.append(tuple(todo))
        if todo:
            ctxs = self.policy_module.text_contexts(self.text_encoder, todo, device, fixed_length=fixed_length)
            for c, ctx in zip(todo, ctxs, strict=True):
                self._ctx_cache[keys[c]] = (ctx, 'ids')
        return [self._ctx_cache[keys[c]] for c in captions]


class PreloadCase(AheadCase):
    def make_worker(self, table=64, batch=4, **encoder_kw):
        ahead = self.make(table=table, **encoder_kw)
        self.policy = BflPolicy(self.encoder, self.policy_module, profile='default')
        self.adapter = types.SimpleNamespace(policy=self.policy)
        with captured_log():
            ahead.install()
        ahead.adapter = self.adapter
        worker = fb.EncodeWorker(ahead, 0, batch)
        with captured_log():
            worker.start()
        self.addCleanup(worker.stop)
        return ahead, worker


class WorkerPreloadTests(PreloadCase):
    def test_115_captions_through_a_64_entry_table(self):
        ahead, worker = self.make_worker()
        captions = robolab_captions()
        self.assertEqual(len(captions), 115)
        with captured_log() as log:
            reply = worker.preload(captions + captions[:3])          # duplicates count once
        self.assertEqual(reply['requested'], 115)
        self.assertEqual(sorted(reply['ready']), sorted(captions))
        self.assertEqual(reply['failed'], {})
        self.assertEqual(set(self.policy._ctx_cache), set(captions))
        self.assertEqual(self.policy._ctx_cache[captions[0]][0], FakeTensor(f'ctx:{captions[0]}:None', 'cuda', 'bfloat16'))
        self.assertEqual(len(ahead.table), 0)                       # every entry was used by the commit
        self.assertNotIn('in-call encode', log.getvalue())
        self.assertLessEqual(max(len(c[0]) for c in self.encoder.calls), 4)
        self.assertEqual(sum(len(c[0]) for c in self.encoder.calls), 115)
        self.assertEqual(len(self.policy.contexts_calls), 2)       # chunks of 64 - 4 = 60: 60 + 55
        self.assertFalse(ahead.strict)                              # the commit flag does not leak

    def test_cached_captions_are_ready_without_an_encode(self):
        ahead, worker = self.make_worker()
        self.policy._ctx_cache['a'] = (FakeTensor('old', 'cuda'), 'ids')
        with captured_log():
            reply = worker.preload(['a', 'b'])
        self.assertEqual(sorted(reply['ready']), ['a', 'b'])
        self.assertEqual(self.policy._ctx_cache['a'][0].value, 'old')
        self.assertEqual([c[0] for c in self.encoder.calls], [('b',)])

    def test_an_encoder_failure_is_reported_per_caption(self):
        ahead, worker = self.make_worker(batch=1, fail=1)
        with captured_log():
            reply = worker.preload(['a', 'b', 'c'])
        self.assertEqual(sorted(reply['ready']), ['b', 'c'])
        self.assertEqual(list(reply['failed']), ['a'])
        self.assertIn('encode failed', reply['failed']['a'])

    def test_strict_mode_on_is_fine(self):
        ahead, worker = self.make_worker()
        ahead.strict = True
        with captured_log():
            reply = worker.preload(['a', 'b'])
        self.assertEqual(sorted(reply['ready']), ['a', 'b'])
        self.assertTrue(ahead.strict)

    def test_no_adapter_and_bad_requests(self):
        ahead, worker = self.make_worker()
        ahead.adapter = None
        with captured_log():
            self.assertIn('no backend connection', worker.preload(['a'])['error'])
            self.assertIn('list of str', worker.preload('a')['error'])
            self.assertIn('list of str', worker.preload([1])['error'])


class ChannelPreloadTests(PreloadCase):
    def test_over_a_socket_marks_ready(self):
        ahead, worker = self.make_worker()
        captions = robolab_captions()
        channel = EncodeChannel(worker.port, pending_ttl=60)
        self.addCleanup(channel.close)
        with captured_log(), self.assertLogs('roboperst.molmobot.flux_client', 'INFO') as cm:
            reply = channel.preload(captions, timeout=30)
        self.assertIsNotNone(reply)
        self.assertEqual(len(reply['ready']), 115)
        self.assertTrue(all(channel.state(c) == ENCODE_READY for c in captions))
        self.assertTrue(any('encode-channel: preload requested=115 ready=115 failed=0' in r.getMessage()
                            for r in cm.records))

    def test_no_worker_gives_none(self):
        channel = EncodeChannel(1, pending_ttl=60, connect_timeout=0.2)
        self.addCleanup(channel.close)
        with self.assertLogs('roboperst.molmobot.flux_client', 'WARNING'):
            self.assertIsNone(channel.preload(['a'], timeout=0.5))


class PreloadChannel:
    def __init__(self, events, fail=()):
        self.events, self.fail = events, set(fail)
        self.prompts = None

    def enable_strict(self):
        self.events.append('strict')

    def preload(self, captions, timeout):
        self.events.append('preload')
        self.prompts = list(captions)
        return {'ready': [c for c in captions if c not in self.fail], 'failed': {c: 'x' for c in self.fail}}


class RouterPreloadTests(unittest.TestCase):
    def test_prompts_are_the_flux_warm_prompts_cut_like_calls(self):
        events = []
        ch = PreloadChannel(events, fail=['Put the lizards in the bin'])
        warm = str(PACKAGE / 'warm_tasks.json')
        with self.assertLogs(router.logger, 'WARNING') as cm:
            summary = router.preload_flux_captions(ch, warm, 'suite_flux', str(ROBOLAB), prompt_cap=300)
        expected = router.flux_warm_prompts(warm, 'suite_flux', str(ROBOLAB))
        self.assertEqual(ch.prompts, [router.cap_prompt(p, 300) for p in expected])
        self.assertTrue(set(robolab_captions()) <= set(ch.prompts))
        self.assertEqual(summary['requested'], len(expected))
        self.assertEqual((summary['ready'], summary['failed']), (len(expected) - 1, 1))
        self.assertTrue(any('flux preload:' in r.getMessage() and 'not ready: 1' in r.getMessage() for r in cm.records))
        short = router.preload_flux_captions(PreloadChannel([]), warm, 'suite_flux', str(ROBOLAB), prompt_cap=20)
        self.assertEqual(short['requested'], len({router.cap_prompt(p, 20) for p in expected}))

    def test_no_reply_is_logged_not_raised(self):
        ch = types.SimpleNamespace(preload=lambda captions, timeout: None)
        with self.assertLogs(router.logger, 'WARNING'):
            summary = router.preload_flux_captions(ch, None, 'suite_flux', str(ROBOLAB))
        self.assertEqual(summary['ready'], 0)

    def test_router_model_preloads_after_strict_and_before_it_returns(self):
        events = []
        channel = PreloadChannel(events)
        flux = FakeFlux()
        flux.set_call_timeout = lambda t: events.append('timeout')
        model_cfg = router.COMMANDS['droid_flux_suite_guard'].kwargs['model']
        with mock.patch.object(router, 'start_flux_backend', return_value=('started',)), \
                mock.patch.object(router, 'finish_flux_backend', return_value=flux), \
                mock.patch.object(router, '_load_molmobot', return_value=types.SimpleNamespace(name='bot')), \
                mock.patch('roboperst.molmobot.flux_client.EncodeChannel', return_value=channel), \
                mock.patch.object(router, 'RouterModel', side_effect=lambda *a, **k: events.append(('model', k))
                                  or 'model'), \
                self.assertLogs(router.logger, 'INFO'):
            out = model_cfg.override(flux_encode_port=9101, flux_hold=True, warm_tasks=None).instantiate()
        self.assertEqual(out, 'model')
        names = [e if isinstance(e, str) else e[0] for e in events]
        self.assertLess(names.index('strict'), names.index('preload'))
        self.assertLess(names.index('preload'), names.index('model'))
        self.assertIs(events[names.index('model')][1].get('fresh_submit'), True)
        # the packaged RoboLab file when the env is unset, and (suite_flux_lab) the lab_v5 prompts that go to FLUX
        lab = json.loads(Path(router.PACKAGED_WARM_TASKS_LAB).read_text())['episodes']
        lab_flux = {e['task'] for e in lab if router.route(e['task'], 'suite_flux_lab', 'molmo_spaces') == router.FLUX3}
        self.assertEqual(set(channel.prompts), set(robolab_captions()) | lab_flux)

    def test_guard_command_and_validation(self):
        kw = router.COMMANDS['droid_flux_suite_guard'].kwargs['model'].kwargs
        self.assertIs(kw.get('flux_preload'), True)
        self.assertIs(kw.get('flux_fresh_submit'), True)
        self.assertIsNot(router.COMMANDS['droid_flux_suite'].kwargs['model'].kwargs.get('flux_preload'), True)
        with self.assertRaises(ValueError):
            router.COMMANDS['droid_flux_suite_guard'].kwargs['model'].override(flux_encode_port=0).instantiate()


class FreshSubmitTests(unittest.TestCase):
    def test_a_new_session_asks_again_for_a_ready_caption(self):
        ch = FakeChannel(state=ENCODE_READY, on_submit=ENCODE_READY)
        model, _, _ = make_router(channel=ch, fresh_submit=True)
        model.prepare('s1', RAW_CLOSE)
        model.prepare('s1', RAW_CLOSE)                              # once per session
        self.assertEqual(ch.submits, [('s1', 'close the drawer', True)])

    def test_off_is_r5(self):
        ch = FakeChannel(state=ENCODE_READY, on_submit=ENCODE_READY)
        model, _, _ = make_router(channel=ch)
        model.prepare('s1', RAW_CLOSE)
        self.assertEqual(ch.submits, [('s1', 'close the drawer', False)])


if __name__ == '__main__':
    unittest.main()


class R6PinTests(unittest.TestCase):
    """The r6 gate (27 Nov) found the r5 policy pin left in: no hook, no encode worker. The pin must be r6's layer."""
    LAYER = Path('runs/s2-lru/bfl-r6/opt/flux-action/src/flux_action/policy.py')

    def test_policy_pin_is_the_r6_bfl_layer(self):
        if not self.LAYER.exists():
            self.skipTest('the r6 BFL layer is not in this checkout')
        self.assertEqual(fb.PINS['policy'], fb.sha256_file(self.LAYER))
        self.assertIn('ctx_cache_touch', self.LAYER.read_text())
