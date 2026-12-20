"""stage-src-s2suite-v4-guard r4: no FLUX call encodes text under the GPU lock (strict encode).

- `RouterStrictTests`: the router's three checks on a fake channel: before the lock (`before_lock`, `hold_now`: a
  caption that is not ready, whatever its state, is submitted and the call holds without the lock), and inside the
  lock (`_flux_held`: the worker is asked right before the FLUX call; anything but `ready` holds). Path 3 (a session
  first routed to FLUX in the lock), a FLUX error resubmits, the stuck-caption bound restarts the backend once, the
  hold causes, and the recorder sees one dtype and shape across answers and holds.
- `BackendStrictTests`: the launcher's hook in strict mode never calls the encoder: a miss or an unfinished entry
  raises `CaptionNotReady` (the entry stays, the caption is queued on the worker); a finished entry is used.
- `ChannelStrictTests`: the worker and `EncodeChannel` over a real socket: `check` (cached, new, request id),
  `enable_strict` (now and on a new connection), `pause` and `resume`.
- `ConfigTests`: the guard command turns strict on; strict needs the hold and the channel; the launcher gets
  `--encode-table 64`.
"""

import collections
import threading
import unittest
from pathlib import Path

import numpy as np

from roboperst.molmobot import flux_backend as fb
from roboperst.molmobot import router
from roboperst.molmobot.flux_client import (ENCODE_FAILED, ENCODE_PENDING, ENCODE_READY, ENCODE_UNKNOWN,
                                            EncodeChannel)
from test_molmobot_encode_ahead import AheadCase, FakeTensor, captured_log, wait_for
from test_molmobot_hold_v3 import Clock, FakeChannel, FakeFlux, flux_obs, make_router

ACTION = 'action'
RAW = {'task': 'close the drawer'}


class StrictChannel(FakeChannel):
    """`FakeChannel` with r4's `check`, `dial_failed`, `enable_strict`, `pause` and `resume`."""

    def __init__(self, state=None, on_submit=ENCODE_PENDING, check=ENCODE_READY):
        super().__init__(state, on_submit)
        self.check_word = check
        self.checks = []
        self.dial_failed = False
        self.strict = 0
        self.paused = 0
        self.resumed = 0
        self.reset = 0

    def check(self, caption, timeout):
        self.checks.append((caption, round(timeout, 6)))
        if self.check_word is not None:
            self.states[caption] = self.check_word
        return self.check_word

    def enable_strict(self):
        self.strict += 1

    def pause(self):
        self.paused += 1

    def resume(self):
        self.resumed += 1

    def reset_states(self):
        self.reset += 1


def strict_router(channel, clock=None, flux=None, **kw):
    return make_router(flux=flux, channel=channel, clock=clock or Clock(), guard=True, strict_encode=True, **kw)


def recorder():
    try:
        from positronic.dataset.vector import SimpleSignalWriter
    except ImportError:  # pragma: no cover
        raise unittest.SkipTest('positronic not importable')
    import tempfile
    return SimpleSignalWriter(Path(tempfile.mkdtemp()) / 'robot_command.joints.parquet')


class RouterStrictTests(unittest.TestCase):
    def call(self, model, session='f', task='close the drawer'):
        """One FLUX call as the priority server makes it: prepare, before_lock (waited), hold_now, then the call."""
        raw = {'task': task}
        model.prepare(session, raw)
        waiter = model.before_lock(session, raw)
        if waiter is not None:
            waiter()
        model.hold_now(session, raw)
        return model(flux_obs(task), session_id=session)

    def test_every_not_ready_state_holds_before_the_lock_and_never_calls_flux(self):
        for state, resubmit in ((None, True), (ENCODE_UNKNOWN, True), (ENCODE_FAILED, True), (ENCODE_PENDING, False)):
            with self.subTest(state=state):
                channel = StrictChannel(state, on_submit=state if state == ENCODE_PENDING else ENCODE_PENDING)
                model, _, flux = strict_router(channel)
                model._captions['f'] = 'close the drawer'  # as prepare left it
                with self.assertLogs(router.logger, 'WARNING'):
                    reason = model.hold_now('f', RAW)
                    out = model(flux_obs(), session_id='f')
                self.assertTrue(reason.startswith('encode '), reason)
                self.assertEqual(flux.calls, [])
                self.assertEqual(channel.checks, [])  # decided before the lock
                self.assertEqual(any(force for _, _, force in channel.submits), resubmit)
                self.assertEqual(len(out), 32)
                self.assertEqual(model.strict_counts['pre_lock_not_ready'], 1)

    def test_ready_caption_is_checked_in_the_lock_then_flux_runs(self):
        channel = StrictChannel(ENCODE_READY, on_submit=ENCODE_READY)
        model, _, flux = strict_router(channel)
        out = self.call(model)
        self.assertEqual(len(flux.calls), 1)
        self.assertEqual(channel.checks, [('close the drawer', router.FLUX_CHECK_TIMEOUT_SEC)])
        self.assertEqual(len(out), 32)
        self.assertEqual(model.strict_counts, collections.Counter())

    def test_ready_here_but_not_in_the_backend_holds_in_the_lock(self):
        """Path 2/4: the router saw `ready` earlier, but BFL's cache was cleared or the entry evicted since."""
        for word in (ENCODE_PENDING, ENCODE_UNKNOWN, ENCODE_FAILED, None):
            with self.subTest(word=word):
                channel = StrictChannel(ENCODE_READY, on_submit=ENCODE_READY, check=word)
                model, _, flux = strict_router(channel)
                with self.assertLogs(router.logger, 'WARNING') as logs:
                    self.call(model)
                self.assertEqual(flux.calls, [])
                self.assertEqual(model.strict_counts['in_lock_not_ready'], 1)
                self.assertIn('checked in the lock', '\n'.join(logs.output))
                cause = 'encode_pending' if word == ENCODE_PENDING else (
                    'encode_failed' if word == ENCODE_FAILED else 'encode_unknown')
                self.assertEqual(model.hold_causes['f'][cause], 1, model.hold_causes['f'])

    def test_path_3_a_session_first_routed_to_flux_in_the_lock(self):
        """No prepare and no pre-lock check (its raw request looked like MolmoBot): the lock check still holds."""
        channel = StrictChannel(None, check=ENCODE_PENDING)
        model, _, flux = strict_router(channel)
        with self.assertLogs(router.logger, 'WARNING'):
            model(flux_obs(), session_id='p3')
        self.assertEqual(flux.calls, [])
        self.assertEqual(channel.checks[0][0], 'close the drawer')
        self.assertEqual(model._captions['p3'], 'close the drawer')
        channel.check_word = ENCODE_READY
        channel.states['close the drawer'] = ENCODE_READY  # the worker's later `ready` line
        model(flux_obs(), session_id='p3')
        self.assertEqual(len(flux.calls), 1)

    def test_before_lock_submits_unknown_and_none_then_waits(self):
        for state in (None, ENCODE_UNKNOWN, ENCODE_FAILED):
            with self.subTest(state=state):
                channel = StrictChannel(state)
                model, _, _ = strict_router(channel)
                model._received['f'] = model._clock()
                waiter = model.before_lock('f', RAW)
                self.assertIsNotNone(waiter)
                self.assertEqual(channel.submits, [('f', 'close the drawer', True)])
                waiter()
                self.assertEqual(channel.waits[0][0], 'close the drawer')

    def test_flux_error_resubmits_the_caption(self):
        channel = StrictChannel(ENCODE_READY, on_submit=ENCODE_READY)
        flux = FakeFlux()
        flux.error = RuntimeError('1 caption(s) not encoded yet')  # e.g. the backend's strict miss
        model, _, _ = strict_router(channel, flux=flux)
        with self.assertLogs(router.logger, 'WARNING'):
            out = self.call(model)
        self.assertEqual(len(out), 32)
        self.assertIn(('f', 'close the drawer', True), channel.submits)
        self.assertEqual(model.strict_counts['flux_error_resubmit'], 1)

    def test_a_stuck_caption_restarts_the_backend_once_then_holds(self):
        clock = Clock()
        channel = StrictChannel(ENCODE_PENDING, on_submit=ENCODE_PENDING)
        restarts = []
        done = threading.Event()

        def restart():
            restarts.append(1)
            done.set()
            return FakeFlux()

        model, _, _ = strict_router(channel, clock=clock, flux=router.FluxRoute(FakeFlux()), flux_restart=restart)
        model._captions['f'] = 'close the drawer'
        with self.assertLogs(router.logger, 'WARNING'):
            model.hold_now('f', RAW)
            model(flux_obs(), session_id='f')
            clock.t += router.FLUX_CAPTION_STUCK_SEC + 1
            model.hold_now('f', RAW)
            model(flux_obs(), session_id='f')
        self.assertTrue(done.wait(5))
        wait_for(lambda: model._flux_state == 'up')
        self.assertEqual(restarts, [1])
        self.assertEqual(model.flux_restarts, 1)
        self.assertEqual((channel.paused, channel.reset, channel.resumed), (1, 1, 1))
        with self.assertLogs(router.logger, 'ERROR') as logs:  # no restart left: hold with the cause logged
            clock.t += router.FLUX_CAPTION_STUCK_SEC + 1
            model.hold_now('f', RAW)
            clock.t += router.FLUX_CAPTION_STUCK_SEC + 1
            model.hold_now('f', RAW)
        self.assertIn('no restart left', '\n'.join(logs.output))
        self.assertEqual(model.flux_restarts, 1)

    def test_not_stuck_while_the_encode_fails_quickly(self):
        """A caption whose encode keeps failing is not a stuck worker: every call holds, no restart."""
        clock = Clock()
        channel = StrictChannel(ENCODE_FAILED, on_submit=ENCODE_FAILED)
        model, _, _ = strict_router(channel, clock=clock, flux_restart=lambda: FakeFlux())
        model._captions['f'] = 'close the drawer'
        with self.assertLogs(router.logger, 'WARNING'):
            for _ in range(3):
                model.hold_now('f', RAW)
                model(flux_obs(), session_id='f')
                clock.t += router.FLUX_CAPTION_STUCK_SEC
        self.assertEqual(model.flux_restarts, 0)

    def test_answers_and_strict_holds_keep_one_dtype_and_shape(self):
        channel = StrictChannel(ENCODE_READY, on_submit=ENCODE_READY)
        model, _, _ = strict_router(channel)
        first = self.call(model)
        channel.check_word = ENCODE_PENDING
        with self.assertLogs(router.logger, 'WARNING'):
            held = self.call(model)
        channel.check_word = ENCODE_READY
        after = self.call(model)
        w = recorder()
        for out in (first, held, after):
            self.assertEqual({np.asarray(s[ACTION]).dtype for s in out}, {np.dtype(np.float32)})
            self.assertEqual({np.asarray(s[ACTION]).shape for s in out}, {(8,)})
            for step in out:
                w._normalize_value(np.asarray(step[ACTION])[:7].copy())

    def test_strict_needs_the_hold_and_the_channel(self):
        with self.assertRaises(ValueError):
            make_router(channel=None, guard=True, strict_encode=True)
        with self.assertRaises(ValueError):
            make_router(channel=StrictChannel(), hold=False, guard=True, strict_encode=True)

    def test_off_by_default(self):
        channel = StrictChannel(None)
        model, _, flux = make_router(channel=channel, guard=True)
        model(flux_obs(), session_id='f')  # r3: an unknown caption goes to FLUX
        self.assertEqual(len(flux.calls), 1)
        self.assertEqual(channel.checks, [])

    def test_hold_causes(self):
        for reason, cause in (('encode unknown', 'encode_unknown'), ('encode none', 'encode_unknown'),
                              ('encode no answer (checked in the lock)', 'encode_unknown'),
                              ('encode pending (checked in the lock)', 'encode_pending'),
                              ('encode failed', 'encode_failed')):
            self.assertEqual(router.flux_hold_cause(reason), cause)
        self.assertIn('encode_unknown', router.FLUX_HOLD_CAUSES)
        self.assertEqual(router.ENCODE_STATE_READY, ENCODE_READY)


class BackendStrictTests(AheadCase):
    def test_miss_raises_without_encoding_and_queues_on_the_worker(self):
        ahead = self.make()
        queued = []
        ahead.worker = type('W', (), {'submit': lambda self, c, conn=None: queued.append(c)})()
        ahead.strict = True
        with captured_log() as log, self.assertRaises(fb.CaptionNotReady):
            ahead.text_contexts(self.encoder, ['close the drawer'], 'cuda')
        self.assertEqual(self.encoder.calls, [])
        self.assertEqual(queued, ['close the drawer'])
        self.assertEqual(ahead.counts['strict_miss'], 1)
        self.assertIn('strict miss', log.getvalue())

    def test_unfinished_entry_raises_and_stays(self):
        block = threading.Event()
        ahead = self.make(block=block)
        self.request('close the drawer')
        ahead.strict = True
        with captured_log(), self.assertRaises(fb.CaptionNotReady):
            ahead.text_contexts(self.encoder, ['close the drawer'], 'cuda')
        self.assertIn(('close the drawer', None), ahead.table)
        block.set()
        self.wait_done('close the drawer')
        with captured_log():
            out = ahead.text_contexts(self.encoder, ['close the drawer'], 'cuda')
        self.assertEqual(out, [FakeTensor('ctx:close the drawer:None', 'cuda', 'bfloat16')])
        self.assertEqual(len(self.encoder.calls), 1)  # the ahead encode only
        self.assertEqual(ahead.table, {})

    def test_failed_entry_raises(self):
        ahead = self.make(fail=1)
        self.request('close the drawer')
        f = ahead.table.get(('close the drawer', None))
        if f is not None:
            import concurrent.futures
            concurrent.futures.wait([f], timeout=5)
        ahead.strict = True
        with captured_log(), self.assertRaises(fb.CaptionNotReady):
            ahead.text_contexts(self.encoder, ['close the drawer'], 'cuda')
        self.assertEqual(len(self.encoder.calls), 1)

    def test_off_by_default_encodes_in_call(self):
        ahead = self.make()
        self.assertFalse(ahead.strict)
        with captured_log():
            out = ahead.text_contexts(self.encoder, ['open the box'], 'cuda')
        self.assertEqual(out, [FakeTensor('ctx:open the box:None', 'cuda', 'bfloat16')])


class ChannelStrictTests(AheadCase):
    def start(self, **kw):
        ahead = self.make(table=64, **kw)
        ahead.adapter = self.adapter
        self.worker = fb.EncodeWorker(ahead, 0, 4)
        with captured_log():
            self.worker.start()
        self.addCleanup(self.worker.stop)
        self.channel = EncodeChannel(self.worker.port, pending_ttl=30)
        self.addCleanup(self.channel.close)
        return ahead

    def test_check_answers_cached_and_queues_new(self):
        self.start()
        self.policy._ctx_cache['close the drawer'] = (FakeTensor('c', 'cuda'), None)
        with captured_log():
            self.assertEqual(self.channel.check('close the drawer', 2), ENCODE_READY)
            word = self.channel.check('open the box', 2)
            self.assertIn(word, (ENCODE_PENDING, ENCODE_READY))
            self.assertEqual(self.channel.wait('open the box', 5), ENCODE_READY)
            self.assertEqual(self.channel.check('open the box', 2), ENCODE_READY)  # finished entry in the table
        self.assertEqual(len(self.encoder.calls), 1)

    def test_strict_now_and_on_a_new_connection(self):
        ahead = self.start()
        with captured_log():
            self.channel.enable_strict()
            wait_for(lambda: self.channel.strict_on)
            self.assertTrue(ahead.strict)
            ahead.strict = False  # as a restarted backend would start
            self.channel._drop(self.channel._sock, 'test')
            self.channel.submit('s', 'close the drawer')
            wait_for(lambda: ahead.strict)
            self.assertEqual(self.channel.wait('close the drawer', 5), ENCODE_READY)

    def test_pause_sends_nothing_and_resume_reconnects(self):
        self.start()
        with captured_log():
            self.assertIn(self.channel.check('a', 2), (ENCODE_PENDING, ENCODE_READY))
            connections = self.channel.connections
            self.channel.pause()
            self.assertIsNone(self.channel.check('b', 0.3))
            self.assertEqual(self.channel.connections, connections)
            self.channel.resume()
            self.assertIn(self.channel.check('b', 2), (ENCODE_PENDING, ENCODE_READY))
            self.assertEqual(self.channel.connections, connections + 1)


class ConfigTests(unittest.TestCase):
    def test_guard_command_turns_strict_on(self):
        model = router.COMMANDS['droid_flux_suite_guard'].kwargs['model']
        self.assertIs(model.kwargs.get('flux_strict_encode'), True)
        self.assertIs(model.kwargs.get('guard'), True)
        self.assertIsNot(router.COMMANDS['droid_flux_suite'].kwargs['model'].kwargs.get('flux_strict_encode'), True)

    def test_launcher_gets_the_table(self):
        from unittest import mock
        with mock.patch('subprocess.Popen') as popen, mock.patch('pathlib.Path.exists', return_value=True):
            router.start_flux_backend('/py', 'ckpt', None, None, 9000, encode_port=9101, encode_batch=4,
                                      te_mode='stream', encode_table=router.FLUX_STRICT_ENCODE_TABLE)
        command = popen.call_args[0][0]
        i = command.index('--encode-table')
        self.assertEqual(command[i + 1], '64')
        self.assertLess(i, command.index('--'))


if __name__ == '__main__':
    unittest.main()
