"""stage2-suite-v3-hold: 3a (fp32 caption encoder forms, launcher side), 3b (the hold path), 3c (the encode worker
on its own port, and the router's persistent channel to it).

- `AllOffTests`: every new switch off is stage2-suite-v2-latency: the backend command, the factory's call, the
  router's FLUX call, `prepare`, `before_lock`, the launcher's hooks and its arguments.
- `HoldTests`: the hold path on a fake FLUX model and a fake channel: a context pending past the wait, a failed
  encode, a backend timeout, a closed connection, any other error, no time left, the deadline passed to the call,
  the first-call gripper and the commanded one, the chunk length, the per-session count and its log lines.
- `HoldBackendTests`: the hold path against the FLUX stand-in through the stage's own client: a hung call holds
  within the deadline and the late answer is never read as the next call's.
- `HoldServerTests`: through the priority server, a FLUX call whose caption is pending waits before the lock, so a
  MolmoBot call is served meanwhile; then it holds.
- `WorkerChannelTests`: the encode worker and `EncodeChannel` over a real socket, with the fake torch and encoder of
  the 2a tests: replies, the batch cap, failures, the in-call hook using the worker's result, a lost worker.
- `FormArgTests`: `--te-mode`/`--encode-port`/`--encode-batch` reach `EncodeAhead`/`EncodeWorker`. The fp32 forms
  themselves need torch and the real encoder: `te_form_check.py` runs them on the VM.
"""

import asyncio
import collections
import threading
import time
import types
import unittest
from unittest import mock

import numpy as np
from positronic.offboard.spec import PolicyDeployment
from positronic.policy.processors import ChunkedSchedule

from roboperst import molmobot as mb
from roboperst.molmobot import flux_backend as fb
from roboperst.molmobot import flux_client, router
from roboperst.molmobot.flux_client import (ENCODE_FAILED, ENCODE_PENDING, ENCODE_READY, ENCODE_UNKNOWN,
                                            EncodeChannel, FluxCallTimeout)
from roboperst.molmobot.gpulock import PriorityPolicyServer
from test_molmobot_encode_ahead import AheadCase, FakeTensor, captured_log, wait_for
from test_molmobot_gpulock import FakeConnection, run, wait_until
from test_molmobot_router import FakeModel

ACTION = 'action'
JOINTS = np.array([0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7], np.float32)


def flux_obs(task='close the drawer', grip=0.25):
    """The router's combined observation as the FLUX route sees it (only FLUX's fields matter here)."""
    return {
        'observation/joint_position': JOINTS.copy(),
        'observation/gripper_position': np.array([grip], np.float32),
        'observation/wrist_image_left': np.zeros((4, 4, 3), np.uint8),
        'observation/exterior_image_1_left': np.zeros((4, 4, 3), np.uint8),
        'observation/exterior_image_2_left': np.zeros((4, 4, 3), np.uint8),
        'prompt': task,
        mb.TASK: task,
    }


class Clock:
    def __init__(self, t=100.0):
        self.t = t

    def __call__(self):
        return self.t


class FakeFlux(FakeModel):
    """FLUX behind `call_within`: answers `rows` actions whose last gripper is `grip`, or raises `error`."""

    def __init__(self, rows=32, grip=0.9):
        super().__init__(router.FLUX3)
        self.rows, self.grip, self.error = rows, grip, None
        self.within = []

    def call_within(self, obs, *, session_id, seconds):
        self.within.append((session_id, round(seconds, 6)))
        if self.error is not None:
            raise self.error
        self.calls.append((session_id, obs.get(mb.TASK)))
        out = [{ACTION: np.full(8, 0.5, np.float32)} for _ in range(self.rows)]
        out[-1][ACTION][7] = self.grip
        return out


class FakeChannel:
    def __init__(self, state=None, on_submit=ENCODE_PENDING):
        self.states = collections.defaultdict(lambda: state)
        self.on_submit = on_submit
        self.submits = []
        self.waits = []
        self.after_wait = None  # the state `wait` leaves behind

    def submit(self, session_id, caption, *, force=False):
        self.submits.append((session_id, caption, force))
        self.states[caption] = self.on_submit
        return True

    def state(self, caption):
        return self.states[caption]

    def wait(self, caption, timeout):
        self.waits.append((caption, round(timeout, 6)))
        if self.after_wait is not None:
            self.states[caption] = self.after_wait
        return self.states[caption]

    def close(self):
        pass


def make_router(flux=None, channel=None, hold=True, clock=None, **kw):
    bot = FakeModel(router.MOLMOBOT)
    flux = flux or FakeFlux()
    model = router.RouterModel({router.MOLMOBOT: bot, router.FLUX3: flux}, route_rule='suite_flux',
                               encode_channel=channel, hold=hold, clock=clock or Clock(), **kw)
    return model, bot, flux


RAW_CLOSE = {'task': 'close the drawer'}


# -- all off ----------------------------------------------------------------------------------------------------------
class AllOffTests(unittest.TestCase):
    def test_backend_command_unchanged_with_the_new_defaults(self):
        from positronic.vendors.flux3_action.server import BACKEND_SCRIPT

        old = [__import__('sys').executable, '-P', str(BACKEND_SCRIPT), '--checkpoint', 'ckpt', '--port', '9001',
               '--revision', 'rev', '--subfolder', 'sub']
        cases = [({}, old),
                 ({'encode_ahead': 4}, [old[0], '-P', router.FLUX_BACKEND_LAUNCHER, '--encode-ahead', '4',
                                        '--backend-script', str(BACKEND_SCRIPT), '--', *old[3:]]),
                 ({'te_mode': 'bf16', 'encode_port': 0, 'encode_batch': 7}, old)]
        for kw, want in cases:
            with mock.patch('subprocess.Popen') as popen:
                router.start_flux_backend(old[0], 'ckpt', 'rev', 'sub', 9001, **kw)
            self.assertEqual(popen.call_args.args[0], want, kw)

    def test_backend_command_with_the_new_switches(self):
        from positronic.vendors.flux3_action.server import BACKEND_SCRIPT

        py = __import__('sys').executable
        tail = ['--backend-script', str(BACKEND_SCRIPT), '--', '--checkpoint', 'c', '--port', '9001']
        cases = [({'te_mode': 'stream'}, ['--encode-ahead', '1', '--te-mode', 'stream']),
                 ({'encode_port': 9101}, ['--encode-ahead', '1', '--encode-port', '9101', '--encode-batch', '4']),
                 ({'encode_ahead': 2, 'te_mode': 'resident', 'encode_port': 9101, 'encode_batch': 1},
                  ['--encode-ahead', '2', '--te-mode', 'resident', '--encode-port', '9101', '--encode-batch', '1'])]
        for kw, flags in cases:
            with mock.patch('subprocess.Popen') as popen:
                router.start_flux_backend(py, 'c', None, None, 9001, **kw)
            self.assertEqual(popen.call_args.args[0], [py, '-P', router.FLUX_BACKEND_LAUNCHER, *flags, *tail], kw)

    def build(self, **kw):
        bot, flux = FakeModel('molmobot'), FakeModel('flux3')
        starts = []
        with mock.patch.object(router, '_load_molmobot', side_effect=lambda *a: bot), \
                mock.patch.object(router, 'start_flux_backend',
                                  side_effect=lambda *a, **k: starts.append((a, k)) or ('proc',)), \
                mock.patch.object(router, 'finish_flux_backend', side_effect=lambda *a: flux), \
                mock.patch.object(router, 'close_flux_backend'):
            model = router.router_model.override(route_rule='suite_flux', **kw).instantiate()
        self.addCleanup(model.close)
        return model, starts

    def test_factory_defaults_are_v2_latency(self):
        model, starts = self.build()
        self.assertEqual(starts[0][1], {})
        self.assertIsNone(model._channel)
        self.assertFalse(model._hold)
        self.assertIsNone(model._encode_ahead)
        model, starts = self.build(flux_encode_ahead=2)
        self.assertEqual(starts[0][1], {'encode_ahead': 2})
        self.assertIsInstance(model._encode_ahead, flux_client.EncodeAhead)
        self.addCleanup(model._encode_ahead.shutdown)
        self.assertIsNone(model._channel)

    def test_factory_switches(self):
        model, starts = self.build(flux_te_mode='stream', flux_encode_port=9101, flux_encode_batch=4, flux_hold=True,
                                   flux_encode_ahead=1)
        self.assertEqual(starts[0][1], {'encode_ahead': 1, 'te_mode': 'stream', 'encode_port': 9101,
                                        'encode_batch': 4})
        self.assertIsInstance(model._channel, EncodeChannel)
        self.assertEqual(model._channel.address, ('127.0.0.1', 9101))
        self.assertIsNone(model._encode_ahead)  # the channel replaces 2a's client
        self.assertTrue(model._hold)
        self.assertEqual((model._hold_wait, model._hold_deadline), (8.0, 11.5))

    def test_factory_bad_values(self):
        for kw in ({'flux_te_mode': 'fp16'}, {'flux_encode_port': 9000}, {'flux_encode_port': 70000},
                   {'flux_encode_batch': 0}, {'flux_hold': True, 'flux_hold_wait': 12.0},
                   {'flux_hold': True, 'flux_hold_wait': 0}):
            with self.assertRaises(ValueError, msg=kw):
                self.build(**kw)

    def test_router_without_the_switches_calls_flux_as_before(self):
        flux = FakeFlux()
        flux.error = AssertionError('call_within must not be used')
        model, bot, _ = make_router(flux=flux, hold=False)
        model.prepare('s', RAW_CLOSE)
        self.assertEqual(model._received, {})
        self.assertIsNone(model.before_lock('s', RAW_CLOSE))
        self.assertEqual(model(flux_obs(), session_id='s'), [{'model': router.FLUX3}])
        model, _, _ = make_router(flux=FakeModel(router.FLUX3), hold=False)
        with mock.patch.object(FakeModel, '__call__', side_effect=FluxCallTimeout('hung')):
            with self.assertRaises(FluxCallTimeout):  # v2-latency: the session's call fails
                model(flux_obs(), session_id='t')

    def test_launcher_defaults_install_no_form_and_no_worker(self):
        case = AheadCase()
        ahead = case.make()
        self.addCleanup(ahead.executor.shutdown, wait=True, cancel_futures=True)
        self.assertIsNone(ahead.form)
        enc = object()
        self.assertIs(ahead._formed(enc), enc)
        argv = ['--backend-script', '/x/backend.py', '--encode-ahead', '2', '--', '--port', '1']
        with mock.patch.object(fb, 'module_files', return_value={}), \
                mock.patch.object(fb, 'pin_report', return_value={'a': {'ok': True}}), \
                mock.patch.object(fb, 'EncodeAhead') as ahead_cls, \
                mock.patch.object(fb, 'EncodeWorker') as worker_cls, \
                mock.patch.object(fb, 'run_backend') as run_backend, \
                mock.patch.dict('sys.modules', {'torch': types.ModuleType('torch'),
                                                'flux_action': types.ModuleType('flux_action'),
                                                'flux_action.policy': types.ModuleType('flux_action.policy'),
                                                'flux_action.serving': types.ModuleType('flux_action.serving')}):
            serving = __import__('sys').modules['flux_action.serving']
            serving.protocol, serving.robolab = object(), object()
            __import__('sys').modules['flux_action'].policy = __import__('sys').modules['flux_action.policy']
            __import__('sys').modules['flux_action'].serving = serving
            fb.main(argv)
        self.assertEqual(ahead_cls.call_args.kwargs['te_mode'], 'bf16')
        self.assertEqual(ahead_cls.call_args.kwargs['cap'], 2)
        worker_cls.assert_not_called()
        run_backend.assert_called_once_with('/x/backend.py', ['--port', '1'])


# -- 3b: the hold path ------------------------------------------------------------------------------------------------
class HoldTests(unittest.TestCase):
    def test_pending_past_the_wait_holds_without_calling_flux(self):
        clock = Clock()
        channel = FakeChannel()
        model, _, flux = make_router(channel=channel, clock=clock)
        model.prepare('s', RAW_CLOSE)
        self.assertEqual(channel.submits, [('s', 'close the drawer', False)])
        clock.t += 1.5
        waiter = model.before_lock('s', RAW_CLOSE)
        waiter()  # still pending afterwards
        self.assertEqual(channel.waits, [('close the drawer', 6.5)])  # B_ctx 8 s from the arrival
        clock.t += 6.5
        with self.assertLogs(router.__name__, 'WARNING') as logs:
            out = model(flux_obs(), session_id='s')
        self.assertEqual(flux.within, [])
        self.assertEqual(len(out), 32)
        self.assertIn('flux hold: session=s reason=encode pending elapsed=8.000 holds=1', logs.output[0])
        self.assertEqual(model.holds['s'], 1)

    def test_ready_during_the_wait_goes_to_flux_with_what_is_left(self):
        clock = Clock()
        channel = FakeChannel()
        channel.after_wait = ENCODE_READY
        model, _, flux = make_router(channel=channel, clock=clock)
        model.prepare('s', RAW_CLOSE)
        clock.t += 0.5
        model.before_lock('s', RAW_CLOSE)()
        clock.t += 3.0  # the encode and the lock queue
        out = model(flux_obs(), session_id='s')
        self.assertEqual(flux.within, [('s', 8.0)])  # H 11.5 s minus 3.5 s
        self.assertEqual(len(out), 32)
        self.assertEqual(model.hold_count, 0)
        self.assertIsNone(model.before_lock('s', RAW_CLOSE))  # ready: no wait

    def test_failed_encode_holds_at_once_and_asks_again(self):
        channel = FakeChannel()
        model, _, flux = make_router(channel=channel)
        model.prepare('s', RAW_CLOSE)
        channel.states['close the drawer'] = ENCODE_FAILED
        self.assertIsNone(model.before_lock('s', RAW_CLOSE))
        with self.assertLogs(router.__name__, 'WARNING') as logs:
            model(flux_obs(), session_id='s')
        self.assertIn('reason=encode failed', logs.output[0])
        self.assertEqual(channel.submits[-1], ('s', 'close the drawer', True))
        self.assertEqual(flux.within, [])

    def test_backend_timeout_closed_connection_and_other_errors_hold(self):
        for error in (FluxCallTimeout('FLUX call gave no answer within 11 s'),
                      ConnectionResetError('connection closed'), RuntimeError('Traceback: the policy refused')):
            model, _, flux = make_router(channel=FakeChannel(ENCODE_READY, on_submit=ENCODE_READY))
            flux.error = error
            model.prepare('s', RAW_CLOSE)
            with self.assertLogs(router.__name__, 'WARNING') as logs:
                out = model(flux_obs(), session_id='s')
            self.assertIn(f'reason={type(error).__name__}', logs.output[0])
            self.assertEqual(len(out), 32)
            self.assertEqual(flux.within, [('s', 11.5)])

    def test_unknown_or_unseen_caption_goes_to_flux(self):
        for state in (ENCODE_UNKNOWN, None, ENCODE_READY):
            model, _, flux = make_router(channel=FakeChannel(state))
            model._captions['s'] = 'close the drawer'
            model(flux_obs(), session_id='s')
            self.assertEqual(len(flux.within), 1, state)
        model, _, flux = make_router(channel=None)  # the hold without the channel: failures only
        model(flux_obs(), session_id='s')
        self.assertEqual(len(flux.within), 1)

    def test_no_time_left_holds_without_calling_flux(self):
        clock = Clock()
        model, _, flux = make_router(channel=FakeChannel(ENCODE_READY, on_submit=ENCODE_READY), clock=clock)
        model.prepare('s', RAW_CLOSE)
        clock.t += 10.7
        with self.assertLogs(router.__name__, 'WARNING') as logs:
            model(flux_obs(), session_id='s')
        self.assertIn('reason=no time left', logs.output[0])
        self.assertEqual(flux.within, [])

    def test_hold_chunk_stands_still_with_the_right_gripper(self):
        model, _, flux = make_router(flux=FakeFlux(rows=24, grip=0.875))
        flux.error = FluxCallTimeout('hung')
        with self.assertLogs(router.__name__, 'WARNING'):
            first = model(flux_obs(grip=0.25), session_id='s')  # first call: the measured gripper
        self.assertEqual(len(first), 32)
        for row in first:
            np.testing.assert_array_equal(row[ACTION][:7], JOINTS)
            self.assertAlmostEqual(float(row[ACTION][7]), 0.25)
            self.assertEqual(row[ACTION].dtype, np.float32)
        self.assertIsNot(first[0][ACTION], first[1][ACTION])
        flux.error = None
        answer = model(flux_obs(), session_id='s')
        self.assertEqual(len(answer), 24)
        flux.error = ConnectionResetError('gone')
        with self.assertLogs(router.__name__, 'WARNING') as logs:
            held = model(flux_obs(grip=0.25), session_id='s')  # the commanded gripper, FLUX's chunk length
        self.assertEqual(len(held), 24)
        self.assertAlmostEqual(float(held[0][ACTION][7]), 0.875)
        self.assertIn('holds=2', logs.output[0])
        with self.assertLogs(router.__name__, 'INFO') as logs:
            model.end_session('s')
        self.assertIn('flux holds: session=s total=2', logs.output[-1])
        self.assertEqual(model.hold_count, 2)
        self.assertNotIn('s', model.holds)
        self.assertNotIn('s', model._last_grip)

    def test_holds_are_counted_per_session(self):
        model, _, flux = make_router()
        flux.error = FluxCallTimeout('hung')
        with self.assertLogs(router.__name__, 'WARNING'):
            for sid in ('a', 'a', 'b'):
                model(flux_obs(), session_id=sid)
        self.assertEqual(dict(model.holds), {'a': 2, 'b': 1})

    def test_molmobot_route_is_untouched(self):
        model, bot, flux = make_router(channel=FakeChannel(ENCODE_PENDING))
        model.prepare('m', {'task': 'pick up the mug'})
        self.assertIsNone(model.before_lock('m', {'task': 'pick up the mug'}))
        self.assertEqual(model(flux_obs('pick up the mug'), session_id='m'), [{'model': router.MOLMOBOT}])
        self.assertEqual(flux.within, [])

    def test_bad_budgets(self):
        with self.assertRaises(ValueError):
            make_router(hold_wait=12.0, hold_deadline=12.0)


class PreLockTests(unittest.TestCase):
    """`hold_now`, `lock_budget`, `force_hold`: the hold decided before the GPU lock (VM block r1 follow-up)."""

    def test_hold_now_for_pending_and_failed_only(self):
        channel = FakeChannel()
        model, _, flux = make_router(channel=channel)
        model.prepare('s', RAW_CLOSE)
        self.assertEqual(model.hold_now('s', RAW_CLOSE), 'encode pending')
        with self.assertLogs(router.__name__, 'WARNING') as logs:
            out = model(flux_obs(), session_id='s')
        self.assertIn('reason=encode pending', logs.output[0])
        self.assertEqual(len(out), 32)
        self.assertEqual(flux.within, [])
        model.prepare('s', RAW_CLOSE)
        channel.states['close the drawer'] = ENCODE_FAILED
        self.assertEqual(model.hold_now('s', RAW_CLOSE), 'encode failed')
        self.assertEqual(channel.submits[-1], ('s', 'close the drawer', True))
        with self.assertLogs(router.__name__, 'WARNING'):
            model(flux_obs(), session_id='s')
        for state in (ENCODE_READY, ENCODE_UNKNOWN, None):
            channel.states['close the drawer'] = state
            self.assertIsNone(model.hold_now('s', RAW_CLOSE), state)
        self.assertIsNone(model.hold_now('m', {'task': 'pick up the mug'}))
        off, _, _ = make_router(channel=FakeChannel(ENCODE_PENDING), hold=False)
        off.prepare('s', RAW_CLOSE)
        self.assertIsNone(off.hold_now('s', RAW_CLOSE))

    def test_lock_budget(self):
        clock = Clock()
        model, _, _ = make_router(channel=FakeChannel(ENCODE_READY, on_submit=ENCODE_READY), clock=clock)
        model.prepare('s', RAW_CLOSE)
        clock.t += 2.0
        self.assertAlmostEqual(model.lock_budget('s', RAW_CLOSE), 11.5 - 2.0 - router.FLUX_HOLD_LOCK_MARGIN_SEC)
        clock.t += 20.0
        self.assertEqual(model.lock_budget('s', RAW_CLOSE), 0.0)
        self.assertIsNone(model.lock_budget('m', {'task': 'pick up the mug'}))
        off, _, _ = make_router(hold=False)
        self.assertIsNone(off.lock_budget('s', RAW_CLOSE))

    def test_force_hold_answers_the_next_call_with_a_hold(self):
        clock = Clock()
        model, _, flux = make_router(channel=FakeChannel(ENCODE_READY, on_submit=ENCODE_READY), clock=clock)
        model.prepare('s', RAW_CLOSE)
        clock.t += 11.3
        self.assertEqual(model.force_hold('s', 'lock wait over 0.100 s'), 'lock wait over 0.100 s')
        with self.assertLogs(router.__name__, 'WARNING') as logs:
            model(flux_obs(), session_id='s')
        self.assertIn('reason=lock wait over 0.100 s elapsed=11.300', logs.output[0])
        self.assertEqual(flux.within, [])
        model(flux_obs(), session_id='s')  # one call only
        self.assertEqual(len(flux.within), 1)


class BlockingFlux(FakeFlux):
    """FLUX whose calls block until `release` is set (a call holding the GPU lock)."""

    def __init__(self):
        super().__init__()
        self.release = threading.Event()
        self.started = threading.Event()

    def call_within(self, obs, *, session_id, seconds):
        self.started.set()
        self.release.wait(5)
        return super().call_within(obs, session_id=session_id, seconds=seconds)


class NoLockServerTests(unittest.TestCase):
    """Through the priority server: holds answered without the GPU lock while another call holds it."""

    def scenario(self, channel, hold_wait, hold_deadline, second_task):
        flux = BlockingFlux()
        inner = router.RouterModel({router.MOLMOBOT: FakeModel(router.MOLMOBOT), router.FLUX3: flux},
                                   route_rule='suite_flux', encode_channel=channel, hold=True, hold_wait=hold_wait,
                                   hold_deadline=hold_deadline)
        model = _Raw(inner)

        async def main():
            server = PriorityPolicyServer(lambda: model, PolicyDeployment(ChunkedSchedule(15.0, None), None),
                                          promote_after_sec=None)
            server._model = model
            a, b = FakeConnection('a'), FakeConnection('b')
            tasks = [asyncio.create_task(server._serve_session(c)) for c in (a, b)]
            await wait_until(lambda: a.sent and b.sent)
            a.observe('close the drawer')
            await wait_until(lambda: flux.started.is_set())
            self.assertTrue(server._infer_lock.locked())
            t0 = time.monotonic()
            b.observe(second_task)
            await wait_until(lambda: b.results(), timeout=5)
            waited = time.monotonic() - t0
            self.assertEqual(a.results(), [])  # a still holds the lock
            self.assertFalse(any(not w[3].done() for w in server._infer_lock._waiters))  # b left no waiter
            flux.release.set()
            await wait_until(lambda: a.results())
            self.assertFalse(server._infer_lock.locked())
            for c in (a, b):
                c.end()
            await asyncio.gather(*tasks)
            return a.results()[0], b.results()[0], waited

        with self.assertLogs(router.__name__, 'WARNING') as logs:
            ra, rb, waited = run(main())
        return ra, rb, waited, logs.output, inner

    def test_pending_after_the_wait_holds_without_the_lock(self):
        channel = FakeChannel(ENCODE_READY)
        channel.states['close the window'] = ENCODE_PENDING  # b's caption stays pending; a's is ready
        channel.submit = lambda sid, caption, force=False: channel.submits.append((sid, caption, force)) or True
        ra, rb, waited, logs, inner = self.scenario(channel, 0.2, 3.0, 'close the window')
        self.assertIn('result', ra)
        self.assertEqual(len(rb['result']), 32)
        self.assertTrue(any('reason=encode pending' in line for line in logs))
        self.assertLess(waited, 2.0)

    def test_lock_wait_past_the_budget_holds_without_the_lock(self):
        channel = FakeChannel(ENCODE_READY, on_submit=ENCODE_READY)
        ra, rb, waited, logs, inner = self.scenario(channel, 0.2, 1.6, 'close the oven')
        self.assertEqual(len(rb['result']), 32)
        self.assertTrue(any('reason=lock wait over' in line for line in logs))
        self.assertLess(waited, 1.6)  # the budget: 1.6 s - 0.3 s
        self.assertGreater(waited, 1.0)
        self.assertEqual(inner.hold_count, 1)

    def test_switches_off_queue_as_before(self):
        model = _Raw(router.RouterModel({router.MOLMOBOT: FakeModel(router.MOLMOBOT), router.FLUX3: FakeFlux()},
                                        route_rule='suite_flux'))

        async def main():
            server = PriorityPolicyServer(lambda: model, PolicyDeployment(ChunkedSchedule(15.0, None), None),
                                          promote_after_sec=None)
            server._model = model
            with mock.patch.object(server, '_acquire_or_disconnect', wraps=server._acquire_or_disconnect) as acq:
                c = FakeConnection('flux')
                task = asyncio.create_task(server._serve_session(c))
                await wait_until(lambda: c.sent)
                c.observe('close the drawer')
                await wait_until(lambda: c.results())
                c.end()
                await task
            return acq.call_args_list, c.results()[0]

        calls, result = run(main())
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(calls[0].args), 1)  # the connection only, no budget
        self.assertEqual(result['result'], [{'model': router.FLUX3}])


# -- 3b against the FLUX stand-in ---------------------------------------------------------------------------------------
class HoldBackendTests(unittest.TestCase):
    def test_hung_call_holds_within_the_deadline_and_the_late_answer_is_dropped(self):
        from test_molmobot_flux_client import FluxBackend, _flux_obs, _request_number

        b = FluxBackend('serve,hang')
        self.addCleanup(b.close)
        b.model.set_call_timeout(12.0)
        model = router.RouterModel({router.MOLMOBOT: FakeModel(router.MOLMOBOT), router.FLUX3: router.FluxRoute(b.model)},
                                   route_rule='suite_flux', hold=True, hold_wait=0.2, hold_deadline=1.5)
        t0 = time.monotonic()
        with self.assertLogs(router.__name__, 'WARNING') as logs:
            held = model(_flux_obs('close the drawer'), session_id='s')
        self.assertLess(time.monotonic() - t0, 2.5)
        self.assertIn('reason=FluxCallTimeout', logs.output[0])
        self.assertEqual(len(held), 32)
        out = model(_flux_obs('close the drawer'), session_id='s')
        self.assertEqual(_request_number(out), 2)  # its own answer, not request 1's late one
        self.assertEqual(b.model.call_timeout, 12.0)  # restored after each bounded call


# -- 3b through the priority server -------------------------------------------------------------------------------------
class _Raw:
    """RouterModel behind a server with no codec (the request's `task` builds the FLUX observation)."""

    def __init__(self, model):
        self.model = model

    def __call__(self, obs, *, session_id):
        return self.model(flux_obs(obs['task']), session_id=session_id)

    def __getattr__(self, name):
        return getattr(self.model, name)


class HoldServerTests(unittest.TestCase):
    def test_pending_flux_call_waits_without_the_lock_then_holds(self):
        channel = FakeChannel()
        released = threading.Event()

        def wait(caption, timeout):
            channel.waits.append((caption, timeout))
            released.wait(5)
            return channel.states[caption]

        channel.wait = wait
        inner = router.RouterModel({router.MOLMOBOT: FakeModel(router.MOLMOBOT), router.FLUX3: FakeFlux()},
                                   route_rule='suite_flux', encode_channel=channel, hold=True, hold_wait=1.0,
                                   hold_deadline=3.0)
        model = _Raw(inner)

        async def main():
            server = PriorityPolicyServer(lambda: model, PolicyDeployment(ChunkedSchedule(15.0, None), None),
                                          promote_after_sec=None)
            server._model = model
            flux, bot = FakeConnection('flux'), FakeConnection('bot')
            tasks = [asyncio.create_task(server._serve_session(c)) for c in (flux, bot)]
            await wait_until(lambda: flux.sent and bot.sent)
            flux.observe('close the drawer')
            await wait_until(lambda: channel.waits)
            self.assertFalse(server._infer_lock.locked())  # the wait holds no lock
            bot.observe('pick up the mug')
            await wait_until(lambda: bot.results())
            self.assertEqual(flux.results(), [])
            released.set()
            await wait_until(lambda: flux.results())
            for c in (flux, bot):
                c.end()
            await asyncio.gather(*tasks)
            return flux.results()[0]

        with self.assertLogs(router.__name__, 'WARNING') as logs:
            result = run(main())
        self.assertIn('reason=encode pending', logs.output[0])
        self.assertEqual(len(result['result']), 32)
        self.assertEqual(inner.holds, collections.Counter({}))  # the session ended: its count was logged and dropped
        self.assertEqual(inner.hold_count, 1)

    def test_no_waiter_means_no_wait(self):
        server = PriorityPolicyServer(lambda: None, PolicyDeployment(ChunkedSchedule(15.0, None), None),
                                      promote_after_sec=None)
        for model in (FakeModel(router.MOLMOBOT),  # no `before_lock` at all (stage2-suite-v2-latency's models)
                      router.RouterModel({router.MOLMOBOT: FakeModel(router.MOLMOBOT), router.FLUX3: FakeFlux()},
                                         route_rule='suite_flux')):  # the switches off: `before_lock` gives None
            server._model = model
            with mock.patch('asyncio.to_thread') as to_thread:
                run(server._before_lock('s', RAW_CLOSE))
            to_thread.assert_not_called()

    def test_a_failing_waiter_is_logged_and_the_call_goes_on(self):
        server = PriorityPolicyServer(lambda: None, PolicyDeployment(ChunkedSchedule(15.0, None), None),
                                      promote_after_sec=None)

        def boom():
            raise RuntimeError('wait failed')

        server._model = types.SimpleNamespace(before_lock=lambda sid, raw: boom)
        with self.assertLogs('roboperst.molmobot.gpulock', 'ERROR'):
            run(server._before_lock('s', RAW_CLOSE))


# -- 3c: the worker and the channel ---------------------------------------------------------------------------------------
class WorkerChannelTests(AheadCase):
    def start(self, batch=4, cap=1, table=16, connected=True, **encoder_kw):
        ahead = self.make(cap=cap, table=table, **encoder_kw)
        if connected:
            ahead.adapter = self.adapter
        self.worker = fb.EncodeWorker(ahead, 0, batch)
        with captured_log():
            self.worker.start()
        self.addCleanup(self.worker.stop)
        self.channel = EncodeChannel(self.worker.port, pending_ttl=30)
        self.addCleanup(self.channel.close)
        return ahead

    def submit(self, caption, **kw):
        with captured_log():
            self.assertTrue(self.channel.submit('s', caption, **kw))
            return self.channel.wait(caption, 5)

    def test_no_backend_connection_yet_is_unknown(self):
        self.start(connected=False)
        self.assertEqual(self.submit('close the drawer'), ENCODE_UNKNOWN)

    def test_pending_then_ready_and_the_hook_uses_it(self):
        block = threading.Event()
        ahead = self.start(block=block)
        with captured_log():
            self.channel.submit('s', 'close the drawer')
            wait_for(lambda: ('close the drawer', 'pending') in self.channel.replies)
            self.assertEqual(self.channel.state('close the drawer'), ENCODE_PENDING)
            self.assertFalse(self.channel.submit('s', 'close the drawer'))  # pending: not sent again
            block.set()
            self.assertEqual(self.channel.wait('close the drawer', 5), ENCODE_READY)
            out = ahead.text_contexts(self.encoder, ['close the drawer'], 'cuda')  # the installed hook
        self.assertEqual(out, [FakeTensor('ctx:close the drawer:None', 'cuda', 'bfloat16')])
        self.assertEqual(len(self.encoder.calls), 1, self.encoder.calls)  # the hook used the worker's encode
        self.assertEqual(ahead.counts['used'], 1)

    def test_cached_and_unsupported(self):
        ahead = self.start()
        self.policy._ctx_cache['close the drawer'] = (FakeTensor('c', 'cuda'), None)
        self.assertEqual(self.submit('close the drawer'), ENCODE_READY)
        self.policy._offload_text_encoder = False
        self.assertEqual(self.submit('open the box'), ENCODE_READY)  # unsupported: do not wait
        self.assertIn(('open the box', 'unsupported'), self.channel.replies)
        self.assertEqual(self.encoder.calls, [])
        self.assertEqual(len(ahead.table), 0)

    def test_batches_stay_within_the_cap(self):
        block = threading.Event()
        self.start(batch=4, block=block)
        captions = [f'close drawer {i}' for i in range(7)]
        with captured_log():
            for c in captions:
                self.channel.submit('s', c)
            wait_for(lambda: sum(w == 'pending' for _, w in self.channel.replies) == 7)
            block.set()
            for c in captions:
                self.assertEqual(self.channel.wait(c, 5), ENCODE_READY, c)
        sizes = [len(call[0]) for call in self.encoder.calls]
        self.assertEqual(sum(sizes), 7)
        self.assertLessEqual(max(sizes), 4)
        self.assertGreater(max(sizes), 1)  # the captions queued behind the blocked first encode were batched
        self.assertEqual(self.encoder.max_running, 1)
        ready = [r for r in self.channel.replies if r[1] == 'ready']
        self.assertEqual(len(ready), 7)

    def test_failed_encode_reports_failed_then_a_forced_submit_encodes_again(self):
        ahead = self.start(fail=1)
        self.assertEqual(self.submit('close the drawer'), ENCODE_FAILED)
        wait_for(lambda: ('close the drawer', None) not in ahead.table)
        self.assertEqual(self.submit('close the drawer', force=True), ENCODE_READY)
        self.assertEqual(len(self.encoder.calls), 2)

    def test_full_table_is_unknown(self):
        block = threading.Event()
        self.start(table=1, block=block)
        with captured_log():
            self.channel.submit('s', 'a')
            wait_for(lambda: ('a', 'pending') in self.channel.replies)
            self.assertEqual(self.submit('b'), ENCODE_UNKNOWN)
            block.set()

    def test_a_lost_worker_turns_pending_into_unknown(self):
        block = threading.Event()
        self.start(block=block)
        with captured_log():
            self.channel.submit('s', 'close the drawer')
            wait_for(lambda: ('close the drawer', 'pending') in self.channel.replies)
            with self.assertLogs(flux_client.__name__, 'WARNING'):
                self.worker.server.shutdown()
                self.worker.server.server_close()
                self.channel._sock.shutdown(__import__('socket').SHUT_RDWR)
                self.assertEqual(self.channel.wait('close the drawer', 5), ENCODE_UNKNOWN)
            block.set()

    def test_unreachable_worker_never_blocks_and_is_unknown(self):
        import socket

        with socket.socket() as probe:
            probe.bind(('127.0.0.1', 0))
            port = probe.getsockname()[1]
        channel = EncodeChannel(port, connect_timeout=0.5)
        self.addCleanup(channel.close)
        t0 = time.monotonic()
        with self.assertLogs(flux_client.__name__, 'WARNING'):
            self.assertTrue(channel.submit('s', 'close the drawer'))
            self.assertLess(time.monotonic() - t0, 0.05)
            self.assertEqual(channel.wait('close the drawer', 3), ENCODE_UNKNOWN)

    def test_pending_too_long_becomes_unknown(self):
        clock = Clock()
        channel = EncodeChannel(1, connect_timeout=0.1, pending_ttl=30, clock=clock)
        self.addCleanup(channel.close)
        with channel._cv:
            channel._set_locked('x', ENCODE_PENDING)
        clock.t += 31
        with self.assertLogs(flux_client.__name__, 'WARNING'):
            self.assertEqual(channel.state('x'), ENCODE_UNKNOWN)

    def test_bad_request_lines_are_answered_unknown(self):
        import json
        import socket

        self.start()
        with socket.create_connection(('127.0.0.1', self.worker.port), timeout=2) as s:
            s.sendall(b'not json\n{"op": "other"}\n')
            f = s.makefile('rb')
            replies = [json.loads(f.readline()) for _ in range(2)]
        self.assertEqual([r['state'] for r in replies], ['unknown', 'unknown'])


class FormArgTests(unittest.TestCase):
    def test_form_and_worker_arguments(self):
        argv = ['--backend-script', '/x/backend.py', '--te-mode', 'stream', '--encode-port', '9101',
                '--encode-batch', '3', '--', '--port', '1']
        with mock.patch.object(fb, 'module_files', return_value={}), \
                mock.patch.object(fb, 'pin_report', return_value={'a': {'ok': True}}), \
                mock.patch.object(fb, 'EncodeAhead') as ahead_cls, \
                mock.patch.object(fb, 'EncodeWorker') as worker_cls, \
                mock.patch.object(fb, 'run_backend'), \
                mock.patch.dict('sys.modules', {'torch': types.ModuleType('torch'),
                                                'flux_action': types.ModuleType('flux_action'),
                                                'flux_action.policy': types.ModuleType('flux_action.policy'),
                                                'flux_action.serving': types.ModuleType('flux_action.serving')}):
            import sys

            sys.modules['flux_action.serving'].protocol = object()
            sys.modules['flux_action.serving'].robolab = object()
            sys.modules['flux_action'].policy = sys.modules['flux_action.policy']
            sys.modules['flux_action'].serving = sys.modules['flux_action.serving']
            fb.main(argv)
        self.assertEqual(ahead_cls.call_args.kwargs['te_mode'], 'stream')
        self.assertEqual(ahead_cls.call_args.kwargs['cap'], 1)
        worker_cls.assert_called_once_with(ahead_cls.return_value, 9101, 3)
        worker_cls.return_value.start.assert_called_once_with()

    def test_bad_arguments(self):
        for argv in (['--te-mode', 'fp16'], ['--encode-batch', '0'], ['--encode-port', '70000']):
            with self.assertRaises(SystemExit), mock.patch('sys.stderr'):
                fb.main(['--backend-script', '/x', *argv])
        with self.assertRaises(ValueError):
            fb.EncoderForm(None, 'bf16')
        case = AheadCase()
        with self.assertRaises(ValueError):
            case.make()  # a valid one, then a bad te_mode
            fb.EncodeAhead(case.robolab, None, case.policy_module, case.torch, cap=1, te_mode='fp16')

    def test_form_is_applied_under_the_gate_before_every_encode(self):
        case = AheadCase()
        ahead = case.make()
        self.addCleanup(ahead.executor.shutdown, wait=True, cancel_futures=True)
        seen = []

        class Form:
            mode = 'stream'

            def ensure(self, enc):
                seen.append((enc, ahead.gate._value))

        ahead.form = Form()
        with captured_log():
            ahead.text_contexts(case.encoder, ['a'], 'cuda')
            ahead._encode_raw(case.encoder, 'b', None)
            ahead._encode_batch_raw(case.encoder, ['c', 'd'], None)
        self.assertEqual(seen, [(case.encoder, 0)] * 3)  # the gate (cap 1) was held each time


if __name__ == '__main__':
    unittest.main()
