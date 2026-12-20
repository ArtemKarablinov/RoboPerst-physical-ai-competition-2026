"""stage-src-s2suite-v4-guard r5 (14 Nov): log-only additions and one switch, no change to answers.

- `CallTimingsTests`: the `call timings:` codec ported from stage-src-skcct r2: its line, pass-through, a logging
  failure never fails a call; off by default; outermost (above the guard) in `droid_flux_suite_guard`, with the
  client stack and spec unchanged.
- `MemoryLogTests`: `RouterModel.log_memory` logs this process's torch figures and asks the channel for the FLUX
  backend's; never raises; the guard command sets 300 s.
- `IdleReleaseTests`: the switch empties the CUDA caches only when the last live session ends; off by default.
- `WorkerMemoryTests`: the worker's `mem` / `empty_cache` replies, and the channel logging them over a real socket.
"""

import logging
import re
import types
import unittest
from unittest import mock

from roboperst.molmobot import flux_backend as fb
from roboperst.molmobot import router
from roboperst.molmobot.flux_client import EncodeChannel
from test_molmobot_encode_ahead import AheadCase, captured_log, wait_for
from test_molmobot_hold_v3 import FakeChannel, FakeFlux, flux_obs, make_router

LINE = re.compile(r'^call timings: session=(\S+) n=(\d+) call_id=(.*) records=(\S+) raw=(.*) server_sec=([\d.]+)$')
BOARD = [{'call_id': 3, 'elapsed_sec': 4.123}, {'call_id': 4, 'elapsed_sec': 4.087}]


class Inner:
    """A codec stand-in: wraps by returning the function, records what passes."""

    def __init__(self):
        self.seen = []
        self.meta = {'m': 1}
        self.training_encoder = None

    def encode(self, data):
        return {'enc': data}

    def decode(self, data):
        return {'dec': data}

    def to_spec(self):
        return {'name': 'inner'}

    def wrap(self, function):
        def call(obs):
            self.seen.append(obs)
            return function(obs)
        return call


def session_fn(result=None, error=None):
    import functools

    def model(obs, *, session_id):
        if error is not None:
            raise error
        return result
    return functools.partial(model, session_id='s1')


class CallTimingsTests(unittest.TestCase):
    def test_line_and_pass_through(self):
        inner = Inner()
        codec = router.CallTimingsLogCodec(inner)
        call = codec.wrap(session_fn(result=[1, 2]))
        with self.assertLogs(router.logger, 'INFO') as cm:
            self.assertEqual(call({'call_id': 5, 'call_timings': BOARD}), [1, 2])
            call({})
        lines = [r.getMessage() for r in cm.records if r.getMessage().startswith('call timings:')]
        self.assertEqual(len(lines), 2)
        m = LINE.match(lines[0])
        self.assertEqual(m.group(1, 2, 3, 4), ('s1', '1', '5', '2'))
        self.assertEqual(LINE.match(lines[1]).group(2, 3, 4), ('2', 'None', '0'))
        self.assertEqual(len(inner.seen), 2)
        self.assertEqual(codec.encode({'a': 1}), {'enc': {'a': 1}})
        self.assertEqual(codec.decode(3), {'dec': 3})
        self.assertEqual((codec.meta, codec.to_spec(), codec.inner), ({'m': 1}, {'name': 'inner'}, inner))

    def test_failing_call_is_logged_and_raises(self):
        call = router.CallTimingsLogCodec(Inner()).wrap(session_fn(error=RuntimeError('x')))
        with self.assertLogs(router.logger, 'INFO') as cm, self.assertRaises(RuntimeError):
            call({'call_id': 1})
        self.assertTrue(any(r.getMessage().startswith('call timings: session=s1 n=1') for r in cm.records))

    def test_logging_failure_never_fails_the_call(self):
        call = router.CallTimingsLogCodec(Inner()).wrap(session_fn(result='ok'))
        with mock.patch.object(router, 'describe_call_timings', side_effect=ValueError('bad')), \
                self.assertLogs(router.logger, 'WARNING'):
            self.assertEqual(call({}), 'ok')

    def test_off_by_default_and_outermost_in_the_guard_command(self):
        plain = router.pipeline.instantiate()
        self.assertNotIsInstance(plain.codec, router.CallTimingsLogCodec)
        guard = router.droid_flux_suite_guard.instantiate()
        self.assertIsInstance(guard.codec, router.CallTimingsLogCodec)
        from roboperst.molmobot.guard import GuardCodec
        self.assertIsInstance(guard.codec.inner, GuardCodec)
        off = router.droid_flux_suite_guard.override(log_call_timings=False).instantiate()
        self.assertEqual(guard.local.to_spec(), off.local.to_spec())
        self.assertEqual(guard.codec.meta, off.codec.meta)  # the server codec has no wire spec; its meta is sent


class FakeCuda:
    def __init__(self, available=True):
        self.available = available
        self.reserved = 3 << 30
        self.emptied = 0

    def is_available(self):
        return self.available

    def memory_allocated(self):
        return 2 << 30

    def memory_reserved(self):
        return self.reserved

    def max_memory_reserved(self):
        return 4 << 30

    def mem_get_info(self):
        return (2 << 30, 24 << 30)

    def empty_cache(self):
        self.emptied += 1
        self.reserved = 2 << 30


class MemChannel(FakeChannel):
    def __init__(self):
        super().__init__()
        self.requests = []

    def request(self, op):
        self.requests.append(op)


def fake_torch(cuda):
    return types.SimpleNamespace(cuda=cuda)


class MemoryLogTests(unittest.TestCase):
    def test_line_and_backend_request(self):
        channel = MemChannel()
        model, _, _ = make_router(channel=channel)
        with mock.patch.dict('sys.modules', {'torch': fake_torch(FakeCuda())}), \
                self.assertLogs(router.logger, 'INFO') as cm:
            model.log_memory()
        line = [r.getMessage() for r in cm.records if r.getMessage().startswith('memory: router')][0]
        self.assertIn('allocated_mib=2048 reserved_mib=3072 max_reserved_mib=4096 device_used_mib=22528', line)
        self.assertIn('live_sessions=0', line)
        self.assertEqual(channel.requests, ['mem'])

    def test_never_raises(self):
        model, _, _ = make_router(channel=MemChannel())
        broken = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: 1 / 0))
        with mock.patch.dict('sys.modules', {'torch': broken}), self.assertLogs(router.logger, 'WARNING'):
            model.log_memory()

    def test_guard_command_logs_every_300_s(self):
        model = router.COMMANDS['droid_flux_suite_guard'].kwargs['model']
        self.assertEqual(model.kwargs.get('mem_log_sec'), 300.0)
        self.assertIsNot(model.kwargs.get('cuda_idle_release'), True)

    def test_negative_interval(self):
        with self.assertRaises(ValueError):
            make_router(channel=MemChannel(), mem_log_sec=-1)


class IdleReleaseTests(unittest.TestCase):
    def test_only_when_the_last_session_ends(self):
        channel = MemChannel()
        model, _, _ = make_router(channel=channel, idle_release=True, guard=True)
        cuda = FakeCuda()
        with mock.patch.dict('sys.modules', {'torch': fake_torch(cuda)}), \
                self.assertLogs(router.logger, 'INFO') as cm:
            model(flux_obs(), session_id='a')
            model(flux_obs(), session_id='b')
            model.end_session('a')
            self.assertEqual(cuda.emptied, 0)
            model.end_session('b')
        self.assertEqual(cuda.emptied, 1)
        self.assertEqual(channel.requests, ['empty_cache'])
        self.assertEqual(model.idle_releases, 1)
        self.assertTrue(any('idle release router reserved_mib 3072 -> 2048' in r.getMessage() for r in cm.records))

    def test_off_by_default(self):
        channel = MemChannel()
        model, _, _ = make_router(channel=channel, guard=True)
        cuda = FakeCuda()
        with mock.patch.dict('sys.modules', {'torch': fake_torch(cuda)}), self.assertLogs(router.logger, 'INFO'):
            model(flux_obs(), session_id='a')
            model.end_session('a')
        self.assertEqual(cuda.emptied, 0)
        self.assertEqual(channel.requests, [])


class WorkerMemoryTests(AheadCase):
    def test_worker_replies_and_channel_logs(self):
        ahead = self.make()
        ahead.adapter = self.adapter
        cuda = FakeCuda()
        self.torch.cuda = cuda
        worker = fb.EncodeWorker(ahead, 0, 4)
        with captured_log():
            worker.start()
        self.addCleanup(worker.stop)
        self.assertEqual(worker.memory('mem'), {'op': 'mem', 'allocated_mib': 2048, 'reserved_mib': 3072,
                                                'max_reserved_mib': 4096})
        channel = EncodeChannel(worker.port, pending_ttl=30)
        self.addCleanup(channel.close)
        with captured_log(), self.assertLogs('roboperst.molmobot.flux_client', 'INFO') as cm:
            channel.request('mem')
            channel.request('empty_cache')
            wait_for(lambda: sum('memory: flux' in r.getMessage() for r in cm.records) == 2)
        texts = [r.getMessage() for r in cm.records if 'memory: flux' in r.getMessage()]
        self.assertIn('allocated_mib=2048 reserved_mib=3072', texts[0])
        self.assertIn('reserved_before_mib=3072', texts[1])
        self.assertIn('(after empty_cache)', texts[1])
        self.assertEqual(cuda.emptied, 1)

    def test_worker_error_is_a_reply(self):
        ahead = self.make()
        worker = fb.EncodeWorker(ahead, 0, 4)
        self.addCleanup(worker.server.server_close)
        reply = worker.memory('mem')  # the fake torch has no cuda
        self.assertIn('error', reply)

    def test_unknown_op_is_ignored_by_the_channel(self):
        channel = EncodeChannel(1, pending_ttl=30)
        self.addCleanup(channel.close)
        channel.request('reboot')
        self.assertTrue(channel._outbox.empty())


if __name__ == '__main__':
    logging.basicConfig()
    unittest.main()
