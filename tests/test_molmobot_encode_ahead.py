"""Stage-2 latency fix 2a: captions encoded ahead of the FLUX call (`roboperst.molmobot.flux_backend`, the client
`flux_client.EncodeAhead`, `RouterModel.prepare`, the `prepare` hook in `gpulock`, and the router factory).

torch is not needed: the backend side runs against a fake torch, a fake encoder and the hooked modules' fakes.

- `PinTests`: the five pinned files and the pin report. With `ROBOPERST_FLUX_REF_FILES` set to a JSON object
  {name: path} of the real files (BFL's flux_action with roboperst's policy patch, positronic's FLUX backend), every
  file must match its pin; the VM run sets it, and `flux_backend.py --check-pins` checks the same in the image.
- `ProxyTests`: only a small `encode_only` frame is answered by the proxy; every other frame reaches BFL's loop as
  the same object.
- `EncodeOnlyTests`: every reply (`submitted`, `pending`, `encoded`, `cached`, `full`, `unsupported`, `error`), the
  bound and the eviction.
- `TextContextsTests`: the hook gives the original's result, falls back to the in-call encode on an error, a timeout
  or a queued entry, leaves multi-caption calls to the original and retries an in-call failure once. With the
  reference files set, the original is BFL's own `text_contexts` source.
- `ClientTests`, `PrepareTests`, `GpuLockPrepareTests`, `FactoryTests`: the router side.
- `EndToEndTests`: the launcher in a subprocess, with a fake BFL package (BFL's own `_handle`, `serve_async`,
  `protocol.py` and `text_contexts` when the reference files are set) and a fake `backend.py`, driven by
  positronic's client over a real websocket.
"""

import ast
import asyncio
import concurrent.futures
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

from positronic import keys
from positronic.offboard.spec import PolicyDeployment
from positronic.policy.processors import ChunkedSchedule
from positronic_model_server import protocol as pprotocol
from positronic_model_server.serialization import serialize

from roboperst.molmobot import flux_backend as fb
from roboperst.molmobot import flux_client, router
from roboperst.molmobot.gpulock import PriorityPolicyServer
from test_molmobot_gpulock import FakeConnection, GateModel, run, settle, wait_until
from test_molmobot_router import FakeModel, raw_obs
from test_molmobot_suite import RL_DESC, ROBOLAB_HW, obs as suite_obs

ENCODE_ONLY = fb.ENCODE_ONLY
PIN_NAMES = {'backend', 'robolab', 'protocol', 'policy', 'text_encoder'}


def ref_files():
    """{name: path} of the real pinned files, from `ROBOPERST_FLUX_REF_FILES` (JSON), or None."""
    value = os.environ.get('ROBOPERST_FLUX_REF_FILES')
    return json.loads(value) if value else None


def extract(path, *names):
    """The source of the named top-level functions in `path`, decorators included, in the order given."""
    src = Path(path).read_text()
    lines = src.splitlines()
    found = {}
    for node in ast.parse(src).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names:
            start = min([d.lineno for d in node.decorator_list] + [node.lineno])
            found[node.name] = '\n'.join(lines[start - 1:node.end_lineno])
    missing = set(names) - set(found)
    if missing:
        raise AssertionError(f'{sorted(missing)} not found in {path}')
    # BFL's annotations name modules (`nn`) the fakes do not have: keep them unevaluated, as a lazy-annotations file does
    return 'from __future__ import annotations\n\n\n' + '\n\n\n'.join(found[n] for n in names)


# -- BFL's protocol (`flux_action/serving/protocol.py`): the real file when the reference is set, else this copy ----
PROTOCOL_SRC = '''\
import functools

import msgpack
import numpy as np


def pack_array(obj):
    if (isinstance(obj, (np.ndarray, np.generic))) and obj.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported dtype: {obj.dtype}")
    if isinstance(obj, np.ndarray):
        return {b"__ndarray__": True, b"data": obj.tobytes(), b"dtype": obj.dtype.str, b"shape": obj.shape}
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def unpack_array(obj):
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


Packer = functools.partial(msgpack.Packer, default=pack_array)
packb = functools.partial(msgpack.packb, default=pack_array)
Unpacker = functools.partial(msgpack.Unpacker, object_hook=unpack_array)
unpackb = functools.partial(msgpack.unpackb, object_hook=unpack_array)
'''

# -- BFL's `text_contexts` (`flux_action/models/text_encoder.py`): the real source when the reference is set ------
TEXT_CONTEXTS_SRC = '''\
@torch.no_grad()
def text_contexts(text_encoder, captions, device, *, fixed_length=None):
    encode = getattr(text_encoder, "forward_bucketed_batch", None)
    kwargs = {} if fixed_length is None else {"fixed_length": fixed_length}
    ctxs = (encode(captions, **kwargs) if encode is not None
            else [text_encoder.forward_bucketed(c, **kwargs) for c in captions])
    return [ctx.to(device=device, dtype=torch.bfloat16).clone() for ctx in ctxs]
'''

# -- BFL's `_handle` and `serve_async` (`flux_action/serving/robolab.py`): the real source when the reference is set
HANDLE_SRC = '''\
async def _handle(websocket, adapter: RoboLabPolicy, metadata: dict[str, Any]) -> None:
    import websockets

    packer = protocol.Packer()
    await websocket.send(packer.pack(metadata))
    prev_total = None
    while True:
        try:
            started = time.monotonic()
            obs = protocol.unpackb(await websocket.recv())
            infer_started = time.monotonic()
            response = adapter.infer(obs)
            response["server_timing"] = {"infer_ms": (time.monotonic() - infer_started) * 1000}
            if prev_total is not None:
                response["server_timing"]["prev_total_ms"] = prev_total * 1000
            await websocket.send(packer.pack(response))
            prev_total = time.monotonic() - started
        except websockets.ConnectionClosed:
            break
        except Exception:
            await websocket.send(traceback.format_exc())
            await websocket.close(code=INTERNAL_ERROR, reason="Internal server error. Traceback included in previous frame.")
            raise


async def serve_async(adapter: RoboLabPolicy, *, host: str = "0.0.0.0", port: int = 8000, metadata=None, ready=None):
    import websockets.asyncio.server

    async def handler(websocket):
        await _handle(websocket, adapter, metadata or {})

    async with websockets.asyncio.server.serve(handler, host, port, compression=None, max_size=None) as server:
        if ready is not None:
            ready.set()
        await server.serve_forever()
'''


def load_protocol():
    """BFL's protocol module (the real file when the reference is set)."""
    refs = ref_files()
    src = Path(refs['protocol']).read_text() if refs else PROTOCOL_SRC
    module = types.ModuleType('bfl_protocol')
    exec(compile(src, 'bfl_protocol', 'exec'), module.__dict__)
    return module


PROTO = load_protocol()


# -- fake torch, tensors and encoder -------------------------------------------------------------------------------
class FakeTensor:
    shape = (1, 7, 4)

    def __init__(self, value, device='cpu', dtype='float32'):
        self.value, self.device, self.dtype = value, device, dtype

    def clone(self):
        return FakeTensor(self.value, self.device, self.dtype)

    def to(self, device=None, dtype=None):
        return FakeTensor(self.value, self.device if device is None else device,
                          self.dtype if dtype is None else dtype)

    def __eq__(self, other):
        return isinstance(other, FakeTensor) and (self.value, self.device, self.dtype) == (
            other.value, other.device, other.dtype)

    def __repr__(self):
        return f'FakeTensor({self.value!r}, {self.device!r}, {self.dtype!r})'


class FakeTorch(types.ModuleType):
    """`no_grad()` (a context manager and a decorator) and `bfloat16`; `grad_off` counts the open `no_grad`s."""

    bfloat16 = 'bfloat16'

    def __init__(self):
        super().__init__('torch')
        self.grad_off = threading.local()

    @contextlib.contextmanager
    def _no_grad(self):
        self.grad_off.n = getattr(self.grad_off, 'n', 0) + 1
        try:
            yield
        finally:
            self.grad_off.n -= 1

    def no_grad(self):
        return self._no_grad()

    def grad_enabled(self):
        return getattr(self.grad_off, 'n', 0) == 0


class FakeEncoder:
    """`forward_bucketed_batch`; `block` (an Event) holds the first `block_calls` calls, `fail` fails that many."""

    def __init__(self, torch, block=None, block_calls=1, fail=0):
        self.torch, self.block, self.block_calls, self.fail = torch, block, block_calls, fail
        self.calls = []
        self.mu = threading.Lock()
        self.running = self.max_running = 0

    def forward_bucketed_batch(self, captions, fixed_length=None):
        with self.mu:
            n = len(self.calls)
            self.calls.append((tuple(captions), fixed_length, self.torch.grad_enabled()))
            self.running += 1
            self.max_running = max(self.max_running, self.running)
        try:
            if self.block is not None and n < self.block_calls:
                if not self.block.wait(5):
                    raise TimeoutError('the test never released the encoder')
            if n < self.fail:
                raise RuntimeError(f'encoder failure {n}')
            return [FakeTensor(f'ctx:{c}:{fixed_length}') for c in captions]
        finally:
            with self.mu:
                self.running -= 1


def make_original(torch):
    """BFL's `text_contexts` with the fake torch (its real source when the reference is set)."""
    refs = ref_files()
    src = extract(refs['text_encoder'], 'text_contexts') if refs else TEXT_CONTEXTS_SRC
    namespace = {'torch': torch}
    exec(compile(src, 'bfl_text_contexts', 'exec'), namespace)
    return namespace['text_contexts']


class FakePolicy:
    def __init__(self, encoder, offload=True, profile='default', fixed_length=77, device='cuda'):
        self._offload_text_encoder = offload
        self.config = types.SimpleNamespace(inference_profile=profile, text_fixed_length=fixed_length)
        self._ctx_cache = {}
        self.device = device
        self.text_encoder = encoder


@contextlib.contextmanager
def captured_log():
    """`flux_backend.log` lines written meanwhile (it prints to `sys.stderr`)."""
    buf = io.StringIO()
    with contextlib.redirect_stderr(buf):
        yield buf


class AheadCase(unittest.TestCase):
    """A fresh `EncodeAhead` over fake modules; `self.ahead`, `self.policy`, `self.adapter`, `self.encoder`."""

    def make(self, cap=1, table=4, wait_sec=5.0, te_cpu=True, **encoder_kw):
        self.torch = FakeTorch()
        self.original = make_original(self.torch)
        self.policy_module = types.SimpleNamespace(text_contexts=self.original, _TE_CPU=te_cpu)

        async def handle(websocket, adapter, metadata):
            self.handled = (websocket, adapter, metadata)

        self.robolab = types.SimpleNamespace(_handle=handle)
        self.encoder = FakeEncoder(self.torch, **encoder_kw)
        self.policy = FakePolicy(self.encoder)
        self.adapter = types.SimpleNamespace(policy=self.policy)
        self.ahead = fb.EncodeAhead(self.robolab, PROTO, self.policy_module, self.torch, cap=cap, table=table,
                                    wait_sec=wait_sec)
        self.addCleanup(self.ahead.executor.shutdown, wait=True, cancel_futures=True)
        if encoder_kw.get('block') is not None:
            self.addCleanup(encoder_kw['block'].set)
        return self.ahead

    def request(self, caption):
        with captured_log():
            return self.ahead.encode_only(self.adapter, caption)

    def wait_done(self, caption, fixed_length=None):
        f = self.ahead.table[(caption, fixed_length)]
        concurrent.futures.wait([f], timeout=5)
        self.assertTrue(f.done())
        return f


class PinTests(unittest.TestCase):
    def test_pins_are_well_formed(self):
        self.assertEqual(set(fb.PINS), PIN_NAMES)
        for name, digest in fb.PINS.items():
            self.assertRegex(digest, r'^[0-9a-f]{64}$', name)
        self.assertEqual(set(fb.PIN_MODULES), PIN_NAMES - {'backend'})

    def test_report_of_missing_and_other_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            other = Path(tmp, 'robolab.py')
            other.write_text('# not BFL\n')
            report = fb.pin_report({'robolab': str(other), 'policy': str(Path(tmp, 'absent.py'))})
        self.assertEqual(set(report), PIN_NAMES)
        self.assertEqual(report['robolab']['sha256'], hashlib.sha256(b'# not BFL\n').hexdigest())
        self.assertFalse(report['robolab']['ok'])
        self.assertIsNone(report['policy']['sha256'])
        self.assertFalse(report['policy']['ok'])
        self.assertIsNone(report['backend']['path'])
        self.assertFalse(any(r['ok'] for r in report.values()))

    def test_report_of_matching_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            files = {}
            for name in PIN_NAMES:
                files[name] = str(Path(tmp, f'{name}.py'))
                Path(files[name]).write_text(f'# {name}\n')
            pins = {name: fb.sha256_file(path) for name, path in files.items()}
            with mock.patch.dict(fb.PINS, pins):
                report = fb.pin_report(files)
        self.assertTrue(all(r['ok'] for r in report.values()))

    @unittest.skipUnless(ref_files(), 'ROBOPERST_FLUX_REF_FILES not set')
    def test_reference_files_match_the_pins(self):
        refs = ref_files()
        self.assertEqual(set(refs), PIN_NAMES)
        report = fb.pin_report(refs)
        bad = {n: r['sha256'] for n, r in report.items() if not r['ok']}
        self.assertEqual(bad, {})

    def test_launcher_imports_only_the_standard_library_at_the_top(self):
        tree = ast.parse(Path(fb.__file__).read_text())
        names = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                names.update(a.name.split('.')[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                names.add((node.module or '').split('.')[0])
        names.discard('__future__')
        self.assertTrue(names <= set(sys.stdlib_module_names), names - set(sys.stdlib_module_names))

    def test_router_launcher_path_is_this_file(self):
        self.assertEqual(Path(router.FLUX_BACKEND_LAUNCHER).resolve(), Path(fb.__file__).resolve())

    def test_client_and_backend_agree_on_the_key(self):
        self.assertEqual(flux_client.ENCODE_ONLY, fb.ENCODE_ONLY)


class MainTests(unittest.TestCase):
    def files(self, tmp):
        files = {}
        for name in PIN_NAMES:
            files[name] = str(Path(tmp, f'{name}.py'))
            Path(files[name]).write_text(f'# {name}\n')
        return files

    def test_check_pins_exits_0_on_a_match_and_1_on_a_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            files = self.files(tmp)
            pins = {name: fb.sha256_file(path) for name, path in files.items()}
            for match, code in ((True, 0), (False, 1)):
                out = io.StringIO()
                with mock.patch.object(fb, 'module_files', return_value=files), \
                        mock.patch.dict(fb.PINS, pins if match else {}), \
                        mock.patch.object(fb, 'run_backend') as run_backend, contextlib.redirect_stdout(out), \
                        self.assertRaises(SystemExit) as exit_:
                    fb.main(['--backend-script', files['backend'], '--check-pins'])
                self.assertEqual(exit_.exception.code, code)
                self.assertEqual(json.loads(out.getvalue())['robolab']['ok'], match)
                run_backend.assert_not_called()

    def test_mismatch_installs_nothing_and_runs_the_backend_as_it_is(self):
        with tempfile.TemporaryDirectory() as tmp:
            files = self.files(tmp)
            with mock.patch.object(fb, 'module_files', return_value=files), \
                    mock.patch.object(fb, 'EncodeAhead') as ahead, \
                    mock.patch.object(fb, 'run_backend') as run_backend, captured_log() as log:
                fb.main(['--encode-ahead', '3', '--backend-script', files['backend'], '--',
                         '--checkpoint', 'c', '--port', '9000', '--encode-ahead', 'x'])
        ahead.assert_not_called()
        run_backend.assert_called_once_with(files['backend'], ['--checkpoint', 'c', '--port', '9000',
                                                               '--encode-ahead', 'x'])
        self.assertIn('WARNING pins do not match, no hook installed', log.getvalue())

    def test_bad_cap_or_table(self):
        torch = FakeTorch()
        mods = (types.SimpleNamespace(_handle=None), PROTO, types.SimpleNamespace(text_contexts=None), torch)
        for kw in ({'cap': 0}, {'cap': 1, 'table': 0}):
            with self.assertRaises(ValueError):
                fb.EncodeAhead(*mods, **kw)


class InstallTests(AheadCase):
    def test_install_hooks_both_names(self):
        ahead = self.make()
        original_handle = self.robolab._handle
        with captured_log() as log:
            ahead.install()
        self.assertIs(self.robolab._handle.__wrapped__, original_handle)
        self.assertEqual(self.policy_module.text_contexts, ahead.text_contexts)
        self.assertIs(ahead.original_text_contexts, self.original)
        self.assertIn('installed: cap=1 table=4 wait=5s', log.getvalue())
        ws = object()
        run(self.robolab._handle(ws, self.adapter, {'m': 1}))
        proxy, adapter, metadata = self.handled
        self.assertIsInstance(proxy, fb._ProxySocket)
        self.assertIs(proxy._ws, ws)
        self.assertIs(adapter, self.adapter)
        self.assertEqual(metadata, {'m': 1})


class FakeSocket:
    def __init__(self, frames):
        self.frames = list(frames)
        self.sent = []
        self.remote_address = ('127.0.0.1', 1234)

    async def recv(self):
        return self.frames.pop(0)

    async def send(self, data):
        self.sent.append(data)


class ProxyTests(AheadCase):
    def proxy(self, frames):
        self.make()
        ws = FakeSocket(frames)
        return fb._ProxySocket(ws, self.adapter, self.ahead), ws

    def test_other_frames_pass_as_the_same_object(self):
        frames = [PROTO.packb({'prompt': 'close the drawer', 'endpoint': 'infer'}), 'a text frame', b'\xc1garbage',
                  PROTO.packb([1, 2]), PROTO.packb({ENCODE_ONLY + 'x': 'c'}),
                  bytearray(PROTO.packb({'prompt': 'x'})),
                  PROTO.packb({ENCODE_ONLY: 'c', 'pad': 'x' * fb.SMALL_FRAME})]
        proxy, ws = self.proxy(frames)
        for frame in list(frames):
            self.assertIs(run(proxy.recv()), frame)
        self.assertEqual(ws.sent, [])
        self.assertEqual(self.ahead.table, {})

    def test_encode_only_is_answered_and_never_forwarded(self):
        nxt = PROTO.packb({'prompt': 'close the drawer'})
        frames = [serialize({ENCODE_ONLY: 'close the drawer', 'endpoint': 'infer'}),  # positronic's client
                  PROTO.packb({ENCODE_ONLY: 'close the drawer'}), nxt]
        proxy, ws = self.proxy(frames)
        with captured_log():
            self.assertIs(run(proxy.recv()), nxt)
        replies = [PROTO.unpackb(m) for m in ws.sent]
        self.assertEqual(replies[0], {ENCODE_ONLY: 'submitted', 'table': 1})
        self.assertIn(replies[1][ENCODE_ONLY], ('pending', 'encoded'))

    def test_other_attributes_go_to_the_socket(self):
        proxy, ws = self.proxy([])
        self.assertEqual(proxy.remote_address, ('127.0.0.1', 1234))


class EncodeOnlyTests(AheadCase):
    def test_submitted_then_pending_then_encoded(self):
        block = threading.Event()
        self.make(block=block)
        self.assertEqual(self.request('close the drawer'), {ENCODE_ONLY: 'submitted', 'table': 1})
        self.assertEqual(self.request('close the drawer'), {ENCODE_ONLY: 'pending'})
        block.set()
        self.wait_done('close the drawer')
        self.assertEqual(self.request('close the drawer'), {ENCODE_ONLY: 'encoded'})
        self.assertEqual(len(self.encoder.calls), 1)
        self.assertEqual(self.encoder.calls[0], (('close the drawer',), None, False))  # under no_grad
        self.assertEqual(self.ahead.counts, {'submitted': 1, 'pending': 1, 'encoded': 1})

    def test_cached_only_on_the_policy_device(self):
        self.make()
        self.policy._ctx_cache['close the drawer'] = (FakeTensor('x', 'cuda'), None)
        self.policy._ctx_cache['shut the door'] = (FakeTensor('x', 'cpu'), None)
        self.assertEqual(self.request('close the drawer'), {ENCODE_ONLY: 'cached'})
        self.assertEqual(self.request('shut the door')[ENCODE_ONLY], 'submitted')

    def test_history_profile_keys_by_the_fixed_length(self):
        self.make()
        self.policy.config.inference_profile = 'history'
        self.policy._ctx_cache['close the drawer'] = (FakeTensor('x', 'cuda'), None)  # the default profile's key
        self.assertEqual(self.request('close the drawer')[ENCODE_ONLY], 'submitted')
        f = self.wait_done('close the drawer', 77)
        self.assertEqual(f.result(), FakeTensor('ctx:close the drawer:77'))
        self.policy._ctx_cache[('pick up the egg', 77)] = (FakeTensor('x', 'cuda'), None)
        self.assertEqual(self.request('pick up the egg'), {ENCODE_ONLY: 'cached'})

    def test_full_table_of_unfinished_entries(self):
        block = threading.Event()
        self.make(table=1, block=block)
        self.assertEqual(self.request('a')[ENCODE_ONLY], 'submitted')
        self.assertEqual(self.request('b'), {ENCODE_ONLY: 'full'})
        self.assertEqual(list(self.ahead.table), [('a', None)])

    def test_oldest_finished_entry_is_evicted(self):
        block = threading.Event()
        self.make(cap=2, table=2, block=block, block_calls=2)
        self.request('a')
        self.request('b')
        block.set()
        self.wait_done('a')
        self.wait_done('b')
        self.assertEqual(self.request('c'), {ENCODE_ONLY: 'submitted', 'table': 2})
        self.assertEqual(list(self.ahead.table), [('b', None), ('c', None)])
        self.assertEqual(self.ahead.counts['evicted'], 1)

    def test_unsupported_unless_the_encoder_stays_on_the_cpu(self):
        for offload, te_cpu in ((False, True), (True, False), (False, False)):
            self.make(te_cpu=te_cpu)
            self.policy._offload_text_encoder = offload
            self.assertEqual(self.request('close the drawer'), {ENCODE_ONLY: 'unsupported'})
            self.assertEqual(self.ahead.table, {})
            self.assertEqual(self.encoder.calls, [])

    def test_errors_never_raise(self):
        self.make()
        for caption in (None, 5, b'close', ['close']):
            reply = self.request(caption)
            self.assertEqual(reply[ENCODE_ONLY], 'error')
            self.assertIn('not str', reply['reason'])
        with captured_log():
            reply = self.ahead.encode_only(object(), 'close the drawer')  # no `.policy`
        self.assertEqual(reply[ENCODE_ONLY], 'error')
        self.assertIn('AttributeError', reply['reason'])
        self.assertEqual(self.ahead.table, {})

    def test_failed_encode_is_dropped(self):
        """Also the case of a future already done when its callback is added (it used to deadlock on `mu`)."""
        self.make(fail=1)
        with captured_log() as log:
            self.ahead.encode_only(self.adapter, 'close the drawer')
            f = self.ahead.table.get(('close the drawer', None))
            if f is not None:
                concurrent.futures.wait([f], timeout=5)
            wait_for(lambda: not self.ahead.table)
        self.assertIn("encode failed caption='close the drawer'", log.getvalue())
        self.assertEqual(self.request('close the drawer')[ENCODE_ONLY], 'submitted')  # a new try


def wait_for(predicate, timeout=5.0):
    t0 = time.monotonic()
    while not predicate():
        if time.monotonic() - t0 > timeout:
            raise AssertionError('condition not reached')
        time.sleep(0.005)


class TextContextsTests(AheadCase):
    def test_ahead_result_equals_the_in_call_result(self):
        for profile, fixed_length in (('default', None), ('history', 77)):
            self.make()
            self.policy.config.inference_profile = profile
            self.request('close the drawer')
            self.wait_done('close the drawer', fixed_length)
            with captured_log() as log:
                got = self.ahead.text_contexts(self.encoder, ['close the drawer'], 'cuda', fixed_length=fixed_length)
            want = self.original(FakeEncoder(self.torch), ['close the drawer'], 'cuda', fixed_length=fixed_length)
            self.assertEqual(got, want)
            self.assertEqual(got, [FakeTensor(f'ctx:close the drawer:{fixed_length}', 'cuda', 'bfloat16')])
            self.assertEqual(len(self.encoder.calls), 1)  # the ahead encode only
            self.assertEqual(self.encoder.calls[0][:2], (('close the drawer',), fixed_length))
            self.assertIn("used caption='close the drawer'", log.getvalue())
            self.assertEqual(self.ahead.table, {})  # used once
            self.assertEqual(self.ahead.counts['used'], 1)

    def test_miss_and_other_fixed_length_go_to_the_original(self):
        self.make()
        self.request('close the drawer')
        self.wait_done('close the drawer')
        got = self.ahead.text_contexts(self.encoder, ['shut the door'], 'cuda')
        self.assertEqual(got, [FakeTensor('ctx:shut the door:None', 'cuda', 'bfloat16')])
        got = self.ahead.text_contexts(self.encoder, ['close the drawer'], 'cuda', fixed_length=77)
        self.assertEqual(got, [FakeTensor('ctx:close the drawer:77', 'cuda', 'bfloat16')])
        self.assertEqual(len(self.encoder.calls), 3)
        self.assertIn(('close the drawer', None), self.ahead.table)  # still there for its own call

    def test_multi_caption_call_goes_to_the_original_and_drops_nothing_it_did_not_use(self):
        self.make()
        self.request('a')
        self.wait_done('a')
        got = self.ahead.text_contexts(self.encoder, ['a', 'b'], 'cuda')
        self.assertEqual(got, self.original(FakeEncoder(self.torch), ['a', 'b'], 'cuda'))
        self.assertEqual(self.encoder.calls[-1][0], ('a', 'b'))  # one batch, as without the hook

    def test_failed_entry_falls_back(self):
        self.make()
        f = concurrent.futures.Future()
        f.set_exception(RuntimeError('boom'))
        self.ahead.table[('close the drawer', None)] = f
        with captured_log() as log:
            got = self.ahead.text_contexts(self.encoder, ['close the drawer'], 'cuda')
        self.assertEqual(got, [FakeTensor('ctx:close the drawer:None', 'cuda', 'bfloat16')])
        self.assertIn('fallback', log.getvalue())
        self.assertIn('RuntimeError: boom', log.getvalue())
        self.assertEqual(self.ahead.counts['fallback'], 1)
        self.assertEqual(self.ahead.table, {})

    def test_late_entry_falls_back_after_the_wait(self):
        block = threading.Event()
        self.make(cap=2, wait_sec=0.05, block=block)
        self.request('close the drawer')
        wait_for(lambda: self.encoder.running == 1)
        t0 = time.monotonic()
        with captured_log() as log:
            got = self.ahead.text_contexts(self.encoder, ['close the drawer'], 'cuda')
        self.assertLess(time.monotonic() - t0, 2.0)
        self.assertEqual(got, [FakeTensor('ctx:close the drawer:None', 'cuda', 'bfloat16')])
        self.assertIn('reason=TimeoutError', log.getvalue())
        self.assertEqual(self.ahead.counts['fallback'], 1)

    def test_queued_entry_is_cancelled_and_encoded_in_the_call(self):
        block = threading.Event()
        self.make(cap=1, block=block)
        self.request('a')  # runs, blocked
        wait_for(lambda: self.encoder.running == 1)
        self.request('b')  # queued behind it
        out = {}

        def call():
            with captured_log() as log:
                out['got'] = self.ahead.text_contexts(self.encoder, ['b'], 'cuda')
            out['log'] = log.getvalue()

        t = threading.Thread(target=call)
        t.start()
        wait_for(lambda: ('b', None) not in self.ahead.table)  # cancelled; the call now waits for the gate
        block.set()
        t.join(5)
        self.assertEqual(out['got'], [FakeTensor('ctx:b:None', 'cuda', 'bfloat16')])
        self.assertIn('reason=queued', out['log'])
        self.assertEqual([c[0] for c in self.encoder.calls], [('a',), ('b',)])  # b encoded once, in the call
        self.assertLessEqual(self.encoder.max_running, 1)  # the gate is shared

    def test_in_call_failure_is_retried_once(self):
        self.make(fail=1)
        with captured_log() as log:
            got = self.ahead.text_contexts(self.encoder, ['x'], 'cuda')
        self.assertEqual(got, [FakeTensor('ctx:x:None', 'cuda', 'bfloat16')])
        self.assertIn('retrying once', log.getvalue())
        self.make(fail=2)
        with captured_log(), self.assertRaises(RuntimeError):
            self.ahead.text_contexts(self.encoder, ['x'], 'cuda')

    def test_parallel_encodes_stay_within_the_cap(self):
        block = threading.Event()
        self.make(cap=2, table=8, block=block, block_calls=4)
        for c in 'abcd':
            self.request(c)
        wait_for(lambda: self.encoder.running == 2)
        time.sleep(0.05)
        self.assertEqual(self.encoder.max_running, 2)
        block.set()
        for c in 'abcd':
            self.wait_done(c)
        self.assertEqual(self.encoder.max_running, 2)


class FakeClient:
    def __init__(self, reply=None, error=None, block=None):
        self.reply, self.error, self.block = reply, error, block
        self.sent = []
        self.closed = False

    def infer(self, obs):
        self.sent.append(obs)
        if self.block is not None:
            self.block.wait(5)
        if self.error is not None:
            raise self.error
        return self.reply

    def close(self):
        self.closed = True


class ClientTests(unittest.TestCase):
    def ahead(self, factory, **kw):
        ahead = flux_client.EncodeAhead(9000, client_factory=factory, **kw)
        self.addCleanup(ahead.shutdown, wait=True)
        return ahead

    def test_reply_is_recorded_and_the_client_closed(self):
        client = FakeClient({ENCODE_ONLY: 'submitted', 'table': 1})
        ahead = self.ahead(lambda: client)
        self.assertEqual(ahead.submit('s1', 'close the drawer').result(5), {ENCODE_ONLY: 'submitted', 'table': 1})
        self.assertEqual(client.sent, [{ENCODE_ONLY: 'close the drawer'}])
        self.assertTrue(client.closed)
        self.assertEqual(ahead.replies, [('s1', 'close the drawer', 'submitted')])

    def test_failures_never_raise(self):
        cases = [(lambda: FakeClient(error=RuntimeError('down')), 'failed (RuntimeError: down)'),
                 (lambda: FakeClient(error=flux_client.FluxCallTimeout('late')), 'failed (FluxCallTimeout: late)'),
                 (lambda: FakeClient('Traceback ...'), None),
                 (mock.Mock(side_effect=OSError('refused')), 'failed (OSError: refused)')]
        for factory, status in cases:
            ahead = self.ahead(factory)
            reply = ahead.submit('s', 'c').result(5)
            self.assertEqual(reply, None if status else 'Traceback ...')
            ahead.shutdown(wait=True)
            self.assertEqual(ahead.replies, [('s', 'c', status)])

    def test_submit_does_not_block(self):
        block = threading.Event()
        self.addCleanup(block.set)
        ahead = self.ahead(lambda: FakeClient({ENCODE_ONLY: 'submitted'}, block=block))
        t0 = time.monotonic()
        f = ahead.submit('s', 'c')
        self.assertLess(time.monotonic() - t0, 0.5)
        self.assertFalse(f.done())
        block.set()
        f.result(5)

    def test_after_shutdown_submit_returns_none(self):
        ahead = self.ahead(lambda: FakeClient({}))
        ahead.shutdown(wait=True)
        with self.assertLogs(flux_client.logger, 'ERROR') as logs:
            self.assertIsNone(ahead.submit('s', 'c'))
        self.assertIn('not submitted', logs.output[0])

    def test_timeout_must_be_positive_and_default_client(self):
        for timeout in (0, -1):
            with self.assertRaises(ValueError):
                flux_client.EncodeAhead(9000, timeout)
        ahead = flux_client.EncodeAhead(9123)
        self.addCleanup(ahead.shutdown)
        client = ahead._client_factory()
        self.assertIsInstance(client, flux_client.BoundedRoboarenaClient)
        self.assertEqual(client.call_timeout, flux_client.ENCODE_AHEAD_TIMEOUT_SEC)


class FakeAhead:
    def __init__(self):
        self.submits = []

    def submit(self, session_id, caption):
        self.submits.append((session_id, caption))


class PrepareTests(unittest.TestCase):
    def make(self, ahead=None):
        models = {router.MOLMOBOT: FakeModel('molmobot'), router.FLUX3: FakeModel('flux3')}
        return router.RouterModel(models, route_rule='suite_flux', encode_ahead=ahead)

    def test_only_new_flux_sessions_are_sent_once(self):
        ahead = FakeAhead()
        model = self.make(ahead)
        model.prepare('pick', raw_obs('pick up the mug'))
        model.prepare('close', raw_obs('close the drawer'))
        model.prepare('close', raw_obs('close the drawer'))
        model.prepare('rl', suite_obs(ROBOLAB_HW, 1, RL_DESC, 'pick up the mug'))
        self.assertEqual(ahead.submits, [('close', 'close the drawer'), ('rl', 'pick up the mug')])

    def test_routed_session_is_not_sent_and_end_session_clears(self):
        ahead = FakeAhead()
        model = self.make(ahead)
        model(raw_obs('close the drawer'), session_id='s')
        model.prepare('s', raw_obs('close the drawer'))
        self.assertEqual(ahead.submits, [])
        model.end_session('s')
        model.prepare('t', raw_obs('close the drawer'))
        model.end_session('t')
        model.prepare('t', raw_obs('close the drawer'))
        self.assertEqual(ahead.submits, [('t', 'close the drawer')] * 2)

    def test_no_op_without_ahead_or_request(self):
        self.make(None).prepare('s', raw_obs('close the drawer'))
        ahead = FakeAhead()
        model = self.make(ahead)
        for obs in (None, 'close the drawer', []):
            model.prepare('s', obs)
        self.assertEqual(ahead.submits, [])

    def test_lock_priority_and_routes_unchanged(self):
        with_ahead, without = self.make(FakeAhead()), self.make()
        requests = [raw_obs('pick up the mug'), raw_obs('close the drawer'),
                    suite_obs(ROBOLAB_HW, 1, RL_DESC, 'pick up the mug'), None]
        for i, obs in enumerate(requests):
            with_ahead.prepare(f's{i}', obs)
            self.assertEqual(with_ahead.lock_priority(f's{i}', obs), without.lock_priority(f's{i}', obs))
            if obs is not None:
                self.assertEqual(with_ahead(obs, session_id=f's{i}'), without(obs, session_id=f's{i}'))
        self.assertEqual(with_ahead._routes, without._routes)


class PrepModel(GateModel):
    def __init__(self, fail=False):
        super().__init__()
        self.prepared = []
        self.fail = fail

    def prepare(self, session_id, raw_obs):
        self.prepared.append((raw_obs.get('task'), list(self.started)))
        if self.fail:
            raise RuntimeError('prepare failed')


class GpuLockPrepareTests(unittest.TestCase):
    def make_server(self, model):
        server = PriorityPolicyServer(lambda: model, PolicyDeployment(ChunkedSchedule(15.0, None), None),
                                      promote_after_sec=None)
        server._model = model
        return server

    async def open_session(self, server, name):
        conn = FakeConnection(name)
        task = asyncio.create_task(server._serve_session(conn))
        await wait_until(lambda: conn.sent)
        self.assertEqual(conn.sent[0][pprotocol.STATUS], pprotocol.ServerStatus.READY)
        return conn, task

    def scenario(self, fail):
        async def main():
            model = PrepModel(fail)
            server = self.make_server(model)
            busy, t0 = await self.open_session(server, 'busy')
            flux, t1 = await self.open_session(server, 'flux')
            busy.observe('mb_busy')
            await wait_until(lambda: model.started == ['mb_busy'])
            flux.observe('flux_1')
            await wait_until(lambda: len(server._infer_lock._waiters) == 1)
            await settle(5)
            prepared = list(model.prepared)
            for _ in range(2):
                model.gate.release()
            for conn in (busy, flux):
                await wait_until(lambda c=conn: c.results())
            results = [conn.results()[0] for conn in (busy, flux)]
            for conn in (busy, flux):
                conn.end()
            await asyncio.gather(t0, t1)
            return model, prepared, results
        return run(main())

    def test_prepare_runs_before_the_call_waits_for_the_lock(self):
        model, prepared, results = self.scenario(fail=False)
        # flux_1 was prepared while mb_busy held the lock (only mb_busy had started)
        self.assertEqual(prepared, [('mb_busy', []), ('flux_1', ['mb_busy'])])
        self.assertEqual(model.started, ['mb_busy', 'flux_1'])
        self.assertTrue(all(pprotocol.RESULT in r for r in results))

    def test_failing_prepare_does_not_fail_the_call(self):
        with self.assertLogs('roboperst.molmobot.gpulock', 'ERROR') as logs:
            model, prepared, results = self.scenario(fail=True)
        self.assertEqual(len(prepared), 2)
        self.assertTrue(all(pprotocol.RESULT in r for r in results))
        self.assertIn('prepare failed for session', logs.output[0])


class FactoryTests(unittest.TestCase):
    """`router_model` with the loaders patched, and `start_flux_backend`'s command."""

    def build(self, **kw):
        bot, flux = FakeModel('molmobot'), FakeModel('flux3')
        starts = []
        with mock.patch.object(router, '_load_molmobot', side_effect=lambda *a: bot), \
                mock.patch.object(router, 'start_flux_backend',
                                  side_effect=lambda *a, **k: starts.append((a, k)) or ('proc',)), \
                mock.patch.object(router, 'finish_flux_backend', side_effect=lambda *a: flux), \
                mock.patch.object(router, 'close_flux_backend'):
            model = router.router_model.override(route_rule='close_next_to_flux', **kw).instantiate()
        ahead = model._encode_ahead
        if ahead is not None:
            self.addCleanup(ahead.shutdown)
        return model, starts

    def test_off_by_default_is_the_old_call(self):
        model, starts = self.build()
        self.assertEqual(len(starts), 1)
        self.assertEqual(len(starts[0][0]), 5)
        self.assertEqual(starts[0][1], {})
        self.assertIsNone(model._encode_ahead)

    def test_on_passes_the_cap_and_builds_the_client(self):
        model, starts = self.build(flux_encode_ahead=2, flux_encode_ahead_timeout=3.0)
        self.assertEqual(starts[0][1], {'encode_ahead': 2})
        self.assertEqual(starts[0][0][4], 9000)
        self.assertIsInstance(model._encode_ahead, flux_client.EncodeAhead)
        self.assertEqual((model._encode_ahead.port, model._encode_ahead.timeout), (9000, 3.0))

    def test_bad_values(self):
        for kw in ({'flux_encode_ahead': -1}, {'flux_encode_ahead': 1, 'flux_encode_ahead_timeout': 0}):
            with self.assertRaises(ValueError):
                self.build(**kw)

    def test_command_through_the_launcher(self):
        from positronic.vendors.flux3_action.server import BACKEND_SCRIPT

        for n in (0, 4):
            with mock.patch('subprocess.Popen') as popen:
                router.start_flux_backend(sys.executable, 'ckpt', 'rev', 'sub', 9001, encode_ahead=n)
            command = popen.call_args.args[0]
            old = [sys.executable, '-P', str(BACKEND_SCRIPT), '--checkpoint', 'ckpt', '--port', '9001',
                   '--revision', 'rev', '--subfolder', 'sub']
            if n == 0:
                self.assertEqual(command, old)
            else:
                self.assertEqual(command, [sys.executable, '-P', router.FLUX_BACKEND_LAUNCHER, '--encode-ahead', '4',
                                           '--backend-script', str(BACKEND_SCRIPT), '--', *old[3:]])


# -- end to end --------------------------------------------------------------------------------------------------
FAKE_TORCH = '''\
import contextlib

bfloat16 = "bfloat16"


@contextlib.contextmanager
def no_grad():
    yield


class Tensor:
    shape = (1, 7, 4)

    def __init__(self, value, device="cpu", dtype="float32"):
        self.value, self.device, self.dtype = value, device, dtype

    def clone(self):
        return Tensor(self.value, self.device, self.dtype)

    def to(self, device=None, dtype=None):
        return Tensor(self.value, self.device if device is None else device, self.dtype if dtype is None else dtype)
'''

FAKE_POLICY = '''\
import os
import threading
import time
import types

import torch

_TE_CPU = os.environ.get("FLUX3_TE_CPU") == "1"

from .models.text_encoder import text_contexts


class Encoder:
    def __init__(self):
        self.calls = []
        self.threads = []

    def forward_bucketed_batch(self, captions, fixed_length=None):
        self.calls.append(list(captions))
        self.threads.append(threading.current_thread().name)
        time.sleep(0.2)
        return [torch.Tensor(f"ctx:{c}") for c in captions]


class FakePolicy:
    def __init__(self):
        self._offload_text_encoder = True
        self.config = types.SimpleNamespace(inference_profile="default", text_fixed_length=77)
        self._ctx_cache = {}
        self.device = "cuda"
        self.text_encoder = Encoder()

    def _context(self, caption):
        hit = self._ctx_cache.get(caption)
        if hit is None or hit[0].device != self.device:
            ctx = text_contexts(self.text_encoder, [caption], self.device)[0]
            hit = self._ctx_cache[caption] = (ctx, None)
        return hit[0]
'''

FAKE_ROBOLAB_HEAD = '''\
from __future__ import annotations

import asyncio
import json
import time
import traceback
from typing import Any

from . import protocol

INTERNAL_ERROR = 1011


class RoboLabPolicy:
    def __init__(self, policy):
        self.policy = policy

    def infer(self, obs):
        ctx = self.policy._context(str(obs.get("prompt", "") or ""))
        enc = self.policy.text_encoder
        return {"ctx": ctx.value, "device": ctx.device, "dtype": ctx.dtype, "encodes": len(enc.calls),
                "threads": list(enc.threads)}


'''

FAKE_BACKEND = '''\
import argparse
import asyncio

from flux_action import policy
from flux_action.serving import robolab


def main(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint")
    p.add_argument("--port", type=int)
    a = p.parse_args(argv)
    adapter = robolab.RoboLabPolicy(policy.FakePolicy())
    asyncio.run(robolab.serve_async(adapter, host="127.0.0.1", port=a.port, metadata={"fake": a.checkpoint}))
'''

DRIVER = '''\
import importlib.util
import json
import sys

spec = importlib.util.spec_from_file_location("flux_backend", sys.argv[1])
fb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fb)
pins = json.loads(sys.argv[2])
if pins:
    fb.PINS = pins
fb.main(sys.argv[3:])
'''


def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


class EndToEndTests(unittest.TestCase):
    """The launcher in its own interpreter, a fake BFL package, positronic's client over a real websocket."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        refs = ref_files()
        pkg = self.root / 'pkg'
        files = {
            'torch/__init__.py': FAKE_TORCH,
            'flux_action/__init__.py': '',
            'flux_action/models/__init__.py': '',
            'flux_action/models/text_encoder.py':
                (extract(refs['text_encoder'], 'text_contexts') if refs else TEXT_CONTEXTS_SRC).replace(
                    '\n\n\n', '\n\nimport torch\n\n\n', 1) if refs else 'import torch\n\n\n' + TEXT_CONTEXTS_SRC,
            'flux_action/serving/__init__.py': '',
            'flux_action/serving/protocol.py': Path(refs['protocol']).read_text() if refs else PROTOCOL_SRC,
            'flux_action/serving/robolab.py':
                FAKE_ROBOLAB_HEAD + (extract(refs['robolab'], '_handle', 'serve_async').split('\n', 1)[1] if refs
                                     else HANDLE_SRC) + '\n',
            'flux_action/policy.py': FAKE_POLICY,
            'backend.py': FAKE_BACKEND,
        }
        for rel, text in files.items():
            path = pkg / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        (self.root / 'driver.py').write_text(DRIVER)
        self.backend = str(pkg / 'backend.py')
        self.pins = {'backend': fb.sha256_file(self.backend),
                     'robolab': fb.sha256_file(pkg / 'flux_action/serving/robolab.py'),
                     'protocol': fb.sha256_file(pkg / 'flux_action/serving/protocol.py'),
                     'policy': fb.sha256_file(pkg / 'flux_action/policy.py'),
                     'text_encoder': fb.sha256_file(pkg / 'flux_action/models/text_encoder.py')}
        self.pkg = pkg

    def start(self, pins):
        port = free_port()
        log_path = self.root / f'backend-{port}.log'
        env = {**os.environ, 'PYTHONPATH': str(self.pkg), 'FLUX3_TE_CPU': '1'}
        with open(log_path, 'w') as log:
            proc = subprocess.Popen([sys.executable, str(self.root / 'driver.py'), fb.__file__, json.dumps(pins),
                                     '--encode-ahead', '2', '--backend-script', self.backend, '--',
                                     '--checkpoint', 'fake-ckpt', '--port', str(port)],
                                    stdout=subprocess.DEVNULL, stderr=log, env=env, cwd=self.root)

        def stop():
            proc.terminate()
            try:
                proc.wait(5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(5)

        self.addCleanup(stop)
        t0 = time.monotonic()
        while True:
            try:
                socket.create_connection(('127.0.0.1', port), timeout=0.5).close()
                break
            except OSError:
                if proc.poll() is not None or time.monotonic() - t0 > 30:
                    raise AssertionError(f'backend did not start:\n{log_path.read_text()}')
                time.sleep(0.05)
        return port, log_path

    def encode_only(self, port, caption):
        ahead = flux_client.EncodeAhead(port, timeout=10)
        try:
            ahead.submit('s', caption).result(15)
            return ahead.replies[0][2]
        finally:
            ahead.shutdown(wait=True)

    def test_encode_ahead_through_the_launcher(self):
        port, log_path = self.start(self.pins)
        self.assertEqual(self.encode_only(port, 'close the drawer'), 'submitted')
        t0 = time.monotonic()
        while self.encode_only(port, 'close the drawer') != 'encoded':
            self.assertLess(time.monotonic() - t0, 10)
            time.sleep(0.05)
        client = flux_client.BoundedRoboarenaClient(port=port, call_timeout=10)
        try:
            first = client.infer({'prompt': 'close the drawer'})
            self.assertEqual(self.encode_only(port, 'close the drawer'), 'cached')
            second = client.infer({'prompt': 'pick up the egg'})
        finally:
            client.close()
        self.assertEqual((first['ctx'], first['device'], first['dtype']), ('ctx:close the drawer', 'cuda', 'bfloat16'))
        self.assertEqual(first['encodes'], 1)
        self.assertTrue(first['threads'][0].startswith('encode-ahead'))
        self.assertEqual((second['ctx'], second['encodes']), ('ctx:pick up the egg', 2))
        self.assertFalse(second['threads'][1].startswith('encode-ahead'))  # encoded in the call
        log = log_path.read_text()
        self.assertIn('encode-ahead: installed: cap=2 table=16 wait=10s', log)
        self.assertEqual(log.count("used caption='close the drawer'"), 1)
        self.assertNotIn('fallback', log)
        self.assertNotIn('WARNING', log)

    def test_pin_mismatch_runs_the_backend_unhooked(self):
        port, log_path = self.start({})  # the real pins: the fake files do not match
        self.assertIsNone(self.encode_only(port, 'close the drawer'))  # BFL's loop answered it as an inference
        client = flux_client.BoundedRoboarenaClient(port=port, call_timeout=10)
        try:
            out = client.infer({'prompt': 'close the drawer'})
        finally:
            client.close()
        self.assertEqual(out['ctx'], 'ctx:close the drawer')
        log = log_path.read_text()
        self.assertIn('WARNING pins do not match, no hook installed', log)
        self.assertNotIn('installed: cap', log)


if __name__ == '__main__':
    unittest.main()
