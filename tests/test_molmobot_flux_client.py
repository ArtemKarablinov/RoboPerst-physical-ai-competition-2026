"""The router's FLUX client when BFL's backend misbehaves: a closed connection, a hung call, a dead process.

The backend is `flux_stand_in.py`, started by the router's own `start_flux_backend` / `finish_flux_backend` through
an interpreter wrapper, as positronic's FLUX tests do. The model is the stage's `BoundedFlux3ActionModel`
(`roboperst.molmobot.flux_client`, stage-2 latency fix 2c): positronic's `Flux3ActionModel` whose client is
positronic's `RoboarenaClient` until `set_call_timeout`, as during the warm-up.

What these tests pin down (positronic `offboard/roboarena.py`, identical in the image's base):
- a failed or timed-out FLUX call raises, closes the client's connection, and the next call dials a new one and gets
  its own answer, not the late answer of the call that gave up;
- without a call timeout the read waits `INFER_TIMEOUT_S` (120 s) and a reconnect up to `HANDSHAKE_TIMEOUT_S` (60 s)
  for the dial and again for the announcement. The server runs one model call at a time across all sessions, so
  such a FLUX call that hangs would stall every session for that long;
- with the stage's call timeout (12 s after the warm-up; shorter here) a hung call raises within the bound, a
  reconnect to a backend whose loop is blocked (BFL's server runs the inference on its asyncio loop) raises within
  the bound too, and through the server only the FLUX session's call fails while a queued MolmoBot call is served;
- nothing restarts a dead backend: after it exits, every FLUX call fails at once, while MolmoBot sessions are served.
"""

import json
import os
import socket
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import asyncio
import hashlib

import numpy as np
from positronic.offboard import roboarena
from positronic.vendors.flux3_action import server as flux_server
from positronic.vendors.flux3_action.server import _warm_observation
from positronic_model_server import protocol

from roboperst import molmobot as mb
from roboperst.molmobot import flux_client, router
from test_molmobot_gpulock import ServerTests, wait_until
from test_molmobot_router import FakeModel

STAND_IN = Path(__file__).with_name('flux_stand_in.py')
LOG = 'backend.jsonl'


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        return probe.getsockname()[1]


def _flux_obs(task: str) -> dict:
    obs = _warm_observation()
    obs['prompt'] = task
    obs[mb.TASK] = task
    return obs


def _request_number(answer) -> int:
    """The request number the stand-in encoded in its chunk (`CHUNK + n`, whose first value is `n`)."""
    return int(round(float(np.asarray(answer[0]['action'])[0])))


class FluxBackend:
    """The stand-in started and warmed by the router's own functions, with a misbehaviour `plan`."""

    def __init__(self, plan: str):
        self.dir = Path(tempfile.mkdtemp(prefix='flux-stand-in-'))
        wrapper = self.dir / 'python'
        wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{STAND_IN}" "{self.dir / LOG}" "{plan}" "$@"\n')
        wrapper.chmod(0o755)
        started = router.start_flux_backend(str(wrapper), 'repo/flux', 'rev', 'variants/sd-fp8r', _free_port())
        self.process = started[0]
        try:
            self.model = router.finish_flux_backend(*started)
        except BaseException:
            router.close_flux_backend(started)
            raise
        self.route = router.FluxRoute(self.model)
        self.base = self._count()  # the ready probe's connection and the warm-up's

    def log(self) -> list[dict]:
        return [json.loads(line) for line in (self.dir / LOG).read_text().splitlines()]

    def requests(self) -> list[dict]:
        return [e for e in self.log() if 'request' in e]

    def _count(self) -> int:
        return sum('connection' in e for e in self.log())

    def connections(self) -> int:
        """Connections opened after start-up."""
        return self._count() - self.base

    def close(self) -> None:
        router.close_flux_backend(self.model)


class _RawTaskRouter:
    """The router behind a server with no codec: builds the combined observation from the request's `task`."""

    def __init__(self, router_model: router.RouterModel):
        self.router = router_model

    def __call__(self, obs, *, session_id):
        return self.router(_flux_obs(obs['task']), session_id=session_id)

    def lock_priority(self, session_id, raw_obs):
        return self.router.lock_priority(session_id, raw_obs)  # the request's `task` is the evaluator's key

    def end_session(self, session_id):
        self.router.end_session(session_id)

    def meta(self):
        return {'type': 'raw-task-router'}

    def close(self):
        pass


class FluxClientTests(unittest.TestCase):
    def start(self, plan: str = '') -> FluxBackend:
        backend = FluxBackend(plan)
        self.addCleanup(backend.close)
        return backend

    def test_serves_and_keeps_one_connection(self):
        b = self.start()
        for n in (1, 2, 3):
            out = b.route(_flux_obs('close the drawer'), session_id='s')
            self.assertEqual(len(out), 32)
            self.assertEqual(_request_number(out), n)
        self.assertEqual(b.connections(), 0)  # the warm-up's connection is reused

    def test_closed_connection_raises_once_then_reconnects(self):
        b = self.start('serve,close')
        with self.assertRaises(Exception):
            b.route(_flux_obs('close the drawer'), session_id='s')
        out = b.route(_flux_obs('close the drawer'), session_id='s')
        self.assertEqual(_request_number(out), 2)
        self.assertEqual(b.connections(), 1)

    def test_hung_call_times_out_then_next_call_gets_its_own_answer(self):
        b = self.start('serve,hang')
        with mock.patch.object(roboarena, 'INFER_TIMEOUT_S', 0.5):
            t0 = time.monotonic()
            with self.assertRaises(Exception):
                b.route(_flux_obs('close the drawer'), session_id='s')
            self.assertLess(time.monotonic() - t0, 2.5)
            out = b.route(_flux_obs('close the drawer'), session_id='s')
        self.assertEqual(_request_number(out), 2)  # not request 1's late answer
        self.assertEqual(b.connections(), 1)

    def test_positronic_waits_and_the_unbounded_warm_up_client(self):
        # Without the stage's call timeout (the warm-up) a hung FLUX call can hold the one GPU lock this long.
        self.assertEqual(roboarena.INFER_TIMEOUT_S, 120.0)
        self.assertEqual(roboarena.HANDSHAKE_TIMEOUT_S, 60.0)
        b = self.start()
        self.assertIsInstance(b.model, flux_client.BoundedFlux3ActionModel)
        self.assertIsNone(b.model.call_timeout)

    def test_bounded_hung_call_times_out_then_next_call_gets_its_own_answer(self):
        b = self.start('serve,hang')
        b.model.set_call_timeout(0.5)
        t0 = time.monotonic()
        with self.assertRaises(flux_client.FluxCallTimeout):
            b.route(_flux_obs('close the drawer'), session_id='s')
        self.assertLess(time.monotonic() - t0, 2.0)
        out = b.route(_flux_obs('close the drawer'), session_id='s')
        self.assertEqual(_request_number(out), 2)  # not request 1's late answer
        self.assertEqual(b.connections(), 1)

    def test_bounded_reconnect_to_a_blocked_backend_fails_within_the_bound(self):
        # The hung call blocks the backend's announcements (as BFL's loop); the next call's reconnect must not wait
        # positronic's 60 s for it, and once the backend is free FLUX serves again.
        b = self.start('serve,block')
        b.model.set_call_timeout(0.5)
        with self.assertRaises(flux_client.FluxCallTimeout):
            b.route(_flux_obs('close the drawer'), session_id='s')
        t0 = time.monotonic()
        with self.assertRaises(flux_client.FluxCallTimeout):
            b.route(_flux_obs('close the drawer'), session_id='s')
        self.assertLess(time.monotonic() - t0, 2.0)
        deadline = time.monotonic() + 15
        while True:
            try:
                out = b.route(_flux_obs('close the drawer'), session_id='s')
                break
            except flux_client.FluxCallTimeout:
                self.assertLess(time.monotonic(), deadline)
        self.assertEqual(_request_number(out), 2)
        self.assertEqual([r['action'] for r in b.requests()], ['serve', 'block', 'serve'])

    def test_call_timeout_must_be_positive(self):
        b = self.start()
        for bad in (0, -1.0):
            with self.assertRaises(ValueError):
                b.model.set_call_timeout(bad)
        b.model.set_call_timeout(None)
        self.assertIsNone(b.model.call_timeout)

    def test_hung_flux_call_fails_that_session_only(self):
        # Through the stage's priority server: a FLUX call hangs while a MolmoBot call waits for the GPU lock.
        b = self.start('serve,hang')
        b.model.set_call_timeout(0.5)
        bot = FakeModel(router.MOLMOBOT)
        model = _RawTaskRouter(router.RouterModel({router.MOLMOBOT: bot, router.FLUX3: b.route},
                                                  route_rule='suite_flux'))
        self.assertEqual(model.lock_priority('x', {'task': 'close the drawer'}), 1)
        self.assertEqual(model.lock_priority('x', {'task': 'pick up the mug'}), 0)
        harness = ServerTests()

        async def main():
            server = harness.make_server(model)
            flux, t_flux = await harness.open_session(server, 'flux')
            bot_conn, t_bot = await harness.open_session(server, 'bot')
            t0 = time.monotonic()
            flux.observe('close the drawer')
            await wait_until(lambda: server._infer_lock.locked())
            bot_conn.observe('pick up the mug')
            await wait_until(lambda: bot_conn.results(), timeout=5)
            t_bot_answer = time.monotonic() - t0
            await wait_until(lambda: flux.results(), timeout=5)
            self.assertIn(protocol.ERROR, flux.results()[0])
            self.assertIn('FLUX call', flux.results()[0][protocol.ERROR])
            self.assertEqual(bot_conn.results()[0][protocol.RESULT], [{'model': router.MOLMOBOT}])
            self.assertLess(t_bot_answer, 2.0)  # the 0.5 s bound, not the 3 s hang or positronic's 120 s
            flux.observe('close the drawer')  # the FLUX session's next call is served on a new connection
            await wait_until(lambda: len(flux.results()) == 2, timeout=5)
            self.assertIn(protocol.RESULT, flux.results()[1])
            self.assertFalse(server._infer_lock.locked())
            flux.end()
            bot_conn.end()
            await asyncio.gather(t_flux, t_bot)

        with self.assertLogs(flux_client.__name__.rsplit('.', 1)[0], 'ERROR'):  # the server logs the failed call
            asyncio.run(asyncio.wait_for(main(), 20))
        self.assertEqual(bot.calls, [(mock.ANY, 'pick up the mug')])
        self.assertEqual(model.router.calls[router.FLUX3], 2)

    def test_copied_from_these_positronic_modules(self):
        for module, digest in ((roboarena, flux_client.ROBOARENA_SHA256),
                               (flux_server, flux_client.FLUX3_SERVER_SHA256)):
            self.assertEqual(hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest(), digest,
                             f'{module.__name__} changed: recheck roboperst.molmobot.flux_client')
        self.assertEqual(router.FLUX_CALL_TIMEOUT_SEC, flux_client.FLUX_CALL_TIMEOUT_SEC)

    def test_dead_backend_fails_flux_fast_and_molmobot_still_serves(self):
        b = self.start('serve,exit')
        bot = FakeModel(router.MOLMOBOT)
        model = router.RouterModel({router.MOLMOBOT: bot, router.FLUX3: b.route}, route_rule='suite_flux')
        with self.assertRaises(Exception):
            model(_flux_obs('close the drawer'), session_id='flux-1')
        b.process.wait(timeout=10)
        self.assertEqual(b.process.returncode, 3)
        for i in range(3):
            t0 = time.monotonic()
            with self.assertRaises(Exception):
                model(_flux_obs('close the drawer'), session_id='flux-1')
            self.assertLess(time.monotonic() - t0, 5.0)  # refused at once, no 60 s handshake wait
            self.assertEqual(model(_flux_obs('pick up the mug'), session_id=f'bot-{i}'), [{'model': router.MOLMOBOT}])
        self.assertEqual(len(bot.calls), 3)
        self.assertEqual(model.calls[router.FLUX3], 4)  # every FLUX attempt is counted, failed or not

    def test_close_after_backend_died(self):
        b = self.start('serve,exit')
        with self.assertRaises(Exception):
            b.route(_flux_obs('close the drawer'), session_id='s')
        b.process.wait(timeout=10)
        router.close_flux_backend(b.model)  # no raise on a dead process
        self.assertIsNotNone(b.process.poll())


if __name__ == '__main__':
    os.environ.setdefault('PYTHONUNBUFFERED', '1')
    unittest.main()
