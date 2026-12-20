"""Stage-2 fix 2b: one GPU call at a time, MolmoBot first (`roboperst.molmobot.gpulock`)."""

import asyncio
import hashlib
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from positronic import keys
from positronic.offboard import server as pserver
from positronic.offboard.spec import PolicyDeployment
from positronic.policy.processors import ChunkedSchedule
from positronic_model_server import protocol
from positronic_wire import wire

from roboperst.molmobot import gpulock, router
from roboperst.molmobot.gpulock import CURRENT_CALL, PriorityInferLock, PriorityPolicyServer
from test_molmobot_router import FakeModel, raw_obs
from test_molmobot_suite import RL_DESC, ROBOLAB_HW, obs as suite_obs


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def run(coro):
    return asyncio.run(asyncio.wait_for(coro, 10))


async def settle(n=5):
    for _ in range(n):
        await asyncio.sleep(0)


class LockOrderTests(unittest.TestCase):
    """The lock alone: priorities come from `CURRENT_CALL` = (label, priority) in these tests."""

    def make(self, promote=5.0):
        clock = FakeClock()
        lock = PriorityInferLock(lambda label, prio: prio, promote, clock)
        lock.grants = []
        return lock, clock

    async def waiter(self, lock, label, prio, order, hold=None):
        CURRENT_CALL.set((label, prio))
        await lock.acquire()
        order.append(label)
        try:
            if hold is not None:
                await hold.wait()
        finally:
            lock.release()

    def test_one_priority_is_fifo(self):
        async def main():
            lock, _ = self.make()
            order = []
            CURRENT_CALL.set(('holder', 0))
            await lock.acquire()
            tasks = [asyncio.create_task(self.waiter(lock, f's{i}', 1, order)) for i in range(5)]
            await settle()
            lock.release()
            await asyncio.gather(*tasks)
            self.assertEqual(order, ['s0', 's1', 's2', 's3', 's4'])
            self.assertFalse(lock.locked())
        run(main())

    def test_molmobot_goes_before_earlier_flux(self):
        async def main():
            lock, _ = self.make()
            order = []
            CURRENT_CALL.set(('holder', 0))
            await lock.acquire()
            tasks = [asyncio.create_task(self.waiter(lock, 'flux_a', 1, order))]
            await settle()
            tasks.append(asyncio.create_task(self.waiter(lock, 'flux_b', 1, order)))
            await settle()
            tasks.append(asyncio.create_task(self.waiter(lock, 'mb_a', 0, order)))
            await settle()
            tasks.append(asyncio.create_task(self.waiter(lock, 'mb_b', 0, order)))
            await settle()
            lock.release()
            await asyncio.gather(*tasks)
            self.assertEqual(order, ['mb_a', 'mb_b', 'flux_a', 'flux_b'])
            self.assertFalse(lock.locked())
        run(main())

    def test_long_wait_promotes_flux(self):
        async def main():
            lock, clock = self.make(promote=5.0)
            order = []
            CURRENT_CALL.set(('holder', 0))
            await lock.acquire()
            tasks = [asyncio.create_task(self.waiter(lock, 'flux', 1, order))]
            await settle()
            clock.t = 4.0
            tasks.append(asyncio.create_task(self.waiter(lock, 'mb', 0, order)))
            await settle()
            clock.t = 5.0  # flux has waited 5 s: promoted to 0, and it arrived first
            lock.release()
            await asyncio.gather(*tasks)
            self.assertEqual(order, ['flux', 'mb'])
            self.assertEqual([(g[0], g[1]) for g in lock.grants], [('holder', 0), ('flux', 1), ('mb', 0)])
            self.assertEqual(lock.grants[1][2], 5.0)
        run(main())

    def test_no_promotion_below_threshold_or_when_disabled(self):
        for promote, t in ((5.0, 4.99), (None, 1e6)):
            async def main():
                lock, clock = self.make(promote=promote)
                order = []
                CURRENT_CALL.set(('holder', 0))
                await lock.acquire()
                tasks = [asyncio.create_task(self.waiter(lock, 'flux', 1, order))]
                await settle()
                tasks.append(asyncio.create_task(self.waiter(lock, 'mb', 0, order)))
                await settle()
                clock.t = t
                lock.release()
                await asyncio.gather(*tasks)
                self.assertEqual(order, ['mb', 'flux'], (promote, t))
            run(main())

    def test_cancelled_waiter_leaves_queue(self):
        async def main():
            lock, _ = self.make()
            order = []
            CURRENT_CALL.set(('holder', 0))
            await lock.acquire()
            gone = asyncio.create_task(self.waiter(lock, 'gone', 0, order))
            rest = asyncio.create_task(self.waiter(lock, 'rest', 1, order))
            await settle()
            gone.cancel()
            await settle()
            self.assertEqual(len(lock._waiters), 1)
            lock.release()
            await rest
            self.assertEqual(order, ['rest'])
            with self.assertRaises(asyncio.CancelledError):
                await gone
            self.assertFalse(lock.locked())
        run(main())

    def test_granted_then_cancelled_passes_lock_on(self):
        async def main():
            lock, _ = self.make()
            order = []
            CURRENT_CALL.set(('holder', 0))
            await lock.acquire()
            first = asyncio.create_task(self.waiter(lock, 'first', 0, order))
            second = asyncio.create_task(self.waiter(lock, 'second', 1, order))
            await settle()
            lock.release()  # hands the lock to `first`, which has not run yet
            first.cancel()
            await second
            self.assertEqual(order, ['second'])
            with self.assertRaises(asyncio.CancelledError):
                await first
            self.assertFalse(lock.locked())
        run(main())

    def test_cancelled_last_waiter_frees_lock(self):
        async def main():
            lock, _ = self.make()
            CURRENT_CALL.set(('holder', 0))
            await lock.acquire()
            only = asyncio.create_task(self.waiter(lock, 'only', 0, []))
            await settle()
            lock.release()
            only.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await only
            self.assertFalse(lock.locked())
            await asyncio.wait_for(lock.acquire(), 1)  # free for the next caller
            lock.release()
        run(main())

    def test_release_unheld_raises(self):
        lock, _ = self.make()
        with self.assertRaises(RuntimeError):
            lock.release()

    def test_priority_error_counts_as_molmobot(self):
        async def main():
            def priority(label, prio):
                if label == 'broken':
                    raise KeyError('no route')
                return prio
            lock = PriorityInferLock(priority, None, FakeClock())
            order = []
            CURRENT_CALL.set(('holder', 0))
            await lock.acquire()
            tasks = [asyncio.create_task(self.waiter(lock, 'flux', 1, order))]
            await settle()
            tasks.append(asyncio.create_task(self.waiter(lock, 'broken', None, order)))
            await settle()
            lock.release()
            await asyncio.gather(*tasks)
            self.assertEqual(order, ['broken', 'flux'])
        with self.assertLogs(gpulock.logger, 'ERROR'):
            run(main())

    def test_async_with_and_negative_promotion(self):
        async def main():
            lock, _ = self.make()
            CURRENT_CALL.set(('a', 0))
            async with lock:
                self.assertTrue(lock.locked())
            self.assertFalse(lock.locked())
        run(main())
        with self.assertRaises(ValueError):
            PriorityInferLock(None, -1.0)


class RouterPriorityTests(unittest.TestCase):
    def model(self):
        return router.RouterModel({router.MOLMOBOT: FakeModel('molmobot'), router.FLUX3: FakeModel('flux3')},
                                  route_rule='suite_flux')

    def test_first_call_priority_from_the_raw_request(self):
        m = self.model()
        self.assertEqual(m.lock_priority('s1', raw_obs('pick up the mug')), 0)
        self.assertEqual(m.lock_priority('s2', raw_obs('close the drawer')), 1)
        self.assertEqual(m.lock_priority('s3', raw_obs('put the mug next to the bowl')), 1)
        self.assertEqual(m.lock_priority('s4', suite_obs(ROBOLAB_HW, 1, RL_DESC, 'pick up the mug')), 1)

    def test_unreadable_request_counts_as_molmobot(self):
        m = self.model()
        for bad in (None, 'text', 42, [1, 2]):
            self.assertEqual(m.lock_priority('s', bad), 0, bad)
        self.assertEqual(m.predict_route({}), router.MOLMOBOT)

    def test_routed_session_keeps_its_route(self):
        m = self.model()
        m._routes['s'] = router.FLUX3
        self.assertEqual(m.lock_priority('s', raw_obs('pick up the mug')), 1)
        self.assertEqual(m.lock_priority('s', None), 1)  # the end_session acquire
        m._routes['t'] = router.MOLMOBOT
        self.assertEqual(m.lock_priority('t', raw_obs('close the drawer')), 0)

    def test_prediction_matches_the_route_taken(self):
        """`predict_route` on the raw request picks the model `__call__` then routes the session to."""
        codec = router.droid_flux_suite.instantiate().codec
        cases = [raw_obs('pick up the mug'), raw_obs('close the drawer'),
                 suite_obs(ROBOLAB_HW, 1, RL_DESC, 'pick up the mug'), suite_obs(ROBOLAB_HW, 2, None, 'pick up')]
        for i, request in enumerate(cases):
            m = self.model()
            predicted = m.predict_route(request)
            m(codec.encode(request), session_id=f's{i}')
            self.assertEqual(m._routes[f's{i}'], predicted, request.get(keys.TASK))


class FakeConnection:
    """A server connection fed from a queue; `disconnect()` makes pending and later reads/sends fail."""

    def __init__(self, name):
        self.peer = name
        self.query_params = {}
        self.served_address = mock.Mock(meta={})
        self.inbox: asyncio.Queue = asyncio.Queue()
        self.sent = []
        self.closed = False
        self.refused = None

    async def receive(self):
        if self.closed:
            raise wire.PeerDisconnected('closed')
        item = await self.inbox.get()
        if item is None:
            self.closed = True
            raise wire.PeerDisconnected('closed')
        return item

    async def send(self, data):
        if self.closed:
            raise wire.PeerDisconnected('closed')
        self.sent.append(pserver.deserialise(data))

    async def refuse(self, reason):
        self.refused = reason

    def disconnect(self):
        self.inbox.put_nowait(None)

    def observe(self, task):
        sid = self.sent[0][protocol.SESSION_ID]
        self.inbox.put_nowait(pserver.serialise({protocol.SESSION_ID: sid, protocol.OBSERVATION: {'task': task}}))

    def end(self):
        sid = self.sent[0][protocol.SESSION_ID]
        self.inbox.put_nowait(pserver.serialise({protocol.SESSION_ID: sid, protocol.END_SESSION: True}))

    def results(self):
        return [m for m in self.sent if protocol.RESULT in m or protocol.ERROR in m]


class GateModel:
    """A model whose calls block until released one at a time; priority 0 for 'mb*' tasks, 1 otherwise."""

    def __init__(self):
        self.started = []
        self.ended = []
        self.gate = threading.Semaphore(0)
        self.running = 0
        self.max_running = 0
        self._mu = threading.Lock()

    def __call__(self, obs, *, session_id):
        with self._mu:
            self.running += 1
            self.max_running = max(self.max_running, self.running)
        self.started.append(obs['task'])
        try:
            if not self.gate.acquire(timeout=5):
                raise TimeoutError('gate never opened')
        finally:
            with self._mu:
                self.running -= 1
        return [{'task': obs['task']}]

    def end_session(self, session_id):
        self.ended.append(session_id)

    def meta(self):
        return {'type': 'gate'}

    def close(self):
        pass

    def lock_priority(self, session_id, raw_obs):
        if raw_obs is None:
            return 0
        return 0 if str(raw_obs.get('task', '')).startswith('mb') else 1


async def wait_until(predicate, timeout=5.0):
    t0 = time.monotonic()
    while not predicate():
        if time.monotonic() - t0 > timeout:
            raise AssertionError('condition not reached')
        await asyncio.sleep(0.005)


def queued(server, conn):
    """The lock queue entry of `conn`'s session (exactly one)."""
    sid = conn.sent[0][protocol.SESSION_ID]
    entries = [w for w in server._infer_lock._waiters if w[4] == sid]
    assert len(entries) == 1, entries
    return entries[0]


class ServerTests(unittest.TestCase):
    """`PriorityPolicyServer` through positronic's own `_serve_session`."""

    def make_server(self, model, promote=None):
        server = PriorityPolicyServer(lambda: model, PolicyDeployment(ChunkedSchedule(15.0, None), None),
                                      promote_after_sec=promote)
        server._model = model
        return server

    async def open_session(self, server, name):
        conn = FakeConnection(name)
        task = asyncio.create_task(server._serve_session(conn))
        await wait_until(lambda: conn.sent)
        self.assertEqual(conn.sent[0][protocol.STATUS], protocol.ServerStatus.READY)
        return conn, task

    def test_molmobot_call_overtakes_queued_flux_calls(self):
        async def main():
            model = GateModel()
            server = self.make_server(model)
            busy, t_busy = await self.open_session(server, 'busy')
            flux1, t1 = await self.open_session(server, 'flux1')
            flux2, t2 = await self.open_session(server, 'flux2')
            mb, t3 = await self.open_session(server, 'mb')
            busy.observe('flux_busy')
            await wait_until(lambda: model.started == ['flux_busy'])
            flux1.observe('flux_1')
            await settle(20)
            flux2.observe('flux_2')
            await settle(20)
            mb.observe('mb_1')
            await wait_until(lambda: len(server._infer_lock._waiters) == 3)
            for _ in range(4):
                model.gate.release()
            for conn in (busy, flux1, flux2, mb):
                await wait_until(lambda c=conn: c.results())
            self.assertEqual(model.started, ['flux_busy', 'mb_1', 'flux_1', 'flux_2'])
            self.assertEqual(model.max_running, 1)
            for conn in (busy, flux1, flux2, mb):
                conn.end()
            await asyncio.gather(t_busy, t1, t2, t3)
            self.assertEqual(len(model.ended), 4)
            self.assertFalse(server._infer_lock.locked())
        run(main())

    def test_fifo_without_lock_priority(self):
        async def main():
            model = GateModel()
            del GateModel.lock_priority  # restored below
            try:
                server = self.make_server(model)
                busy, t0 = await self.open_session(server, 'busy')
                a, t1 = await self.open_session(server, 'a')
                b, t2 = await self.open_session(server, 'b')
                busy.observe('flux_busy')
                await wait_until(lambda: model.started)
                a.observe('flux_a')
                await settle(20)
                b.observe('mb_b')
                await wait_until(lambda: len(server._infer_lock._waiters) == 2)
                for _ in range(3):
                    model.gate.release()
                await wait_until(lambda: b.results())
                self.assertEqual(model.started, ['flux_busy', 'flux_a', 'mb_b'])
                for c in (busy, a, b):
                    c.end()
                await asyncio.gather(t0, t1, t2)
            finally:
                GateModel.lock_priority = _lock_priority
        run(main())

    def test_disconnect_while_queued_leaves_queue_without_a_gpu_call(self):
        async def main():
            model = GateModel()
            server = self.make_server(model)
            busy, t_busy = await self.open_session(server, 'busy')
            gone, t_gone = await self.open_session(server, 'gone')
            other, t_other = await self.open_session(server, 'other')
            busy.observe('flux_busy')
            await wait_until(lambda: model.started)
            gone.observe('mb_gone')
            other.observe('flux_other')
            await wait_until(lambda: len(server._infer_lock._waiters) == 2)
            call = queued(server, gone)
            gone.disconnect()
            # Its call leaves the queue; the session's end_session acquire (positronic's finally) takes its place.
            await wait_until(lambda: call not in server._infer_lock._waiters)
            # The gone session waits only for end_session now (behind the running call), not for its call.
            model.gate.release()
            model.gate.release()
            await wait_until(lambda: other.results())
            await t_gone
            self.assertEqual(model.started, ['flux_busy', 'flux_other'])
            self.assertNotIn('mb_gone', model.started)
            self.assertEqual(len(model.ended), 1)  # the gone session was ended
            self.assertEqual(gone.results(), [])
            for c in (busy, other):
                c.end()
            await asyncio.gather(t_busy, t_other)
            self.assertEqual(len(model.ended), 3)
            self.assertFalse(server._infer_lock.locked())
        run(main())

    def test_disconnect_during_call_releases_lock_and_ends_session(self):
        async def main():
            model = GateModel()
            server = self.make_server(model)
            gone, t_gone = await self.open_session(server, 'gone')
            other, t_other = await self.open_session(server, 'other')
            gone.observe('mb_gone')
            await wait_until(lambda: model.started)
            other.observe('flux_other')
            await wait_until(lambda: len(server._infer_lock._waiters) == 1)
            gone.disconnect()  # the call runs on; its answer cannot be sent
            await settle(20)
            model.gate.release()
            model.gate.release()
            await t_gone
            await wait_until(lambda: other.results())
            self.assertEqual(model.started, ['mb_gone', 'flux_other'])
            self.assertEqual(gone.results(), [])
            other.end()
            await t_other
            self.assertEqual(len(model.ended), 2)
            self.assertFalse(server._infer_lock.locked())
        run(main())

    def test_cancelled_session_task_while_queued(self):
        async def main():
            model = GateModel()
            server = self.make_server(model)
            busy, t_busy = await self.open_session(server, 'busy')
            victim, t_victim = await self.open_session(server, 'victim')
            other, t_other = await self.open_session(server, 'other')
            busy.observe('flux_busy')
            await wait_until(lambda: model.started)
            victim.observe('mb_victim')
            other.observe('flux_other')
            await wait_until(lambda: len(server._infer_lock._waiters) == 2)
            call = queued(server, victim)
            t_victim.cancel()
            await wait_until(lambda: call not in server._infer_lock._waiters)
            model.gate.release()
            model.gate.release()
            await wait_until(lambda: other.results())
            with self.assertRaises(asyncio.CancelledError):
                await t_victim
            self.assertNotIn('mb_victim', model.started)
            for c in (busy, other):
                c.end()
            await asyncio.gather(t_busy, t_other)
            self.assertFalse(server._infer_lock.locked())
            self.assertEqual(server._infer_lock._waiters, [])
        run(main())

    def test_early_next_message_is_kept_in_order(self):
        async def main():
            model = GateModel()
            server = self.make_server(model)
            busy, t_busy = await self.open_session(server, 'busy')
            c, t = await self.open_session(server, 'c')
            busy.observe('flux_busy')
            await wait_until(lambda: model.started)
            c.observe('mb_1')
            await wait_until(lambda: len(server._infer_lock._waiters) == 1)
            c.observe('mb_2')  # arrives while mb_1 still waits for the lock
            await settle(20)
            for _ in range(3):
                model.gate.release()
            await wait_until(lambda: len(c.results()) == 2)
            self.assertEqual([r[protocol.RESULT][0]['task'] for r in c.results()], ['mb_1', 'mb_2'])
            for x in (busy, c):
                x.end()
            await asyncio.gather(t_busy, t)
            self.assertFalse(server._infer_lock.locked())
        run(main())

    def test_model_error_is_answered_and_releases_lock(self):
        async def main():
            model = GateModel()
            server = self.make_server(model)
            c, t = await self.open_session(server, 'c')
            with mock.patch.object(model, 'gate') as gate, self.assertLogs(gpulock.logger, "ERROR"):
                gate.acquire.return_value = False
                c.observe('mb_x')
                await wait_until(lambda: c.results())
            self.assertIn(protocol.ERROR, c.results()[0])
            self.assertFalse(server._infer_lock.locked())
            c.end()
            await t
        run(main())


_lock_priority = GateModel.lock_priority


class WiringTests(unittest.TestCase):
    def test_copied_from_this_positronic_server(self):
        digest = hashlib.sha256(Path(pserver.__file__).read_bytes()).hexdigest()
        self.assertEqual(digest, gpulock.BASE_SERVER_SHA256,
                         'positronic offboard/server.py changed: re-copy _answer_observations into gpulock.py')

    def test_serve_priority_builds_priority_server(self):
        built = {}

        def fake_serve(self, wires):
            built['server'] = self
            built['wires'] = wires

        model = FakeModel('m')
        with mock.patch.object(PriorityPolicyServer, 'serve', fake_serve):
            gpulock.serve_priority.override(
                model=lambda: model, pipeline=PolicyDeployment(ChunkedSchedule(15.0, None), None),
                websocket=None, promote_after_sec=2.5).instantiate()
        server = built['server']
        self.assertIsInstance(server, PriorityPolicyServer)
        self.assertIsInstance(server._infer_lock, PriorityInferLock)
        self.assertEqual(server._infer_lock._promote, 2.5)
        self.assertEqual(built['wires'], [])

    def test_suite_command_uses_priority_server_and_fifo_command_does_not(self):
        self.assertIs(router.COMMANDS['droid_flux_suite'].target, gpulock.serve_priority.target)
        self.assertIs(router.COMMANDS['droid_flux_suite_fifo'].target, pserver.serve.target)

if __name__ == '__main__':
    unittest.main()
