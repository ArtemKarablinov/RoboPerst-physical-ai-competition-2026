"""One GPU call at a time, MolmoBot calls first (stage-2 latency fix 2b, 2026-11-10).

positronic's `PolicyServer` serializes every model call behind one `asyncio.Lock`, which serves waiters in arrival
order. With MolmoBot and FLUX in one process, a MolmoBot call (about 0.35 s) that arrives behind a few FLUX calls
(about 3.75 s each) can miss the 15 s per-call limit of stage 2. `PriorityInferLock` keeps the one-holder rule and
changes only the order in which waiters get the lock:

- every waiter has a priority from the model (`lock_priority(session_id, raw_obs)`; lower goes first). The router
  gives MolmoBot sessions 0 and the other route 1; a session's first call, which has no route yet, gets the route
  the router would pick from the raw request (`RouterModel.lock_priority`);
- among equal priorities, the earlier arrival goes first (so with one priority the lock is FIFO, as before);
- a waiter whose wait reaches `promote_after_sec` is served as priority 0, so FLUX sessions are not starved while
  MolmoBot sessions keep the GPU busy;
- a waiter that is cancelled (its session disconnected) leaves the queue; if it was cancelled just after the lock
  was handed to it, the lock goes on to the next waiter.

Nothing runs two calls at once: FLUX in its own lane with overlapping GPU calls is out of scope.

`PriorityPolicyServer` is positronic's `PolicyServer` with this lock. Its `_answer_observations` is the base method
(positronic `offboard/server.py`, sha256 `BASE_SERVER_SHA256`) with two changes: the acquire tells the lock which
session and request it is for, and the connection is read while a call waits for the lock, so a client that
disconnects mid-queue leaves the queue at once (positronic's wire does not cancel the session on a disconnect; the
base server would run the gone client's call when its turn came and fail only on the send). A client that
disconnects while its call runs is noticed on the send, as before. `serve_priority` is positronic's `serve` that
builds this server.
"""

import asyncio
import contextlib
import contextvars
import itertools
import logging
import os
import time
from collections.abc import Callable
from typing import Any

import configuronic as cfn
from platform_client.policy_container import AUTH_TOKEN_ENV
from positronic.offboard import server as pserver
from positronic.offboard.server import PolicyServer, _ServedTiming, websocket
from positronic.policy.base import Obs
from positronic_model_server import protocol, server_wire
from positronic_wire import wire

logger = logging.getLogger(__name__)

# The positronic server module `_answer_observations` was copied from (the image's base and the local venv).
BASE_SERVER_SHA256 = '9644e13ed84493e6007a00a3f5f64fa06cc5f3b1f6ed33a4c0a0f90afd9fc655'
DEFAULT_PROMOTE_AFTER_SEC = 5.0

# (session_id, raw observation) of the call the current task is about to make. It is set in the session's task
# before each acquire and stays set for the `end_session` acquire in the base `_serve_session`.
CURRENT_CALL: contextvars.ContextVar[tuple[str | None, Any]] = contextvars.ContextVar(
    'roboperst_gpulock_call', default=(None, None))


class PriorityInferLock:
    """An asyncio lock with one holder that hands itself to the waiter with the lowest (priority, arrival).

    `priority_of(session_id, raw_obs)` is read once per acquire from `CURRENT_CALL`; it must be cheap and must not
    raise (an exception counts as priority 0). Same interface as the `asyncio.Lock` it replaces: `acquire`,
    `release`, `locked`, `async with`.
    """

    def __init__(self, priority_of: Callable[[str | None, Any], int] | None = None,
                 promote_after_sec: float | None = DEFAULT_PROMOTE_AFTER_SEC,
                 clock: Callable[[], float] = time.monotonic):
        if promote_after_sec is not None and promote_after_sec < 0:
            raise ValueError(f'promote_after_sec must be >= 0 or None, got {promote_after_sec}')
        self._priority_of = priority_of
        self._promote = promote_after_sec
        self._clock = clock
        self._held = False
        self._seq = itertools.count()
        # [priority, seq, enqueued_at, future, label]; cancelled entries are dropped on release.
        self._waiters: list[list] = []
        self.grants: list[tuple[str | None, int, float]] | None = None  # (session, priority, waited) if enabled

    def locked(self) -> bool:
        return self._held

    def _priority(self) -> tuple[int, str | None]:
        session_id, raw_obs = CURRENT_CALL.get()
        if self._priority_of is None:
            return 0, session_id
        try:
            return int(self._priority_of(session_id, raw_obs)), session_id
        except Exception:
            logger.exception('lock priority failed; using 0')
            return 0, session_id

    def _record(self, label: str | None, priority: int, waited: float) -> None:
        if self.grants is not None:
            self.grants.append((label, priority, waited))

    async def acquire(self) -> bool:
        priority, label = self._priority()
        if not self._held and not any(not w[3].done() for w in self._waiters):
            self._held = True
            self._record(label, priority, 0.0)
            return True
        future = asyncio.get_running_loop().create_future()
        entry = [priority, next(self._seq), self._clock(), future, label]
        self._waiters.append(entry)
        try:
            await future
        except asyncio.CancelledError:
            if future.done() and not future.cancelled():
                # The lock was handed over, then the waiter was cancelled before it ran: pass it on.
                self.release()
            else:
                self._drop(entry)
            raise
        self._drop(entry)
        self._record(label, priority, self._clock() - entry[2])
        return True

    def _drop(self, entry: list) -> None:
        try:
            self._waiters.remove(entry)
        except ValueError:
            pass

    def _key(self, entry: list, now: float) -> tuple[int, int]:
        priority = entry[0]
        if self._promote is not None and now - entry[2] >= self._promote:
            priority = min(priority, 0)
        return priority, entry[1]

    def release(self) -> None:
        if not self._held:
            raise RuntimeError('Lock is not acquired')
        now = self._clock()
        live = [w for w in self._waiters if not w[3].done()]
        if not live:
            self._held = False
            return
        # Ownership passes straight to the chosen waiter: `_held` stays True.
        min(live, key=lambda w: self._key(w, now))[3].set_result(True)

    async def __aenter__(self):
        await self.acquire()
        return None

    async def __aexit__(self, exc_type, exc, tb):
        self.release()


class PriorityPolicyServer(PolicyServer):
    """positronic's `PolicyServer` whose inference lock is a `PriorityInferLock` asking the model for priorities.

    A model without `lock_priority` gets one priority for every call, so the lock is FIFO like the base one.
    """

    def __init__(self, *args, promote_after_sec: float | None = DEFAULT_PROMOTE_AFTER_SEC, **kwargs):
        super().__init__(*args, **kwargs)
        self._infer_lock = PriorityInferLock(self._lock_priority, promote_after_sec)

    def _lock_priority(self, session_id: str | None, raw_obs: Any) -> int:
        priority = getattr(self._model, 'lock_priority', None)
        return 0 if priority is None or session_id is None else priority(session_id, raw_obs)

    def _prepare(self, session_id: str | None, raw_obs: Any) -> None:
        """The model's `prepare(session_id, raw_obs)`, if it has one, before the call waits for the lock (stage-2
        latency fix 2a: `RouterModel.prepare` sends a FLUX caption for encoding). It runs on the event loop, so it
        must not block; an error is logged and the call goes on as without it.
        """
        prepare = getattr(self._model, 'prepare', None)
        if prepare is None or session_id is None:
            return
        try:
            prepare(session_id, raw_obs)
        except Exception:
            logger.exception(f'prepare failed for session {session_id}; the call goes on without it')

    async def _before_lock(self, session_id: str | None, raw_obs: Any) -> None:
        """The model's `before_lock(session_id, raw_obs)`, if it has one: None, or a blocking zero-argument callable
        that this call waits for, in a worker thread, before it queues for the lock (stage2-suite-v3-hold fix 3b:
        a FLUX call whose caption is still encoding waits for it here, not while holding the GPU). The callable
        must bound its own wait. An error is logged and the call goes on.
        """
        hook = getattr(self._model, 'before_lock', None)
        if hook is None or session_id is None:
            return
        try:
            waiter = hook(session_id, raw_obs)
            if waiter is not None:
                await asyncio.to_thread(waiter)
        except Exception:
            logger.exception(f'before_lock failed for session {session_id}; the call goes on without it')

    async def _answer_observations(
        self, conn: server_wire.ServerConnection, infer: Callable[[Obs], Any], session_id: str
    ) -> None:
        """Answer observations until the client ends this session or disconnects.

        The base method with two changes: the acquire tells the lock which session and request it is for
        (`CURRENT_CALL`), and the connection is read while the call waits for the lock, so a client that disconnects
        mid-queue leaves the queue at once instead of running its call on the GPU when its turn comes. A message that
        arrives while a call waits or runs is kept and answered next, in order (one read is outstanding at a time).
        """
        CURRENT_CALL.set((session_id, None))  # for the end_session acquire if no observation arrives
        pending: asyncio.Task | None = None
        try:
            while True:
                if pending is None:
                    message = await conn.receive()
                else:
                    reading, pending = pending, None
                    message = await reading
                self._last_activity = time.monotonic()
                timing = _ServedTiming()
                with timing.phase(protocol.TIMING_DECODE):
                    request = self._deserialise(message)
                    if request[protocol.SESSION_ID] != session_id:
                        raise ValueError('The session ID does not belong to this connection')
                    if request.get(protocol.END_SESSION) is True:
                        return
                    raw_obs = request[protocol.OBSERVATION]
                try:
                    # Plain acquire, not the keepalive helper: the client is awaiting a ``result`` and would
                    # mis-parse a ``waiting`` message. Its ``infer_timeout`` bounds the wait.
                    self._prepare(session_id, raw_obs)
                    CURRENT_CALL.set((session_id, raw_obs))
                    with timing.phase(protocol.TIMING_QUEUED):
                        await self._before_lock(session_id, raw_obs)
                        locked = await self._queue_for_lock(conn, session_id, raw_obs)
                    if locked is not None:
                        pending = locked
                    try:
                        with timing.phase(protocol.TIMING_INFER):
                            work = asyncio.create_task(asyncio.to_thread(timing.infer, infer, raw_obs))
                            try:
                                actions = await asyncio.shield(work)
                            except asyncio.CancelledError:
                                # Session cleanup must wait for the worker that still uses its state.
                                await work
                                raise
                    finally:
                        if locked is not None:
                            self._infer_lock.release()
                        CURRENT_CALL.set((session_id, None))
                    answer = pserver.serialise({protocol.RESULT: actions, protocol.TIMING: timing.report()})
                    await conn.send(answer)
                except wire.PeerDisconnected:
                    raise
                except Exception as e:
                    logger.error(f'Error processing message: {e}', exc_info=True)
                    await conn.send(pserver.serialise({protocol.ERROR: str(e)}))
        finally:
            # The read left over from the last wait: cancel it if it still runs, and collect its result either way
            # (a client that left during the call has failed it with PeerDisconnected).
            if pending is not None:
                if not pending.done():
                    pending.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await pending

    def _deserialise(self, message: bytes) -> Any:
        """positronic's `deserialise`; with a model whose `tolerant_frames` is true (the router with the guard,
        stage-src-s2suite-v4-guard), a frame that fails to decode is an image fault answered with a hold
        (`guard.deserialise_tolerant`) instead of the end of the session."""
        if getattr(self._model, 'tolerant_frames', False) is True:
            from roboperst.molmobot.guard import deserialise_tolerant

            return deserialise_tolerant(message, protocol.OBSERVATION)
        return pserver.deserialise(message)

    def _model_hook(self, name: str, session_id: str | None, raw_obs: Any) -> Any:
        hook = getattr(self._model, name, None)
        if hook is None or session_id is None:
            return None
        try:
            return hook(session_id, raw_obs)
        except Exception:
            logger.exception(f'{name} failed for session {session_id}; the call goes on without it')
            return None

    async def _queue_for_lock(self, conn: server_wire.ServerConnection, session_id: str | None,
                              raw_obs: Any) -> asyncio.Task | None:
        """Wait for the inference lock: the outstanding connection read once it is held, or None when this call is to be
        answered without it (stage2-suite-v3-hold fix 3b).

        Without the model's `hold_now` / `lock_budget` hooks, or when both give None, this is `_acquire_or_disconnect`
        as before. `hold_now` giving a reason answers the call at once; `lock_budget` giving seconds bounds the wait,
        and a wait that runs out leaves the queue and tells the model (`force_hold`) to answer this call with a hold.
        """
        if self._model_hook('hold_now', session_id, raw_obs) is not None:
            return None
        budget = self._model_hook('lock_budget', session_id, raw_obs)
        force = getattr(self._model, 'force_hold', None)
        if budget is None or force is None:
            return await self._acquire_or_disconnect(conn)
        task = asyncio.ensure_future(self._acquire_or_disconnect(conn))
        done, _ = await asyncio.wait({task}, timeout=max(0.0, float(budget)))
        if task in done:
            return task.result()
        task.cancel()  # leaves the queue; a grant that raced the timeout is released by `_acquire_or_disconnect`
        with contextlib.suppress(asyncio.CancelledError):
            await task
        current = asyncio.current_task()
        if current is not None and current.cancelling():
            raise asyncio.CancelledError
        if task.done() and not task.cancelled() and task.exception() is None:
            return task.result()  # it got the lock after all
        force(session_id, f'lock wait over {float(budget):.3f} s')
        return None

    async def _acquire_or_disconnect(self, conn: server_wire.ServerConnection) -> asyncio.Task:
        """Acquire the inference lock, or raise `PeerDisconnected` if the client goes away first.

        Returns the connection read that is still outstanding (or already finished with the client's next message),
        for the caller to await as its next message.
        """
        acquiring = asyncio.ensure_future(self._infer_lock.acquire())
        reading = asyncio.ensure_future(conn.receive())
        try:
            while not acquiring.done():
                await asyncio.wait({acquiring, reading}, return_when=asyncio.FIRST_COMPLETED)
                if reading.done() and not acquiring.done() and reading.exception() is not None:
                    acquiring.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await acquiring
                    if acquiring.cancelled():
                        logger.info(f'{conn.peer} left the queue: {reading.exception()}')
                        raise reading.exception()
                    break  # the lock was granted as the client left; the caller runs and releases as usual
                if reading.done() and not acquiring.done():
                    await acquiring  # the client sent its next message early: keep it, wait for the lock
        except BaseException:
            if acquiring.done() and not acquiring.cancelled() and acquiring.exception() is None:
                self._infer_lock.release()
            elif not acquiring.done():
                acquiring.cancel()
            if not reading.done():
                reading.cancel()
            raise
        acquiring.result()
        return reading


@cfn.config(websocket=websocket, grpc=None, idle_timeout_min=None, promote_after_sec=DEFAULT_PROMOTE_AFTER_SEC)
def serve_priority(
    model: cfn.Config,
    pipeline: cfn.Config,
    websocket: server_wire.Wire | None,
    grpc: server_wire.Wire | None,
    idle_timeout_min: float | None,
    promote_after_sec: float | None,
):
    """positronic's `serve` with `PriorityPolicyServer` (`--promote_after_sec`; None never promotes)."""
    server = PriorityPolicyServer(model, pipeline, idle_timeout_min=idle_timeout_min,
                                  auth_token=os.environ.get(AUTH_TOKEN_ENV), promote_after_sec=promote_after_sec)
    server.serve([w for w in (websocket, grpc) if w is not None])
