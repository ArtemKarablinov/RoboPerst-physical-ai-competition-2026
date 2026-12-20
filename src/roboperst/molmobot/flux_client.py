"""A FLUX call that cannot hold the GPU lock for long (stage-2 latency fix 2c, 2026-11-10).

positronic's `RoboarenaClient` waits up to `INFER_TIMEOUT_S` (120 s) for BFL's answer and, when it has to dial a
new connection first, up to `HANDSHAKE_TIMEOUT_S` (60 s) for the dial and again for the backend's announcement.
The policy server runs one model call at a time (`roboperst.molmobot.gpulock`), so a FLUX call that hangs keeps
every session waiting for that long, while the stage-2 limit is 15 s per call.

BFL's server (`flux_action.serving.robolab._handle`) runs `adapter.infer` on its asyncio loop, so a hung inference
also blocks the handshake of the next connection. A read timeout alone would leave the next FLUX call waiting up to
120 s in the reconnect. `BoundedRoboarenaClient` therefore bounds the whole call with one deadline,
`call_timeout` seconds from the start of `infer`: the dial, the announcement read (when a new connection is needed),
the send and the answer read. On a timeout the call raises, the connection is closed (positronic's behaviour: a late
answer must not be read as the next call's), the router answers that session with an error, the lock goes to the
next call, and the next FLUX call dials a new connection.

`call_timeout=None` is positronic's client unchanged (the warm-up calls, which compile and may take minutes, run so).
`BoundedFlux3ActionModel` is positronic's `Flux3ActionModel` with this client; `set_call_timeout` switches it once
the warm-up is done.

Both classes use private fields of positronic's `RoboarenaClient` and `Flux3ActionModel`; the modules they were
written against are pinned by sha256 (the image's base and the local venv), and a test checks them.
"""

import json
import logging
import time
from collections.abc import Mapping
from typing import Any

from positronic.offboard import roboarena
from positronic.offboard.roboarena import RoboarenaClient
from positronic.vendors.flux3_action.server import Flux3ActionModel
from positronic_model_server.serialization import deserialize, serialize

logger = logging.getLogger(__name__)

ROBOARENA_SHA256 = '82d940f08c64d308670303ee87d429de959f11603381ce1cc1e899be9249c0c5'
FLUX3_SERVER_SHA256 = 'a12be3708c456f468b55995324be9a47cfe885bf579791a1a07b901ada36a633'

# A MolmoBot call queued behind a FLUX call that times out waits this long plus its own ~0.35 s: under 15 s.
FLUX_CALL_TIMEOUT_SEC = 12.0


class FluxCallTimeout(TimeoutError):
    """A FLUX call did not finish within its `call_timeout`."""


class BoundedRoboarenaClient(RoboarenaClient):
    """positronic's `RoboarenaClient` whose `infer` finishes within `call_timeout` seconds, reconnect included."""

    def __init__(self, host: str = '127.0.0.1', port: int = 9000, headers: Mapping[str, str] | None = None,
                 call_timeout: float | None = None):
        super().__init__(host, port, headers)
        self.call_timeout = call_timeout

    def infer(self, observation: Mapping[str, Any]) -> Any:
        limit = self.call_timeout
        if limit is None:
            return super().infer(observation)
        deadline = time.monotonic() + limit
        if self._connection is None:
            self._connect_by(deadline, limit)
        assert self._connection is not None
        try:
            self._connection.send(serialize({**observation, roboarena.ENDPOINT: roboarena.INFER}))
            answer = self._connection.recv(timeout=self._left(deadline, limit, 'the answer'))
        except BaseException as e:
            # As positronic's client: a reply that arrives after this read gave up stays queued, and the next
            # inference would read it as its own.
            self._abort()
            self.close()
            if isinstance(e, TimeoutError) and not isinstance(e, FluxCallTimeout):
                raise FluxCallTimeout(f'FLUX call gave no answer within {limit:g} s') from e
            raise
        return deserialize(answer)

    def _abort(self) -> None:
        """Make the coming close not wait for the backend's close frame (stage-src-s2suite-v4-guard). A backend busy
        in a long inference answers no close frame, and the websocket's close would wait its `close_timeout` (10 s)
        on top of the call's own bound (case 4 of the fault-injection suite: a 9.9 s call took 19.9 s)."""
        if self._connection is not None:
            _no_close_wait(self._connection)

    @staticmethod
    def _left(deadline: float, limit: float, what: str) -> float:
        left = deadline - time.monotonic()
        if left <= 0:
            raise FluxCallTimeout(f'FLUX call ran out of its {limit:g} s before {what}')
        return left

    def _connect_by(self, deadline: float, limit: float) -> None:
        """positronic's `connect`, with the dial and the announcement read bounded by `deadline`."""
        try:
            connection = self._wire.dial(self._address, self._headers, self._left(deadline, limit, 'the dial'))
        except TimeoutError as e:
            if isinstance(e, FluxCallTimeout):
                raise
            raise FluxCallTimeout(f'FLUX backend did not accept a connection within {limit:g} s') from e
        try:
            announced: dict[str, Any] = deserialize(
                connection.recv(timeout=self._left(deadline, limit, 'the announcement')))
        except BaseException as e:
            _no_close_wait(connection)
            connection.close()
            if isinstance(e, TimeoutError) and not isinstance(e, FluxCallTimeout):
                raise FluxCallTimeout(f'FLUX backend did not announce itself within {limit:g} s') from e
            raise
        self._server_config = announced
        self._connection = connection
        logger.info(f'Reconnected to the FLUX backend, metadata: {announced}')


def _no_close_wait(connection: Any) -> None:
    """Set the websocket under a positronic wire connection to close without waiting for the peer (best effort)."""
    ws = getattr(connection, '_websocket', None)
    if ws is not None and hasattr(ws, 'close_timeout'):
        try:
            ws.close_timeout = 0
        except Exception:  # noqa: BLE001
            pass


class BoundedFlux3ActionModel(Flux3ActionModel):
    """positronic's `Flux3ActionModel` whose client is a `BoundedRoboarenaClient` (unbounded until told)."""

    def __init__(self, backend, port: int, meta: dict[str, Any]):
        super().__init__(backend, port, meta)
        self._client = BoundedRoboarenaClient(port=port)

    @property
    def call_timeout(self) -> float | None:
        return self._client.call_timeout

    def set_call_timeout(self, seconds: float | None) -> None:
        if seconds is not None and seconds <= 0:
            raise ValueError(f'call_timeout must be > 0 or None, got {seconds}')
        self._client.call_timeout = seconds
        logger.info(f'FLUX call timeout: {"positronic default" if seconds is None else f"{seconds:g} s"}')

    def call_within(self, obs: Mapping[str, Any], *, session_id: str, seconds: float) -> Any:
        """One call bounded by `seconds` instead of the set call timeout (the hold path's deadline, fix 3b).

        Calls are serialized by the server's GPU lock, so the client's timeout is switched for this call only.
        """
        if seconds <= 0:
            raise FluxCallTimeout(f'no time left for the FLUX call ({seconds:.3f} s)')
        saved = self._client.call_timeout
        self._client.call_timeout = float(seconds)
        try:
            return self(obs, session_id=session_id)
        finally:
            self._client.call_timeout = saved


# The request key of the backend launcher's `encode_only` request (`roboperst.molmobot.flux_backend.ENCODE_ONLY`).
ENCODE_ONLY = 'roboperst/encode_only'
ENCODE_AHEAD_TIMEOUT_SEC = 8.0


class EncodeAhead:
    """Asks the FLUX backend launcher to encode a caption now, before the session's call waits for the GPU lock
    (stage-2 latency fix 2a, `roboperst.molmobot.flux_backend`).

    `submit` never blocks and never raises: each request runs in a worker thread on its own connection (a new
    `BoundedRoboarenaClient`, closed after the reply), so it does not touch the FLUX call's connection. The backend
    answers at once; a lost or failed request only means the call encodes the caption itself, as without this.
    """

    def __init__(self, port: int, timeout: float = ENCODE_AHEAD_TIMEOUT_SEC, workers: int = 4, client_factory=None):
        import concurrent.futures

        if timeout <= 0:
            raise ValueError(f'timeout must be > 0, got {timeout}')
        self.port, self.timeout = port, float(timeout)
        self._client_factory = client_factory or (lambda: BoundedRoboarenaClient(port=port, call_timeout=timeout))
        self._executor = concurrent.futures.ThreadPoolExecutor(workers, thread_name_prefix='encode-ahead')
        self.replies: list[tuple[Any, str, Any]] = []

    def submit(self, session_id: Any, caption: str):
        try:
            return self._executor.submit(self._request, session_id, caption)
        except Exception:  # noqa: BLE001 - e.g. after shutdown: the call encodes the caption itself
            logger.exception(f'encode-ahead: session={session_id} not submitted')
            return None

    def _request(self, session_id: Any, caption: str) -> Any:
        t0 = time.monotonic()
        client = None
        try:
            client = self._client_factory()
            reply = client.infer({ENCODE_ONLY: caption})
            status = reply.get(ENCODE_ONLY) if isinstance(reply, Mapping) else None
        except Exception as e:  # noqa: BLE001 - logged; the call encodes the caption itself
            reply, status = None, f'failed ({type(e).__name__}: {e})'
        finally:
            if client is not None:
                try:
                    client.close()
                except Exception:  # noqa: BLE001
                    pass
        self.replies.append((session_id, caption, status))
        logger.info(f'encode-ahead: session={session_id} caption={caption[:80]!r} reply={status} '
                    f'ms={(time.monotonic() - t0) * 1000:.0f}')
        return reply

    def shutdown(self, wait: bool = False) -> None:
        self._executor.shutdown(wait=wait, cancel_futures=True)


# -- Stage-2 fix 3c: the encode worker's own channel ----------------------------------------------------------------
# A caption's context as the router knows it. `None` (never asked) and UNKNOWN both mean: do not wait, send the call
# to FLUX as before (it encodes the caption itself if it has to).
ENCODE_READY = 'ready'
ENCODE_PENDING = 'pending'
ENCODE_FAILED = 'failed'
ENCODE_UNKNOWN = 'unknown'
# How the worker's words map to the router's states (`roboperst.molmobot.flux_backend.EncodeWorker`).
_WORKER_STATES = {'ready': ENCODE_READY, 'unsupported': ENCODE_READY, 'pending': ENCODE_PENDING,
                  'failed': ENCODE_FAILED}
ENCODE_PENDING_TTL_SEC = 30.0


class EncodeChannel:
    """One persistent connection to the FLUX launcher's encode worker (stage-2 fix 3c).

    The worker listens on its own port in its own thread (`flux_backend.EncodeWorker`), so a request never waits for
    BFL's asyncio loop, which a running inference blocks (the 9 encode-ahead failures of run 3 were new websockets
    that waited for that loop). The router writes one JSON line per caption; the worker answers at once with the
    caption's state and writes again when an encode finishes or fails. A reader thread keeps the states.

    - `submit` never blocks and never raises: it marks the caption pending and queues the line for the sender thread,
      which dials (bounded by `connect_timeout`) when there is no connection. A ready or pending caption is not sent
      again unless `force`.
    - `state(caption)`: `ENCODE_READY`, `ENCODE_PENDING`, `ENCODE_FAILED`, `ENCODE_UNKNOWN` or None.
    - `wait(caption, timeout)`: blocks until the caption is no longer pending or `timeout` passes; returns the state.
    - A lost connection, a failed dial or a send error turns every pending caption into `ENCODE_UNKNOWN` (the call
      then goes to FLUX as before); so does a caption pending for longer than `pending_ttl`.

    r4 (stage-src-s2suite-v4-guard, 14 Nov):
    - `check(caption, timeout)`: asks the worker now (a `submit` with a request id) and waits at most `timeout` for
      that answer; returns the worker's state, or None without one. The worker answers `ready` only for a caption in
      BFL's context cache or with a finished ahead entry, and queues the encode otherwise.
    - `enable_strict()`: tells the worker to stop in-call encodes (`flux_backend` strict mode), now and again on
      every new connection (a restarted backend starts with strict off). `strict_on` is True once a worker said so.
    - `dial_failed`: True while the last dial failed (the worker is unreachable).

    r6:
    - `preload(captions, timeout)`: the worker encodes the captions and puts them in BFL's context cache (start-up
      only, before serving); returns the worker's reply (`ready`: the captions now cached, `failed`: the others with
      a reason), or None without one in `timeout`. The ready captions are marked ready here.
    """

    def __init__(self, port: int, host: str = '127.0.0.1', connect_timeout: float = 2.0,
                 pending_ttl: float = ENCODE_PENDING_TTL_SEC, clock=time.monotonic):
        import queue
        import threading

        self.address = (host, int(port))
        self._connect_timeout = float(connect_timeout)
        self._ttl = float(pending_ttl)
        self._clock = clock
        self._cv = threading.Condition()
        self._states: dict[str, tuple[str, float]] = {}
        self._outbox: queue.Queue = queue.Queue()
        self._sock = None
        self._closed = False
        self._dial_failed = False
        self.replies: list[tuple[str, str]] = []  # (caption, worker's word), in arrival order
        self.connections = 0
        self._rid = 0
        self._rid_replies: dict[int, str] = {}
        self._preload_replies: dict[int, dict] = {}  # r6
        self._strict = False
        self._paused = False
        self.strict_on = False
        self._sender = threading.Thread(target=self._send_loop, name='encode-channel-send', daemon=True)
        self._sender.start()

    # -- the router side ----------------------------------------------------------------------------------------
    def state(self, caption: str) -> str | None:
        with self._cv:
            return self._state_locked(caption)

    def submit(self, session_id: Any, caption: str, *, force: bool = False) -> bool:
        """Queue an encode request for `caption`; True if one was queued."""
        try:
            with self._cv:
                if self._closed:
                    return False
                if not force and self._state_locked(caption) in (ENCODE_READY, ENCODE_PENDING):
                    return False
                self._set_locked(caption, ENCODE_PENDING)
            self._outbox.put((session_id, caption))
            return True
        except Exception:  # noqa: BLE001 - the call then goes to FLUX as before
            logger.exception(f'encode-channel: session={session_id} not submitted')
            return False

    def wait(self, caption: str, timeout: float) -> str | None:
        with self._cv:
            self._cv.wait_for(lambda: self._state_locked(caption) != ENCODE_PENDING, timeout=max(0.0, timeout))
            return self._state_locked(caption)

    def check(self, caption: str, timeout: float) -> str | None:
        """r4: the worker's state of `caption` now (it queues the encode if needed), or None if it did not answer in
        `timeout` s. Never raises."""
        try:
            with self._cv:
                if self._closed:
                    return None
                self._rid += 1
                rid = self._rid
                if self._state_locked(caption) != ENCODE_READY:
                    self._set_locked(caption, ENCODE_PENDING)
            self._outbox.put(('check', rid, caption))
            with self._cv:
                self._cv.wait_for(lambda: rid in self._rid_replies or self._closed, timeout=max(0.0, timeout))
                return self._rid_replies.pop(rid, None)
        except Exception:  # noqa: BLE001 - no answer: the caller holds
            logger.exception('encode-channel: check failed')
            return None

    def preload(self, captions: list[str], timeout: float) -> dict | None:
        """r6: see the class doc. Blocks up to `timeout` s; never raises."""
        try:
            with self._cv:
                if self._closed:
                    return None
                self._rid += 1
                rid = self._rid
            self._outbox.put(('preload', rid, [str(c) for c in captions]))
            with self._cv:
                self._cv.wait_for(lambda: rid in self._preload_replies or self._closed, timeout=max(0.0, timeout))
                reply = self._preload_replies.pop(rid, None)
                if reply is not None:
                    for caption in reply.get('ready') or ():
                        self._set_locked(caption, ENCODE_READY)
            return reply
        except Exception:  # noqa: BLE001 - no preload: the captions encode on demand as before
            logger.exception('encode-channel: preload failed')
            return None

    def request(self, op: str) -> None:
        """r5, log only: ask the worker for `mem` (the backend's torch memory figures) or `empty_cache`; the answer is
        logged as a `memory: flux ...` line. Never blocks, never raises."""
        if op in ('mem', 'empty_cache'):
            self._outbox.put(('op', op))

    def pause(self) -> None:
        """r4: while the backend restarts, send nothing (a submit then is unknown) and drop the connection."""
        with self._cv:
            self._paused = True
            sock, self._sock = self._sock, None
        if sock is not None:
            _close_quietly(sock)
        self._forget_pending('paused (backend restarting)')

    def resume(self) -> None:
        with self._cv:
            self._paused = False

    def enable_strict(self) -> None:
        """r4: no in-call encode in the backend from now on (sent now and on every new connection)."""
        with self._cv:
            self._strict = True
        self._outbox.put(('strict',))

    @property
    def dial_failed(self) -> bool:
        return self._dial_failed

    def reset_states(self) -> None:
        """Forget every caption state (stage-src-s2suite-v4-guard fix 4: a restarted backend has an empty caption
        cache, so a caption it reported ready earlier is no longer ready)."""
        with self._cv:
            n = len(self._states)
            self._states.clear()
            self._cv.notify_all()
        logger.warning(f'encode-channel: {n} caption state(s) forgotten (backend restarted)')

    def close(self) -> None:
        with self._cv:
            self._closed = True
            sock, self._sock = self._sock, None
        self._outbox.put(None)
        if sock is not None:
            _close_quietly(sock)

    # -- states -----------------------------------------------------------------------------------------------------
    def _state_locked(self, caption: str) -> str | None:
        entry = self._states.get(caption)
        if entry is None:
            return None
        state, since = entry
        if state == ENCODE_PENDING and self._clock() - since > self._ttl:
            logger.warning(f'encode-channel: caption={caption[:80]!r} pending for over {self._ttl:g} s; unknown')
            self._set_locked(caption, ENCODE_UNKNOWN)
            return ENCODE_UNKNOWN
        return state

    def _set_locked(self, caption: str, state: str) -> None:
        self._states[caption] = (state, self._clock())
        self._cv.notify_all()

    def _forget_pending(self, why: str) -> None:
        with self._cv:
            lost = [c for c, (s, _) in self._states.items() if s == ENCODE_PENDING]
            for c in lost:
                self._set_locked(c, ENCODE_UNKNOWN)
        if lost:
            logger.warning(f'encode-channel: {why}; {len(lost)} pending caption(s) now unknown')

    # -- the connection ---------------------------------------------------------------------------------------------
    def _send_loop(self) -> None:
        while True:
            item = self._outbox.get()
            if item is None:
                return
            if item[0] == 'op':  # r5
                caption = None
                line = (json.dumps({'op': item[1]}) + '\n').encode()
            elif item[0] == 'strict':  # r4
                caption = None
                line = (json.dumps({'op': 'strict'}) + '\n').encode()
            elif item[0] == 'preload':  # r6
                caption = None
                line = (json.dumps({'op': 'preload', 'captions': item[2], 'rid': item[1]}) + '\n').encode()
            elif item[0] == 'check':  # r4
                _, rid, caption = item
                line = (json.dumps({'op': 'submit', 'caption': caption, 'rid': rid}) + '\n').encode()
            else:
                session_id, caption = item
                line = (json.dumps({'op': 'submit', 'caption': caption, 'session': str(session_id)}) + '\n').encode()
            sent = False
            for _ in (1, 2):  # a connection the worker closed meanwhile fails the first send: dial once more
                sock = self._ensure()
                if sock is None:
                    break
                try:
                    sock.sendall(line)
                    sent = True
                    break
                except OSError as e:
                    self._drop(sock, f'send failed ({type(e).__name__}: {e})')
            if not sent and caption is not None:
                with self._cv:
                    if self._state_locked(caption) == ENCODE_PENDING:
                        self._set_locked(caption, ENCODE_UNKNOWN)

    def _ensure(self):
        import socket
        import threading

        with self._cv:
            if self._closed or self._paused:
                return None
            if self._sock is not None:
                return self._sock
        try:
            sock = socket.create_connection(self.address, timeout=self._connect_timeout)
            sock.settimeout(None)
        except OSError as e:
            if not self._dial_failed:
                logger.warning(f'encode-channel: cannot reach the encode worker on port {self.address[1]} '
                               f'({type(e).__name__}: {e})')
            self._dial_failed = True
            return None
        with self._cv:
            if self._closed:
                _close_quietly(sock)
                return None
            self._sock = sock
            self.connections += 1
        self._dial_failed = False
        logger.info(f'encode-channel: connected to the encode worker on port {self.address[1]}')
        threading.Thread(target=self._read_loop, args=(sock,), name='encode-channel-read', daemon=True).start()
        if self._strict:  # r4: a new connection may be a restarted backend, which starts with strict off
            try:
                sock.sendall((json.dumps({'op': 'strict'}) + '\n').encode())
            except OSError as e:
                self._drop(sock, f'strict send failed ({type(e).__name__}: {e})')
                return None
        return sock

    def _read_loop(self, sock) -> None:
        why = 'connection closed by the worker'
        try:
            for raw in sock.makefile('rb'):
                try:
                    reply = json.loads(raw)
                    if reply.get('op') in ('mem', 'empty_cache'):  # r5, log only
                        logger.info('memory: flux ' + ' '.join(f'{k}={v}' for k, v in reply.items() if k != 'op')
                                    + ('' if reply['op'] == 'mem' else ' (after empty_cache)'))
                        continue
                    if reply.get('op') == 'preload':  # r6
                        logger.info(f'encode-channel: preload requested={reply.get("requested")} '
                                    f'ready={len(reply.get("ready") or ())} failed={len(reply.get("failed") or {})} '
                                    f'ms={reply.get("ms")}' + (f' error={reply["error"]}' if 'error' in reply else ''))
                        with self._cv:
                            if reply.get('rid') is not None:
                                self._preload_replies[int(reply['rid'])] = reply
                            self._cv.notify_all()
                        continue
                    if reply.get('op') == 'strict':  # r4
                        self.strict_on = reply.get('state') == 'on'
                        logger.info(f'encode-channel: worker strict {reply.get("state")}')
                        continue
                    caption, word = reply['caption'], str(reply.get('state'))
                except Exception:  # noqa: BLE001
                    logger.warning(f'encode-channel: unreadable reply {raw[:120]!r}')
                    continue
                self.replies.append((caption, word))
                state = _WORKER_STATES.get(word, ENCODE_UNKNOWN)
                with self._cv:
                    if caption is not None:
                        self._set_locked(caption, state)
                    if reply.get('rid') is not None:
                        self._rid_replies[int(reply['rid'])] = state
                        if len(self._rid_replies) > 256:  # answers nobody waits for any more
                            for k in sorted(self._rid_replies)[:128]:
                                del self._rid_replies[k]
                        self._cv.notify_all()
                extra = ''.join(f' {k}={reply[k]}' for k in ('ms', 'batch', 'reason') if k in reply)
                logger.info(f'encode-channel: caption={caption[:80]!r} {word}{extra}')
        except OSError as e:
            why = f'read failed ({type(e).__name__}: {e})'
        self._drop(sock, why)

    def _drop(self, sock, why: str) -> None:
        with self._cv:
            current = self._sock is sock
            if current:
                self._sock = None
            closed = self._closed
        _close_quietly(sock)
        if current and not closed:
            self._forget_pending(why)


def _close_quietly(sock) -> None:
    import socket

    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    try:
        sock.close()
    except OSError:
        pass
