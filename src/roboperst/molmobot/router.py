"""One Positronic server that routes each session to one of two DROID models by its instruction.

The route rule (`--model.route_rule`) picks which instructions go to stock MolmoAct2-DROID (`droid_3cam`, 10 flow
steps); every other instruction goes to MolmoBot-DROID.

- `open_close` (default, router v1): an instruction that starts with `open` or `close`.
- `open_close_next_to` (router v2): also any instruction with the words `next to`. On the leaderboard these are the
  16 `Pick up … and place it next to …` episodes, where stock beat MolmoBot locally (lbcal 4/16 against 0/16).
- `close_next_to` (open-on-MolmoBot probe, 2026-11-07): `close …` and `next to` go to stock; `open …` goes to
  MolmoBot like every other instruction.
- `close_next_to_flux` (stage-2 prototype, 2026-11-09): the same split, but `close …` and `next to` go to FLUX 3
  Action DROID (`flux3`, BFL's policy in its own interpreter, see `positronic.vendors.flux3_action`) instead of
  stock MolmoAct2, which is then not loaded. Serve it with the `droid_flux` command, whose codec writes the FLUX
  request fields next to MolmoBot's (the `droid` codec writes MolmoAct2's instead).
- `suite_flux` (stage-2 image, 2026-11-09): sessions from RoboLab-120 all go to FLUX 3 Action; MolmoSpaces sessions
  (and sessions whose suite is unknown) follow `close_next_to_flux`. The suite comes from `roboperst.molmobot.suite`
  (request descriptor, then frame shape, then camera count). Serve it with `droid_flux_suite`, whose FLUX fields
  use both exteriors (left shoulder -> exterior_1, right -> exterior_2) when a RoboLab request has two.
  stage2-suite-v2 (fix 2d): a `robot` session (a descriptor that names neither simulator: the finale's real robot)
  is routed as RoboLab: FLUX for every prompt, both exteriors, never sped up (`play_speed` is MolmoBot's only).

The leaderboard has only `open …`, `close …` and `pick …` instructions, so the rules need no other words.

`--pipeline.schedule=rtc` declares positronic's real-time-chunking schedule instead of `ChunkedSchedule` (see
`DeclaredRTCSchedule` and docs/rtc-adoption.md); `--pipeline.rtc_call_after_sec` sets its call interval.

`--pipeline.schedule=aligned --pipeline.lead_sec=L` with `--model.lead_skip_steps=round(L * 15)` is the
version-safe fallback: a `ChunkedSchedule` with a constant inference lead (wire `chunked_schedule` v3, which
positronic 0.4.2 already builds) plus a server-side skip of the actions that are due before the answer lands.

Both models use the same client stack (`ChunkedSchedule` at 15 Hz, images bounded to 640 × 640) and the same
action codec (7 absolute joints and a grip), so the session meta does not depend on the route. The two
observation codecs run in parallel and write disjoint keys; each model reads only its own keys. The route is
fixed on the first call of a session.

    python -m roboperst.molmobot.router                      # MolmoBot exterior = image.exterior
    python -m roboperst.molmobot.router droid_exterior_2     # MolmoBot exterior = image.exterior_2
    python -m roboperst.molmobot.router droid --model.route_rule=open_close_next_to --model.execute_steps=16  # v2

Environment: as for `roboperst.molmobot.server`, plus `MOLMOACT2_HF_REPO` (else the base image's `MOLMOACT2_MODEL`,
else `allenai/MolmoAct2-DROID`) for the stock model, which loads from the HF cache of the base image.
For `droid_flux`: `FLUX_PYTHON` (BFL's interpreter, default `/opt/flux-action/.venv/bin/python`) and
`FLUX_POLICY_REPO` / `FLUX_POLICY_REVISION` / `FLUX_POLICY_SUBFOLDER`, as in the FLUX 3 Action image. The backend
inherits this process's environment (`HF_HOME`, `HF_HUB_OFFLINE`, `FLUX3_*`).

    python -m roboperst.molmobot.router droid_flux --model.execute_steps=16 --model.compile_head=inductor ...
"""

import collections
import collections.abc as cabc
import functools
import logging
import os
import re
import threading
import time
from typing import Any

import configuronic as cfn
from pimm.logging import init_logging
from positronic import keys
from positronic.cfg import codecs
from positronic.offboard.server import serve
from positronic.offboard.server_utils import warmup
from positronic.offboard.spec import Model, PolicyDeployment
from positronic.policy import Codec, Sequential
from positronic.policy.codecs import ACTION, ResizeMode, TransformImages
from positronic.policy.processors import ChunkedSchedule, ConstantDuration
from positronic.vendors import molmoact2
from positronic.vendors.molmoact2 import codecs as ma_codecs

from roboperst import molmobot as mb
from roboperst.molmobot import codecs as mb_codecs
from roboperst.molmobot.gpulock import serve_priority
from roboperst.molmobot.model import MolmoBotModel, warm_compiled_head
from roboperst.molmobot.model import warm_observation as mb_warm_observation
from roboperst.molmobot.stall import STALL_KICKS

logger = logging.getLogger(__name__)

MOLMOBOT = 'molmobot'
MOLMOACT2 = 'molmoact2'
FLUX3 = 'flux3'
_OPEN_CLOSE = re.compile(r'\s*(open|close)\b', re.IGNORECASE)  # matched at the start
# Stage2-suite-v2 fix 2f (fork-2's generalisation audit, 10 Nov): `close` and `next to` widened to paraphrases a
# hidden task may use. A close prompt starts with "close" or "shut" (after punctuation or a "please"), or pushes or
# slides something "closed"; a next-to prompt says "next to", "next-to" or "beside". Both are searched anywhere.
# None of the 320 board prompts changes route (a test checks it). The stage-1 rules `open_close` and
# `open_close_next_to` keep their patterns (`_OPEN_CLOSE`, `_NEXT_TO_V1`): `suite_flux` reads neither.
_CLOSE = re.compile(r'^\W*(?:please\s+)?(?:close|shut)\b|\b(?:push|slide)\b.*\bclosed\b', re.IGNORECASE)
_NEXT_TO = re.compile(r'\bnext[\s-]+to\b|\bbeside\b', re.IGNORECASE)
_NEXT_TO_V1 = re.compile(r'\bnext\s+to\b', re.IGNORECASE)  # searched anywhere
ROUTE_RULES = {
    'open_close': 'open|close -> molmoact2, else molmobot',
    'open_close_next_to': 'open|close|next to -> molmoact2, else molmobot',
    'close_next_to': 'close|next to -> molmoact2, else molmobot',
    'close_next_to_flux': 'close|next to -> flux3, else molmobot',
    'suite_flux': 'robolab|robot -> flux3; molmo_spaces/unknown: close|next to -> flux3, else molmobot',
    # r6 (27 Nov, coordinator's order): fork-2's prompt-level lab rule (`lab_rule.lab_route`) for MolmoSpaces sessions
    'suite_flux_lab': 'robolab|robot -> flux3; molmo_spaces/unknown: lab_rule (close, FLUX families -> flux3; open, '
                      'pick, into a receptacle -> molmobot)',
}
# The rules that read the session's suite (`roboperst.molmobot.suite`).
SUITE_RULES = ('suite_flux', 'suite_flux_lab')
# The second model each rule routes to (the first is always MolmoBot).
RULE_TARGET = {'open_close': MOLMOACT2, 'open_close_next_to': MOLMOACT2, 'close_next_to': MOLMOACT2,
               'close_next_to_flux': FLUX3, 'suite_flux': FLUX3, 'suite_flux_lab': FLUX3}

DEFAULT_CHECKPOINT = os.environ.get('MOLMOBOT_CHECKPOINT', '/opt/molmobot/MolmoBot-DROID-bf16')
# The base image sets MOLMOACT2_MODEL for its own server; use the same weights.
DEFAULT_HF_REPO = os.environ.get('MOLMOACT2_HF_REPO') or os.environ.get('MOLMOACT2_MODEL', 'allenai/MolmoAct2-DROID')
# FLUX 3 Action, as the FLUX image's entrypoint passes it (repo id + revision + subfolder, read from HF_HOME offline).
DEFAULT_FLUX_PYTHON = os.environ.get('FLUX_PYTHON', '/opt/flux-action/.venv/bin/python')
DEFAULT_FLUX_CHECKPOINT = os.environ.get('FLUX_POLICY_REPO', 'black-forest-labs/flux-3-action-droid')
DEFAULT_FLUX_REVISION = os.environ.get('FLUX_POLICY_REVISION') or None
DEFAULT_FLUX_SUBFOLDER = os.environ.get('FLUX_POLICY_SUBFOLDER') or None
# The public RoboLab-120 instructions (default phrasing) for the FLUX caption warm-up of `suite_flux`.
DEFAULT_WARM_TASKS_ROBOLAB = os.environ.get('MOLMOBOT_WARM_TASKS_ROBOLAB') or None
# FLUX's caption cache holds 256 contexts and clears them all when a new batch would overflow it; the warm-up
# leaves room for captions it does not know (other phrasings, unknown MolmoSpaces instructions).
FLUX_CAPTION_CACHE = 256
# Stage-2 latency fix 2c: the bound on one FLUX call after the warm-up (`roboperst.molmobot.flux_client`; kept here
# as a literal so that this module imports without the FLUX vendor package; a test checks the two agree).
FLUX_CALL_TIMEOUT_SEC = 12.0
FLUX_WARM_CAPTION_CAP = 200
# Stage-2 latency fix 2a: the launcher that runs BFL's backend with the `encode_only` request (BFL's interpreter runs
# it with -P, so this directory is not on its path), and how long one request may take (`flux_client.EncodeAhead`).
FLUX_BACKEND_LAUNCHER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'flux_backend.py')
FLUX_ENCODE_AHEAD_TIMEOUT_SEC = 8.0
# Stage2-suite-v3-hold. 3a: the caption encoder's form in the launcher (`flux_backend.EncoderForm`). 3c: the encode
# worker's captions per encoder call. 3b: how long a FLUX call waits for its caption's context before it queues for
# the GPU (B_ctx), the bound on the whole call from its arrival (H), the least time worth a FLUX call, and the hold
# chunk's length when the session has had no FLUX answer yet (FLUX answers 32 actions).
FLUX_TE_MODES = ('bf16', 'stream', 'resident')
FLUX_ENCODE_BATCH = 4
FLUX_HOLD_WAIT_SEC = 8.0
# H: the answer must reach the evaluator within 12 s (the pass line; 15 s is the rule), so the server-side bound
# leaves 0.5 s for the transport and the codecs (VM block r1: a hold decided after a 4.3 s lock wait answered at 12.34 s).
FLUX_HOLD_DEADLINE_SEC = 11.5
FLUX_HOLD_MIN_CALL_SEC = 1.0
# A hold answered without the lock (`lock_budget`) needs this long for the codecs and the send.
FLUX_HOLD_LOCK_MARGIN_SEC = 0.3
FLUX_CHUNK = 32
# stage-src-s2suite-v4-guard: a MolmoBot hold before the session's first answer (the image's execute_steps).
MOLMOBOT_HOLD_CHUNK = 16
HOLD_CHUNK_MAX = 64  # a hold is never longer (its length comes from the session's last answer)
# The hold causes of r3's FLUX hold path (`flux_hold_cause`), logged with r3's `flux hold:` line.
FLUX_HOLD_CAUSES = ('encode_pending', 'encode_failed', 'no_time', 'lock_wait', 'flux_error', 'flux_down',
                    'encode_unknown')
# r4 (strict encode, stage-src-s2suite-v4-guard): a FLUX call never encodes text under the GPU lock. The worker's
# ahead table (`flux_backend --encode-table`), up from 16: 64 contexts of (1, L, 20480) fp32 at L = 80-160 (prompt
# cap 300) are 0.4-0.8 GB of CPU RAM at most, and entries leave the table when used. The in-lock check's bound
# (`EncodeChannel.check`, a local socket round trip). A caption not ready for this long while the worker is
# unreachable or its encode never ends restarts the backend (once, as a dead backend is).
FLUX_STRICT_ENCODE_TABLE = 64
ENCODE_STATE_READY = 'ready'  # `flux_client.ENCODE_READY` (flux_client is imported lazily; a test checks the value)
FLUX_CHECK_TIMEOUT_SEC = 0.25
# r6: the start-up pre-encode (`flux_preload`) waits at most this long for the worker's reply (115 RoboLab captions
# in batches of 4 take about 3 min on the L4 VM's CPU); the public RoboLab-120 captions shipped next to this file.
FLUX_PRELOAD_TIMEOUT_SEC = 1200.0
PACKAGED_WARM_TASKS_ROBOLAB = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'warm_tasks_robolab.json')
# r6: the molmo.lab_v5 prompts of our own v5 run, preloaded as MolmoSpaces captions under `suite_flux_lab`.
PACKAGED_WARM_TASKS_LAB = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'warm_tasks_lab_v5.json')
FLUX_CAPTION_STUCK_SEC = 60.0


def cap_prompt(text: Any, cap: int) -> Any:
    """`text` cut to `cap` characters at a word boundary (stripped), or `text` itself (the same object) when it is not a
    string, `cap` is 0, or it is short enough."""
    if not cap or not isinstance(text, str) or len(text) <= cap:
        return text
    cut = text[:cap]
    if ' ' in cut and not text[cap].isspace():
        cut = cut[:cut.rindex(' ')]
    return cut.rstrip()


def flux_hold_cause(reason: str) -> str:
    """The cause of an r3 FLUX hold from its logged reason."""
    for prefix, cause in (('encode pending', 'encode_pending'), ('encode failed', 'encode_failed'),
                          ('encode unknown', 'encode_unknown'), ('encode none', 'encode_unknown'),
                          ('encode no answer', 'encode_unknown'),
                          ('no time left', 'no_time'), ('lock wait', 'lock_wait'), ('flux down', 'flux_down')):
        if reason.startswith(prefix):
            return cause
    return 'flux_error'


def route(task: str, rule: str = 'open_close', suite: str | None = None) -> str:
    """The model for a session's first instruction. Only `suite_flux` reads `suite` (`roboperst.molmobot.suite`)."""
    if rule not in ROUTE_RULES:
        raise ValueError(f'unknown route rule {rule!r}, expected one of {sorted(ROUTE_RULES)}')
    task = task or ''
    if rule in SUITE_RULES and suite in ('robolab', 'robot'):
        return FLUX3
    if rule == 'suite_flux_lab':  # r6
        from roboperst.molmobot.lab_rule import MOLMOBOT as LAB_MOLMOBOT, lab_route

        return MOLMOBOT if lab_route(task)[0] == LAB_MOLMOBOT else FLUX3
    if rule in ('close_next_to', 'close_next_to_flux', 'suite_flux'):
        return RULE_TARGET[rule] if _CLOSE.search(task) or _NEXT_TO.search(task) else MOLMOBOT
    if _OPEN_CLOSE.match(task) or (rule == 'open_close_next_to' and _NEXT_TO_V1.search(task)):
        return MOLMOACT2
    return MOLMOBOT


class RouterModel(Model):
    """Two loaded models; each session goes to the one that `route` picks from its first instruction."""

    def __init__(self, models: dict[str, Model], route_rule: str = 'open_close', lead_skip_steps: int = 0,
                 encode_ahead: Any = None, encode_channel: Any = None, hold: bool = False,
                 hold_wait: float = FLUX_HOLD_WAIT_SEC, hold_deadline: float = FLUX_HOLD_DEADLINE_SEC,
                 clock=time.monotonic, guard: bool = False, flux_restart: Any = None, prompt_cap: int = 0,
                 strict_encode: bool = False, mem_log_sec: float = 0.0, idle_release: bool = False,
                 fresh_submit: bool = False):
        route('', route_rule)  # fail at start on an unknown rule, not on the first session
        target = RULE_TARGET[route_rule]
        if set(models) != {MOLMOBOT, target}:
            raise ValueError(f'RouterModel with rule {route_rule!r} needs the models {MOLMOBOT!r} and {target!r}, '
                             f'got {sorted(models)}')
        if lead_skip_steps < 0:
            raise ValueError(f'lead_skip_steps must be >= 0, got {lead_skip_steps}')
        self._models = models
        self._rule = route_rule
        self._skip = int(lead_skip_steps)
        self._routes: dict[str, str] = {}
        self._session_calls: dict[str, int] = {}
        self._target = target
        self.calls = {MOLMOBOT: 0, target: 0}
        # 2a: `flux_client.EncodeAhead` (or None): a FLUX session's caption is sent for encoding before its first
        # call waits for the GPU lock (`prepare`).
        self._encode_ahead = encode_ahead
        self._prepared: set[str] = set()
        # 3c: `flux_client.EncodeChannel` (or None), in place of `encode_ahead` when both are given. 3b: the hold path
        # (`_flux_held`), off by default.
        if hold and not 0 < hold_wait < hold_deadline:
            raise ValueError(f'the hold needs 0 < hold_wait < hold_deadline, got {hold_wait}, {hold_deadline}')
        self._channel = encode_channel
        self._hold = bool(hold)
        self._hold_wait, self._hold_deadline = float(hold_wait), float(hold_deadline)
        self._clock = clock
        self._received: dict[str, float] = {}
        self._captions: dict[str, str] = {}
        self._last_grip: dict[str, float] = {}
        self._chunk_len: dict[str, int] = {}
        self._forced: dict[str, tuple[str, float]] = {}  # session -> (reason, elapsed): hold decided before the lock
        self.holds: collections.Counter = collections.Counter()  # per session, while it lasts
        self.hold_count = 0
        # MOLMOBOT_LOG_CALL_SEC=<s>: log every call slower than <s> (0 logs all); unset: no per-call logging.
        log_call = os.environ.get('MOLMOBOT_LOG_CALL_SEC')
        self._log_call_sec = float(log_call) if log_call else None
        # stage-src-s2suite-v4-guard (`roboperst.molmobot.guard`): off by default (stage r3 exactly).
        self._guard = bool(guard)
        self._flux_restart = flux_restart  # () -> a new, warmed FLUX model; at most one restart (fix 4)
        if prompt_cap < 0:
            raise ValueError(f'prompt_cap must be >= 0, got {prompt_cap}')
        self._prompt_cap = int(prompt_cap)  # both routes' prompt cut to this many characters (guard only); 0 = off
        self._flux_state = 'up'  # 'up', 'restarting', 'failed'
        self.flux_restarts = 0
        self.hold_causes: dict[str, collections.Counter] = {}
        self._known_joints: dict[str, Any] = {}
        # r3: the float dtype of the session's answers. positronic's episode recorder fixes each signal's dtype at its
        # first value, so a hold must keep it (MolmoBot answers float64, FLUX float32).
        self._answer_dtype: dict[str, Any] = {}
        # r3, range policy (a): answers with a joint beyond the Panda-FR3 limits, logged and counted, never held.
        self.limit_events: collections.Counter = collections.Counter()
        self._warned: dict[str, set] = {}
        self._session_calls_total: dict[str, int] = {}
        self._restart_lock = threading.Lock()
        # r4: no FLUX call encodes text under the GPU lock (needs the hold and the encode channel). Off by default.
        self._strict = bool(strict_encode) and self._hold and self._channel is not None
        # r6: a new FLUX session asks the worker again even for a caption marked ready here, because BFL's context
        # cache may have evicted it since (LRU, `flux_action/ctx_cache.py`); the worker answers `ready` at once for a
        # cached caption and counts that as a use, and otherwise queues the encode before the first call.
        self._fresh_submit = bool(fresh_submit) and self._channel is not None
        if strict_encode and not self._strict:
            raise ValueError('strict_encode needs the FLUX hold and the encode channel')
        self._not_ready_since: dict[str, float] = {}  # caption -> first time a call found it not ready
        self.strict_counts: collections.Counter = collections.Counter()
        # r5, log only: GPU memory every `mem_log_sec` s (0: off), this process's torch figures and the FLUX backend's
        # (asked over the encode channel); `idle_release`: empty both CUDA caches when the last live session ends.
        if mem_log_sec < 0:
            raise ValueError(f'mem_log_sec must be >= 0, got {mem_log_sec}')
        self._mem_log_sec = float(mem_log_sec)
        self._idle_release = bool(idle_release)
        self.idle_releases = 0
        if self._mem_log_sec > 0:
            threading.Thread(target=self._mem_loop, name='memory-log', daemon=True).start()

    def __call__(self, obs: dict[str, Any], *, session_id: str) -> Any:
        if self._guard:
            return self._guarded_call(obs, session_id)
        name = self._routes.get(session_id)
        if name is None:
            suite = obs.get(mb.SUITE)
            name = route(obs.get(mb.TASK) or obs.get(molmoact2.TASK) or '', self._rule, suite)
            self._routes[session_id] = name
            tag = (f' suite={suite} evidence={obs.get(mb.SUITE_EVIDENCE)} {obs.get(mb.SUITE_INPUTS, "")}'.rstrip()
                   if suite is not None else '')
            logger.info(f'Session {session_id} -> {name}{tag}')
            self._log_episode_key(obs, session_id, name)
        self.calls[name] += 1
        n = self._session_calls.get(session_id, 0) + 1
        self._session_calls[session_id] = n
        if self._log_call_sec is None:
            return self._skip_lead(self._call(name, obs, session_id), n)
        t0 = time.monotonic()
        out = self._call(name, obs, session_id)
        dt = time.monotonic() - t0
        if dt >= self._log_call_sec:
            logger.info(f'call_sec route={name} session={session_id} n={self.calls[name]} sec={dt:.3f}')
        return self._skip_lead(out, n)

    @staticmethod
    def _log_episode_key(obs: dict[str, Any], session_id: str, name: str) -> None:
        """Log only (ported from v36skccam): one line per session with its prompt and first-call UTC time, so a board
        session can be mapped to its episode afterwards. Reads `obs`, changes nothing, and never fails the call."""
        try:
            t = time.time()
            utc = time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime(t)) + f'.{int(t % 1 * 1000):03d}Z'
            prompt = obs.get(mb.TASK) or obs.get(molmoact2.TASK) or ''
            logger.info(f'episode key: session={session_id} first_call_utc={utc} route={name} prompt={prompt!r}')
        except Exception as e:  # noqa: BLE001 - logging must not fail the session
            logger.warning(f'episode key: session={session_id} not logged ({e!r})')

    def _call(self, name: str, obs: dict[str, Any], session_id: str) -> Any:
        if name == FLUX3 and self._hold:
            return self._flux_held(obs, session_id)
        return self._models[name](obs, session_id=session_id)

    # -- 3b: the hold path ------------------------------------------------------------------------------------------
    def _flux_held(self, obs: dict[str, Any], session_id: str) -> Any:
        """A FLUX call that never answers with an error and never runs past the hold deadline (fix 3b).

        The clock starts when the call arrived (`prepare`). The caption's context, as the encode channel reports it:
        failed -> ask again and hold; still pending (the wait in `before_lock` ran out) -> hold. Otherwise the call goes
        to FLUX bounded by what is left of `hold_deadline`; less than `FLUX_HOLD_MIN_CALL_SEC` left, a timeout, a
        closed connection or any other failure -> hold. A late FLUX answer is never read: the client closes the
        connection when it gives up (`flux_client.BoundedRoboarenaClient`).
        """
        now = self._clock()
        t0 = self._received.pop(session_id, now)
        forced = self._forced.pop(session_id, None)
        if forced is not None:  # decided before the lock (`hold_now`, or the lock wait ran out): answered without it
            return self._hold_chunk(obs, session_id, forced[0], forced[1])
        caption = self._captions.get(session_id)
        if self._channel is not None and caption is not None:
            from roboperst.molmobot.flux_client import ENCODE_FAILED, ENCODE_PENDING

            state = self._channel.state(caption)
            if state == ENCODE_FAILED:
                self._channel.submit(session_id, caption, force=True)
                return self._hold_chunk(obs, session_id, 'encode failed', now - t0)
            if state == ENCODE_PENDING:
                return self._hold_chunk(obs, session_id, 'encode pending', now - t0)
        left = self._hold_deadline - (now - t0)
        if left < FLUX_HOLD_MIN_CALL_SEC:
            return self._hold_chunk(obs, session_id, f'no time left ({left:.3f} s)', now - t0)
        strict_caption = None
        if self._strict:  # r4: the exact caption FLUX will send, checked with the worker now, inside the lock
            strict_caption = str(obs.get(FLUX_FIELDS[5]) or '')
            if self._captions.get(session_id) != strict_caption:
                if session_id in self._captions:
                    logger.warning(f'strict encode: session={session_id} caption differs from the submitted one; '
                                   f'checking the one FLUX sends')
                self._captions[session_id] = strict_caption
            word = self._channel.check(strict_caption, min(FLUX_CHECK_TIMEOUT_SEC, max(0.0, left - 1.0)))
            if word != ENCODE_STATE_READY:
                self.strict_counts['in_lock_not_ready'] += 1
                self._note_not_ready(strict_caption)
                return self._hold_chunk(obs, session_id, f'encode {word or "no answer"} (checked in the lock)',
                                        self._clock() - t0)
            self._not_ready_since.pop(strict_caption, None)
            left = self._hold_deadline - (self._clock() - t0)
        model = self._models[FLUX3]
        call_within = getattr(model, 'call_within', None)
        try:
            if call_within is None:
                out = model(obs, session_id=session_id)
            else:
                out = call_within(obs, session_id=session_id, seconds=left)
        except Exception as e:  # noqa: BLE001 - every failure of the call holds instead of failing the session
            reason = f'{type(e).__name__}: {str(e)[:160]}'
            if strict_caption is not None:  # r4: e.g. the backend's strict miss; ask the worker again
                self.strict_counts['flux_error_resubmit'] += 1
                self._channel.submit(session_id, strict_caption, force=True)
            return self._hold_chunk(obs, session_id, reason, self._clock() - t0)
        self._remember(session_id, out)
        return out

    # -- stage-src-s2suite-v4-guard ---------------------------------------------------------------------------------
    def _guarded_call(self, obs: dict[str, Any], session_id: str) -> Any:
        """`__call__` with the guard (fixes 1-4). On valid inputs the route, the model call and the answer are those of
        the unguarded path; every failure answers a hold chunk instead of an error.

        - A fault request (`guard.FAULTS`: a codec, the robot state, or the whole codec stack failed) on this session's
          route holds without calling the model. A fault of the other route's codec is ignored.
        - A call answered without the GPU lock (`force_hold`) never reaches a model.
        - A FLUX session while the backend is down (or restarting) holds; a dead backend is restarted once (fix 4).
        - An exception of the model call holds (an out-of-memory error also empties the CUDA cache); so does an answer
          `guard.check_chunk` rejects (fix 3).
        """
        from roboperst.molmobot import guard as g

        name = self._routes.get(session_id)
        if name is None:
            suite = obs.get(mb.SUITE)
            task = obs.get(mb.TASK) or obs.get(molmoact2.TASK) or ''
            name = route(task if isinstance(task, str) else str(task), self._rule, suite)
            self._routes[session_id] = name
            tag = (f' suite={suite} evidence={obs.get(mb.SUITE_EVIDENCE)} {obs.get(mb.SUITE_INPUTS, "")}'.rstrip()
                   if suite is not None else '')
            logger.info(f'Session {session_id} -> {name}{tag}')
            self._log_episode_key(obs, session_id, name)
        self.calls[name] += 1
        n = self._session_calls.get(session_id, 0) + 1
        self._session_calls[session_id] = n
        self._note_joints(session_id, obs)
        now = self._clock()
        t0 = self._received.get(session_id, now)
        faults = obs.get(g.FAULTS) or {}
        own = [p for p in ('image', 'state', 'codec', 'molmobot' if name == MOLMOBOT else 'flux3') if p in faults]
        if own:
            self._received.pop(session_id, None)
            self._forced.pop(session_id, None)
            cause = own[0] if own[0] in ('image', 'state', 'codec') else 'input'
            return self._guard_hold(obs, session_id, cause, f'{own[0]}: {faults[own[0]]}', elapsed=now - t0)
        if session_id in self._forced and name != FLUX3:  # answered without the lock: never run a model here
            reason, elapsed = self._forced.pop(session_id)
            self._received.pop(session_id, None)
            return self._guard_hold(obs, session_id, 'lock_free', reason, elapsed=elapsed)
        if name == FLUX3 and self._flux_down():
            self._forced.pop(session_id, None)
            self._received.pop(session_id, None)
            return self._guard_hold(obs, session_id, 'flux_down', f'flux backend {self._flux_state}',
                                    elapsed=now - t0, flux=True)
        if self._prompt_cap:
            obs = self._capped(obs, session_id, name)
        t_call, holds_before = time.monotonic(), self.hold_count
        try:
            out = self._call(name, obs, session_id)
        except Exception as e:  # noqa: BLE001 - fix 2: the episode goes on with a hold
            cause = 'oom' if g.is_oom(e) else 'exception'
            first = self._warn_once(session_id, f'{cause}:{type(e).__name__}')
            logger.warning(f'guard: session={session_id} route={name} model call failed: {g.short(e)}',
                           exc_info=first)
            if cause == 'oom':
                g.free_cuda()
            if name == FLUX3:
                self._flux_down()  # a dead backend is noticed (and restarted) now, not on the next call
            return self._guard_hold(obs, session_id, cause, g.short(e), elapsed=self._clock() - t0)
        dt = time.monotonic() - t_call
        if self._log_call_sec is not None and dt >= self._log_call_sec:
            logger.info(f'call_sec route={name} session={session_id} n={self.calls[name]} sec={dt:.3f}')
        held = self.hold_count != holds_before  # r3's FLUX holds are not re-checked
        bad = None if held else g.check_chunk(out)
        if bad is not None:
            return self._guard_hold(obs, session_id, bad[0], bad[1], elapsed=self._clock() - t0)
        if not held:
            over = g.limit_events(out)
            if over:  # policy (a): the answer goes out unchanged, as in r3
                self.limit_events[session_id] += 1
                logger.info(f'guard limit: session={session_id} route={name} call={n} '
                            f'joints={{{", ".join(f"{j}: {v:.3f}" for j, v in sorted(over.items()))}}} '
                            f'events={self.limit_events[session_id]}')
        if name != FLUX3:
            self._remember(session_id, out)
        return self._skip_lead(out, n)

    @property
    def tolerant_frames(self) -> bool:
        """`roboperst.molmobot.gpulock`: decode requests so that a broken frame is an image fault, not an error."""
        return self._guard

    def _capped(self, obs: dict[str, Any], session_id: str, name: str) -> dict[str, Any]:
        """The route's prompt cut to `prompt_cap` characters at a word boundary (switch, off by default): MolmoBot's
        `mb.TASK`, FLUX's `prompt`. A very long prompt can neither recompile MolmoBot's compiled head nor keep the FLUX
        backend's caption encoder busy for every session (fault-injection case 4). The route was fixed from the whole
        prompt; `prepare` sends the same cut caption to the encode channel."""
        key = mb.TASK if name == MOLMOBOT else FLUX_FIELDS[5]
        task = obs.get(key)
        cut = cap_prompt(task, self._prompt_cap)
        if cut is task:
            return obs
        if self._warn_once(session_id, 'prompt_cap'):
            logger.warning(f'guard: session={session_id} route={name} prompt cut from {len(task)} to {len(cut)} '
                           f'characters (prompt_cap={self._prompt_cap}; logged once per session)')
        return {**obs, key: cut}

    def _warn_once(self, session_id: str, what: str) -> bool:
        seen = self._warned.setdefault(session_id, set())
        if what in seen:
            return False
        seen.add(what)
        return True

    def _note_joints(self, session_id: str, obs: dict[str, Any]) -> None:
        """Keep the session's last finite measured joints, for a later hold whose request has none."""
        import numpy as np

        from roboperst.molmobot import guard as g

        for value in (obs.get(FLUX_FIELDS[0]), obs.get(g.HOLD_JOINTS),
                      None if obs.get(mb.STATE) is None else np.asarray(obs[mb.STATE]).reshape(-1)[:7]):
            if value is None:
                continue
            try:
                q = np.asarray(value, dtype=np.float64).reshape(-1)
            except Exception:  # noqa: BLE001
                continue
            if q.shape[0] == 7 and np.all(np.isfinite(q)):
                self._known_joints[session_id] = q
                return

    def _guard_hold(self, obs: dict[str, Any], session_id: str, cause: str, reason: str, *, elapsed: float,
                    flux: bool | None = None) -> list[dict[str, Any]]:
        """A hold chunk built from whatever the request gives (fixes 1-3): the measured joints (FLUX field, else the
        raw state of a fault request, else MolmoBot's state; a missing or non-finite entry from the session's last
        measured joints, else the ready pose) and the gripper the session last commanded (else the measured one, else
        open), as many actions as the session's last answer (32 on FLUX, 16 on MolmoBot before any). On valid FLUX
        inputs this is r3's FLUX hold exactly."""
        import numpy as np

        from roboperst.molmobot import guard as g
        from roboperst.molmobot.model import GRIPPER_QPOS_CLOSED

        mb_state = obs.get(mb.STATE)
        mb_joints = None if mb_state is None else np.asarray(mb_state, dtype=np.float32).reshape(-1)[:7]
        joints, filled = g.safe_joints([obs.get(FLUX_FIELDS[0]), obs.get(g.HOLD_JOINTS), mb_joints],
                                       self._known_joints.get(session_id))
        grip = self._last_grip.get(session_id)
        if grip is not None and not -0.5 <= grip <= 1.5:  # from an answer the check rejected
            grip = None
        if grip is None:
            for value, scale in ((obs.get(FLUX_FIELDS[1]), 1.0), (obs.get(g.HOLD_GRIP), 1.0),
                                 (None if mb_state is None else np.asarray(mb_state).reshape(-1)[7:8],
                                  1.0 / GRIPPER_QPOS_CLOSED)):
                try:
                    v = float(np.asarray(value, dtype=np.float32).reshape(-1)[0]) * scale if value is not None \
                        else float('nan')
                except Exception:  # noqa: BLE001
                    v = float('nan')
                if v == v and abs(v) != float('inf'):
                    grip = v if scale == 1.0 else float(np.float32(v))
                    break
            else:
                grip = 0.0
        if flux is None:
            flux = self._routes.get(session_id) == FLUX3
        dtype = self._answer_dtype.get(session_id)  # not `or`: a plain np.dtype is falsy (no fields)
        if dtype is None:
            dtype = np.dtype(np.float32 if flux else np.float64)
        if dtype == np.float32:  # r3's FLUX hold exactly
            row = np.append(joints.astype(np.float32), np.float32(grip)).astype(np.float32)
        else:  # the route's own dtype (MolmoBot: float64), so the recorded command keeps one dtype
            row = np.append(np.asarray(joints, dtype=np.float64), np.float64(grip)).astype(dtype)
        length = min(max(int(self._chunk_len.get(session_id, FLUX_CHUNK if flux else MOLMOBOT_HOLD_CHUNK)), 1),
                     HOLD_CHUNK_MAX)
        self.holds[session_id] += 1
        self.hold_count += 1
        self.hold_causes.setdefault(session_id, collections.Counter())[cause] += 1
        extra = f' filled={filled}' if filled else ''
        if flux and cause in FLUX_HOLD_CAUSES:  # r3's line, kept for the existing log readers
            logger.warning(f'flux hold: session={session_id} reason={reason} elapsed={elapsed:.3f} '
                           f'holds={self.holds[session_id]}{extra}')
        elif cause in ('input', 'state', 'codec', 'image') and not self._warn_once(session_id, f'hold:{cause}'):
            logger.debug(f'guard hold: session={session_id} cause={cause} reason={reason}')
        else:
            logger.warning(f'guard hold: session={session_id} route={self._routes.get(session_id)} cause={cause} '
                           f'reason={reason} elapsed={elapsed:.3f} holds={self.holds[session_id]}{extra}'
                           + (' (logged once per session)' if cause in ('input', 'state', 'codec', 'image') else ''))
        return [{ACTION: row.copy()} for _ in range(length)]

    def _flux_down(self) -> bool:
        """True while the FLUX backend is dead, restarting, or failed to restart (fix 4). A backend found dead is
        restarted once, in a background thread; FLUX sessions hold meanwhile (`hold_now`, `_guarded_call`)."""
        if self._flux_state != 'up':
            return True
        model = self._models.get(FLUX3)
        alive = getattr(model, 'alive', None)
        if alive is None:
            return False
        try:
            if alive():
                return False
        except Exception:  # noqa: BLE001
            logger.exception('guard: FLUX liveness check failed; treating the backend as up')
            return False
        with self._restart_lock:
            if self._flux_state != 'up':
                return True
            if self._flux_restart is None or self.flux_restarts >= 1:
                self._flux_state = 'failed'
                logger.error('guard: FLUX backend is dead and will not be restarted; FLUX sessions hold from now on')
                return True
            self._flux_state = 'restarting'
            self.flux_restarts += 1
        logger.error('guard: FLUX backend is dead; restarting it once in the background, FLUX sessions hold meanwhile')
        threading.Thread(target=self._restart_flux, name='flux-restart', daemon=True).start()
        return True

    def _restart_flux(self, kill_first: bool = False) -> None:
        t0 = time.monotonic()
        pause = getattr(self._channel, 'pause', None) if self._channel is not None else None
        if pause is not None:  # r4: no submit reaches the new worker before its warm-up is done
            pause()
        if kill_first:  # r4: an alive backend holds the port; stop it first
            try:
                self._models[FLUX3].close()
            except Exception:  # noqa: BLE001
                logger.warning('strict encode: closing the stuck FLUX backend failed', exc_info=True)
        try:
            new = self._flux_restart()
        except BaseException as e:  # noqa: BLE001
            logger.exception(f'guard: FLUX restart failed after {time.monotonic() - t0:.1f} s: {e!r}; '
                             f'FLUX sessions hold from now on')
            self._flux_state = 'failed'
            return
        old = self._models[FLUX3].replace(new)
        if not kill_first:
            try:
                old.close()
            except Exception:  # noqa: BLE001
                logger.warning('guard: closing the dead FLUX model failed', exc_info=True)
        if self._channel is not None:
            reset = getattr(self._channel, 'reset_states', None)
            if reset is not None:
                reset()
            resume = getattr(self._channel, 'resume', None)
            if resume is not None:
                resume()
        self._flux_state = 'up'
        logger.warning(f'guard: FLUX backend restarted in {time.monotonic() - t0:.1f} s; FLUX sessions resume')

    def _remember(self, session_id: str, out: Any) -> None:
        """The gripper this FLUX answer leaves commanded (its last action) and its length, for a later hold."""
        try:
            import numpy as np

            self._last_grip[session_id] = float(np.asarray(out[-1][ACTION], dtype=np.float64).reshape(-1)[7])
            self._chunk_len[session_id] = len(out)
            if self._guard:
                dtype = np.asarray(out[0][ACTION]).dtype
                if dtype.kind == 'f':
                    self._answer_dtype[session_id] = dtype
        except Exception:  # noqa: BLE001 - a later hold then uses the measured gripper and 32 actions
            logger.warning(f'flux hold: session={session_id} answer not understood; a hold would use the measured '
                           f'gripper')

    def _hold_chunk(self, obs: dict[str, Any], session_id: str, reason: str, elapsed: float) -> list[dict[str, Any]]:
        """Stand still: every action is this observation's joints and the gripper the robot holds now (the last one
        a FLUX answer commanded in this session, else the measured one), as many actions as FLUX's last answer
        (32 before the first). Built from the observation alone: no GPU, no lock, no backend."""
        if self._guard:
            return self._guard_hold(obs, session_id, flux_hold_cause(reason), reason, elapsed=elapsed, flux=True)
        import numpy as np

        joints = np.asarray(obs[FLUX_FIELDS[0]], dtype=np.float32).reshape(-1)[:7]
        grip = self._last_grip.get(session_id)
        if grip is None:
            grip = float(np.asarray(obs[FLUX_FIELDS[1]], dtype=np.float32).reshape(-1)[0])
        row = np.append(joints, np.float32(grip)).astype(np.float32)
        self.holds[session_id] += 1
        self.hold_count += 1
        logger.warning(f'flux hold: session={session_id} reason={reason} elapsed={elapsed:.3f} '
                       f'holds={self.holds[session_id]}')
        return [{ACTION: row.copy()} for _ in range(self._chunk_len.get(session_id, FLUX_CHUNK))]

    def before_lock(self, session_id: str, raw_obs: Any = None):
        """`roboperst.molmobot.gpulock`: what this call waits for before it queues for the GPU (fix 3b), or None.

        A FLUX session whose caption is still encoding waits until the encode ends or `hold_wait` after its arrival,
        whichever is first, in a worker thread, without the lock. None without the hold or the encode channel.
        """
        if not self._hold or self._channel is None:
            return None
        if self._strict:  # r4: any caption not ready (none, unknown, failed) is submitted now, then waited for
            if not self._is_flux(session_id, raw_obs) or self._flux_state != 'up':
                return None
            caption = self._flux_caption(session_id, raw_obs)
            if caption is None:
                return None
            from roboperst.molmobot.flux_client import ENCODE_PENDING, ENCODE_READY

            state = self._channel.state(caption)
            if state == ENCODE_READY:
                return None
            if state != ENCODE_PENDING:
                self._channel.submit(session_id, caption, force=True)
        else:
            caption = self._captions.get(session_id)
            if caption is None:
                return None
            from roboperst.molmobot.flux_client import ENCODE_PENDING

            if self._channel.state(caption) != ENCODE_PENDING:
                return None
        now = self._clock()
        left = self._hold_wait - (now - self._received.get(session_id, now))
        if left <= 0:
            return None
        return functools.partial(self._channel.wait, caption, left)

    def _is_flux(self, session_id: str, raw_obs: Any) -> bool:
        name = self._routes.get(session_id)
        return (name if name is not None else self.predict_route(raw_obs)) == FLUX3

    def hold_now(self, session_id: str, raw_obs: Any = None) -> str | None:
        """`roboperst.molmobot.gpulock`, after `before_lock`: a reason to answer this call with a hold at once, without
        the GPU lock, or None (fix 3b). A FLUX session whose caption is still pending after the wait, or whose encode
        failed (it is asked for again), holds now instead of queueing for the lock first.
        """
        if self._guard and self._is_flux(session_id, raw_obs) and self._flux_down():
            return self.force_hold(session_id, f'flux down ({self._flux_state})')
        if not self._hold or self._channel is None:
            return None
        if self._strict:  # r4: only a ready caption queues for the lock
            if not self._is_flux(session_id, raw_obs):
                return None
            caption = self._flux_caption(session_id, raw_obs)
            if caption is None:
                return None
            from roboperst.molmobot.flux_client import ENCODE_PENDING, ENCODE_READY

            state = self._channel.state(caption)
            if state == ENCODE_READY:
                self._not_ready_since.pop(caption, None)
                return None
            if state != ENCODE_PENDING:
                self._channel.submit(session_id, caption, force=True)
            self.strict_counts['pre_lock_not_ready'] += 1
            self._note_not_ready(caption)
            return self.force_hold(session_id, f'encode {state or "none"}')
        caption = self._captions.get(session_id)
        if caption is None or not self._is_flux(session_id, raw_obs):
            return None
        from roboperst.molmobot.flux_client import ENCODE_FAILED, ENCODE_PENDING

        state = self._channel.state(caption)
        if state == ENCODE_FAILED:
            self._channel.submit(session_id, caption, force=True)
            return self.force_hold(session_id, 'encode failed')
        if state == ENCODE_PENDING:
            return self.force_hold(session_id, 'encode pending')
        return None

    def _flux_caption(self, session_id: str, raw_obs: Any) -> str | None:
        """r4: the caption of a FLUX session as `prepare` sends it (the request's task, capped); kept per session, so a
        session whose first call was not predicted to go to FLUX (path 3) gets one on its first FLUX call."""
        caption = self._captions.get(session_id)
        if caption is not None:
            return caption
        try:
            caption = str(raw_obs.get(keys.TASK) or '') if isinstance(raw_obs, dict) else None
        except Exception:  # noqa: BLE001
            caption = None
        if caption is None:
            return None
        if self._guard and self._prompt_cap:
            caption = cap_prompt(caption, self._prompt_cap)
        self._captions[session_id] = caption
        return caption

    def _note_not_ready(self, caption: str) -> None:
        """r4, the bound on caption holds: a caption not ready for `FLUX_CAPTION_STUCK_SEC` while the worker cannot
        be reached, or while its encode is still pending, restarts the backend once (as a dead one). After that, and
        for a caption whose encode keeps failing, every call holds with its cause logged: never an error, and never
        longer than the hold deadline."""
        now = self._clock()
        since = self._not_ready_since.setdefault(caption, now)
        if now - since < FLUX_CAPTION_STUCK_SEC:
            return
        from roboperst.molmobot.flux_client import ENCODE_PENDING

        stuck = self._channel.dial_failed or self._channel.state(caption) == ENCODE_PENDING
        if not stuck:
            return
        self._not_ready_since.clear()
        self._restart_stuck(f'caption {caption[:60]!r} not ready for {now - since:.0f} s '
                            f'({"worker unreachable" if self._channel.dial_failed else "encode never ended"})')

    def _restart_stuck(self, why: str) -> None:
        """r4: restart a backend that is alive but whose encodes never come (once in all, shared with fix 4)."""
        with self._restart_lock:
            if self._flux_state != 'up' or self._flux_restart is None or self.flux_restarts >= 1:
                logger.error(f'strict encode: {why}; no restart left, FLUX sessions hold with this cause')
                return
            self._flux_state = 'restarting'
            self.flux_restarts += 1
        logger.error(f'strict encode: {why}; restarting the FLUX backend once, FLUX sessions hold meanwhile')
        threading.Thread(target=self._restart_flux, kwargs={'kill_first': True}, name='flux-restart',
                         daemon=True).start()

    def lock_budget(self, session_id: str, raw_obs: Any = None) -> float | None:
        """`roboperst.molmobot.gpulock`: how long this call may wait for the GPU lock, or None (no bound; fix 3b).

        For a FLUX session with the hold on: what is left of `hold_deadline` since its arrival, minus
        `FLUX_HOLD_LOCK_MARGIN_SEC`. A wait that runs out is answered with a hold, without the lock (`force_hold`).
        """
        if not self._hold or not self._is_flux(session_id, raw_obs):
            return None
        now = self._clock()
        return max(0.0, self._hold_deadline - (now - self._received.get(session_id, now)) - FLUX_HOLD_LOCK_MARGIN_SEC)

    def force_hold(self, session_id: str, reason: str) -> str:
        """Make this session's next FLUX call a hold (`reason`), whatever its context state: used by the server for a
        call it answers without the lock. Returns `reason`."""
        now = self._clock()
        self._forced[session_id] = (reason, now - self._received.get(session_id, now))
        return reason

    def _skip_lead(self, out: Any, session_call: int) -> Any:
        """Drop the first `lead_skip_steps` actions of every call but a session's first (`schedule='aligned'`).

        With a constant inference lead the evaluator plays an answer from the end of the current chunk, which is
        `lead` after the observation. The first `round(lead * fps)` actions of the answer are due before that, so
        they are dropped here. The first call of a session has no chunk in flight (the robot waits for it), so it
        is kept whole. The skip comes after the model's joint-step limiter, so the first kept action stays within
        `(k + 1) * max_joint_delta` of the observed joints, which matches the motion played during the lead. The
        last action is always kept.
        """
        if not self._skip or session_call == 1 or not isinstance(out, list) or not out:
            return out
        return out[min(self._skip, len(out) - 1):]

    def lock_priority(self, session_id: str, raw_obs: Any = None) -> int:
        """The GPU-lock priority of a call (`roboperst.molmobot.gpulock`): 0 for MolmoBot, 1 for the other route.

        A routed session keeps its route. A session's first call has no route yet, so it gets the route `route`
        would pick from the raw request (the evaluator's `task`, and for `suite_flux` the suite `detect_suite` reads
        from the same request the codec sees). A request that cannot be read counts as MolmoBot (not delayed).
        """
        name = self._routes.get(session_id)
        if name is None:
            name = self.predict_route(raw_obs)
        return 0 if name == MOLMOBOT else 1

    def prepare(self, session_id: str, raw_obs: Any = None) -> None:
        """Before a call waits for the GPU lock (`roboperst.molmobot.gpulock`): for a new session that `predict_route`
        sends to FLUX, ask the backend to encode its caption now (stage-2 latency fix 2a). Once per session, never
        blocks (`EncodeAhead.submit` only queues), and a no-op without `encode_ahead` or for any other route.
        With the encode channel (3c) the request goes there instead; with the hold (3b) every call's arrival time is
        kept here, on the event loop, before any wait.
        """
        if self._hold:
            self._received[session_id] = self._clock()  # 3b: the hold deadline counts from here
        submitter = self._channel if self._channel is not None else self._encode_ahead
        if submitter is None or session_id in self._routes or session_id in self._prepared:
            return
        if self.predict_route(raw_obs) != FLUX3:
            return
        self._prepared.add(session_id)
        caption = str(raw_obs.get(keys.TASK) or '')
        if self._guard and self._prompt_cap:  # the caption the FLUX call will send (`_capped`)
            caption = cap_prompt(caption, self._prompt_cap)
        if self._channel is not None:
            self._captions[session_id] = caption
        if self._fresh_submit:  # r6
            self._channel.submit(session_id, caption, force=True)
            return
        submitter.submit(session_id, caption)

    def predict_route(self, raw_obs: Any) -> str:
        """The route `__call__` would fix for a session whose first raw request is `raw_obs` (before the codec)."""
        if not isinstance(raw_obs, dict):
            return MOLMOBOT
        try:
            suite = None
            if self._rule in SUITE_RULES:
                from roboperst.molmobot.suite import detect_suite

                suite = detect_suite(raw_obs)[0]
            return route(raw_obs.get(keys.TASK) or '', self._rule, suite)
        except Exception:
            logger.exception('route prediction failed; treating the call as MolmoBot')
            return MOLMOBOT

    def end_session(self, session_id: str) -> None:
        if self._guard:
            self._session_calls_total[session_id] = self._session_calls.get(session_id, 0)
        self._session_calls.pop(session_id, None)
        self._prepared.discard(session_id)
        for table in (self._received, self._captions, self._last_grip, self._chunk_len, self._forced):
            table.pop(session_id, None)
        holds = self.holds.pop(session_id, 0)
        if holds:
            logger.info(f'flux holds: session={session_id} total={holds}')
        if self._guard:  # fix 5: one line per session, holds by cause
            causes = self.hold_causes.pop(session_id, collections.Counter())
            calls = self._session_calls_total.pop(session_id, 0)
            limits = self.limit_events.pop(session_id, 0)
            logger.info(f'session end: session={session_id} route={self._routes.get(session_id)} calls={calls} '
                        f'holds={sum(causes.values())} causes={dict(sorted(causes.items()))} limits={limits}')
            self._known_joints.pop(session_id, None)
            self._answer_dtype.pop(session_id, None)
            self._warned.pop(session_id, None)
        name = self._routes.pop(session_id, None)
        if name is not None:
            self._models[name].end_session(session_id)
        if self._idle_release and not self._routes:
            self._release_idle()

    # -- r5: GPU memory, log only (and the idle release, off by default) -------------------------------------------
    def _mem_loop(self) -> None:
        while True:
            time.sleep(self._mem_log_sec)
            self.log_memory()

    def log_memory(self) -> None:
        """One `memory: router ...` line (this process: torch allocated / reserved / peak reserved, the device's used
        memory, live sessions) and a request for the FLUX backend's own line. Never raises."""
        try:
            import torch

            if torch.cuda.is_available():
                mib = 1 << 20
                free, total = torch.cuda.mem_get_info()
                logger.info(f'memory: router allocated_mib={torch.cuda.memory_allocated() // mib} '
                            f'reserved_mib={torch.cuda.memory_reserved() // mib} '
                            f'max_reserved_mib={torch.cuda.max_memory_reserved() // mib} '
                            f'device_used_mib={(total - free) // mib} live_sessions={len(self._routes)} '
                            f'idle_releases={self.idle_releases}')
            request = getattr(self._channel, 'request', None) if self._channel is not None else None
            if request is not None:
                request('mem')
        except Exception as e:  # noqa: BLE001 - log only
            logger.warning(f'memory: not logged ({e!r})')

    def _release_idle(self) -> None:
        """r5 cap (switch, off by default): no session is live, so no model call is in flight here; empty this
        process's CUDA cache and ask the FLUX backend to empty its own. Never raises."""
        try:
            import torch

            if torch.cuda.is_available():
                before = torch.cuda.memory_reserved()
                torch.cuda.empty_cache()
                self.idle_releases += 1
                logger.info(f'memory: idle release router reserved_mib {before >> 20} -> '
                            f'{torch.cuda.memory_reserved() >> 20}')
            request = getattr(self._channel, 'request', None) if self._channel is not None else None
            if request is not None:
                request('empty_cache')
        except Exception as e:  # noqa: BLE001
            logger.warning(f'memory: idle release failed ({e!r})')

    def meta(self) -> dict[str, Any]:
        sub = {name: m.meta() for name, m in self._models.items()}
        return {
            'type': 'router',
            'checkpoint_id': f'router({sub[MOLMOBOT].get("checkpoint_id")}+{sub[self._target].get("checkpoint_id")})',
            'model_id': 'roboperst-router',
            'route_rule': ROUTE_RULES[self._rule],
            **({'lead_skip_steps': self._skip} if self._skip else {}),
            'models': sub,
        }

    def close(self) -> None:
        for m in self._models.values():
            m.close()
        if self._channel is not None:
            self._channel.close()


@cfn.config(
    checkpoint_dir=DEFAULT_CHECKPOINT,
    device='cuda',
    num_flow_steps=None,
    execute_steps=8,
    max_joint_delta=0.2,
    seed=None,
    hf_repo=DEFAULT_HF_REPO,
    num_steps=10,
    route_rule='open_close',
    compile_head=None,
    warm_tasks=os.environ.get('MOLMOBOT_WARM_TASKS'),
    stock_compile=None,
    lead_skip_steps=0,
    inpaint=None,
    inpaint_tau=2.0,
    inpaint_soft=4,
    splice_guard=None,
    inpaint_align='index',
    state_from='observed',
    play_speed=1.0,
    play_speed_pick=None,
    play_speed_open=None,
    zero_noise=False,
    flux_python=DEFAULT_FLUX_PYTHON,
    flux_checkpoint=DEFAULT_FLUX_CHECKPOINT,
    flux_revision=DEFAULT_FLUX_REVISION,
    flux_subfolder=DEFAULT_FLUX_SUBFOLDER,
    flux_port=9000,
    flux_warm_routed=False,
    warm_tasks_robolab=DEFAULT_WARM_TASKS_ROBOLAB,
    flux_call_timeout=FLUX_CALL_TIMEOUT_SEC,
    flux_encode_ahead=0,
    flux_encode_ahead_timeout=FLUX_ENCODE_AHEAD_TIMEOUT_SEC,
    flux_te_mode='bf16',
    flux_encode_port=0,
    flux_encode_batch=FLUX_ENCODE_BATCH,
    flux_hold=False,
    flux_hold_wait=FLUX_HOLD_WAIT_SEC,
    flux_hold_deadline=FLUX_HOLD_DEADLINE_SEC,
    stall_kick='off',
    stall_n=3,
    stall_eps_cmd=0.02,
    stall_eps_state=0.02,
    stall_use_cmd=True,
    stall_use_state=True,
    stall_nohist_calls=2,
    stall_noise_scale=1.5,
    stall_noise_tries=3,
    stall_max_kicks=3,
    stall_nudge_rad=0.05,
    stall_nudge_step=0.05,
    stall_log_calls=False,
    guard=False,
    prompt_cap=0,
    flux_strict_encode=False,
    mem_log_sec=0.0,
    cuda_idle_release=False,
    flux_preload=False,
    flux_fresh_submit=False,
)
def router_model(
    checkpoint_dir: str,
    device: str,
    num_flow_steps: int | None,
    execute_steps: int,
    max_joint_delta: float | None,
    seed: int | None,
    hf_repo: str,
    num_steps: int,
    route_rule: str,
    compile_head: str | None,
    warm_tasks: str | None,
    stock_compile: str | None,
    lead_skip_steps: int,
    inpaint: str | None,
    inpaint_tau: float,
    inpaint_soft: int,
    splice_guard: float | None,
    inpaint_align: str,
    state_from: str,
    play_speed: float,
    play_speed_pick: float | None,
    play_speed_open: float | None,
    zero_noise: bool,
    flux_python: str,
    flux_checkpoint: str,
    flux_revision: str | None,
    flux_subfolder: str | None,
    flux_port: int,
    flux_warm_routed: bool,
    warm_tasks_robolab: str | None,
    flux_call_timeout: float | None,
    flux_encode_ahead: int,
    flux_encode_ahead_timeout: float,
    flux_te_mode: str,
    flux_encode_port: int,
    flux_encode_batch: int,
    flux_hold: bool,
    flux_hold_wait: float,
    flux_hold_deadline: float,
    guard: bool,
    prompt_cap: int,
    flux_strict_encode: bool,
    mem_log_sec: float,
    cuda_idle_release: bool,
    flux_preload: bool,
    flux_fresh_submit: bool,
    stall_kick: str,
    stall_n: int,
    stall_eps_cmd: float,
    stall_eps_state: float,
    stall_use_cmd: bool,
    stall_use_state: bool,
    stall_nohist_calls: int,
    stall_noise_scale: float,
    stall_noise_tries: int,
    stall_max_kicks: int,
    stall_nudge_rad: float,
    stall_nudge_step: float,
    stall_log_calls: bool,
) -> Model:
    """`compile_head` / `warm_tasks`: as for `roboperst.molmobot.server.molmobot_model` (MolmoBot only).

    `stock_compile='inductor'` wraps the stock MolmoAct2 action expert (`forward_with_context`) in `torch.compile`
    (Inductor, no CUDA graphs) and, before serving, runs the stock route once per prompt of the generic sweep and of
    the warm tasks that route to it, so the recompiles for new prompt lengths happen at startup.

    `lead_skip_steps=k`: drop the first k actions of every call but a session's first, on both routes. Use it only
    with `--pipeline.schedule=aligned` and k = round(lead_sec * 15) (see `RouterModel._skip_lead`).

    `inpaint` (MolmoBot route only): `'rtc'` with `--pipeline.schedule=rtc` conditions each chunk on the request's
    `action_prefix`; `'aligned'` with `--pipeline.schedule=aligned` and `lead_skip_steps=k` conditions it on the last
    k actions of the previous answer. See `roboperst.molmobot.inpaint`.

    `splice_guard=limit` (MolmoBot route, needs `inpaint`; 0.1 recommended): ramp each new chunk in from the last
    commanded action before the splice, at most `limit` rad per joint on the first played tick, the offset decaying
    to 0 after (`roboperst.molmobot.model.guard_splice`, docs/splice-guard-20261106.md). Off by default.

    `inpaint_align='offset'` (with `inpaint='rtc'`) pins the new chunk on its own timeline, reading the prefix's
    `observation_offset_sec`; `state_from='prefix_tail'` (needs `inpaint`) gives the MolmoBot head the last committed
    action as its joint state. Both default to the old behaviour (`MolmoBotModel`, docs/rtc-adoption.md).

    `play_speed=f` (MolmoBot route only, > 1): play each chunk `f` times faster along the same path, each tick's
    joint step capped at the Franka limit (`roboperst.molmobot.model.speed_up`). Not with `inpaint` or
    `lead_skip_steps`. The stock route is unchanged. 1 (default) is as before.

    `play_speed_pick=f` (MolmoBot route only): sessions whose first prompt is a pure pick ("pick up the X." with no
    place / put / on / in clause, `roboperst.molmobot.model.is_pure_pick`) play at `f`, the others at `play_speed`.
    Same limits as `play_speed`. None (default) is as before.

    `play_speed_open=f` (MolmoBot route only): the same for sessions whose first prompt starts with "open"
    (`roboperst.molmobot.model.is_open_prompt`). It acts only under a rule that sends open to MolmoBot
    (`close_next_to`); under `open_close*` those sessions go to stock and the flag has no effect (logged).
    v3.6: `--model.route_rule=close_next_to --model.play_speed=1.75 --model.play_speed_open=1.0`.

    `zero_noise=True` (MolmoBot route only): start each flow sample from zeros instead of seeded Gaussian noise
    (`MolmoBotModel`). False (default) is as before.

    `route_rule='close_next_to_flux'` (the `droid_flux` command): the second model is FLUX 3 Action, not MolmoAct2.
    Its backend (`flux_python -P backend.py`, BFL's server on `flux_port`) is started before MolmoBot loads, so the
    two load in parallel; the stock-only flags (`hf_repo`, `num_steps`, `stock_compile`) are then unused.
    `flux_warm_routed=True` also runs FLUX once on each warm task that routes to it (off by default: FLUX encodes
    the prompt per call, its compiled shapes do not depend on the prompt).

    `route_rule='suite_flux'` (the `droid_flux_suite` command): as `close_next_to_flux`, plus every RoboLab and
    every `robot` session goes to FLUX. With `flux_warm_routed=True` the warm-up also encodes the captions of
    `warm_tasks_robolab` (the public RoboLab-120 default instructions, `warm_tasks_robolab.json`; env
    `MOLMOBOT_WARM_TASKS_ROBOLAB`), so the first episode of each RoboLab task skips the text encoder. FLUX keeps at most 256 captions and clears them all
    on overflow, so the warm list is capped at `FLUX_WARM_CAPTION_CAP`.

    `flux_call_timeout` (FLUX routes; stage-2 latency fix 2c): once the warm-up is done, each FLUX call, a reconnect
    included, raises after this many seconds (`roboperst.molmobot.flux_client`), so a hung backend fails that
    session's call and frees the GPU lock for the others. Default `FLUX_CALL_TIMEOUT_SEC` (12 s); None keeps
    positronic's 120 s read and 60 s handshake waits. The warm-up calls always run without it.

    `flux_encode_ahead` (FLUX routes; stage-2 latency fix 2a): 0 (default) starts BFL's backend exactly as before.
    N > 0 starts it through `flux_backend.py` (`FLUX_BACKEND_LAUNCHER`), which adds an `encode_only` request and lets
    N caption encodes run at once (the bench picks N); the router then sends a new FLUX session's caption for
    encoding before its first call waits for the GPU lock (`RouterModel.prepare`, `flux_client.EncodeAhead`), and
    the call uses the result, or encodes the caption itself if it is not there, failed or late. It acts only with
    the text encoder kept on the CPU (`FLUX3_KEEP_TE_OFFLOAD=1`, `FLUX3_TE_CPU=1`); otherwise the backend answers
    `unsupported` and nothing changes. `flux_encode_ahead_timeout`: the bound on one request (default 8 s).

    stage2-suite-v3-hold, three switches for the FLUX route, each off by default (all off: stage2-suite-v2-latency):
    - `flux_te_mode` (3a): `'stream'` or `'resident'` computes the caption encoder in fp32 (`flux_backend.EncoderForm`;
      both exact cuts, stream keeps the weights bf16 and upcasts one layer at a time); `'bf16'` (default) as before.
    - `flux_encode_port` (3c): > 0 starts the launcher's encode worker on that port, encoding up to
      `flux_encode_batch` queued captions per encoder call, and the router talks to it over one persistent
      connection (`flux_client.EncodeChannel`), which then replaces 2a's per-request websocket client.
    - `flux_hold` (3b): a FLUX call waits for its caption's context before it queues for the GPU, at most
      `flux_hold_wait` s after its arrival, and the whole call is bounded by `flux_hold_deadline` s from its arrival;
      a context still pending or failed after the wait, or a lock wait that would pass the deadline, answers a hold
      chunk (stand still) at once, without the GPU lock (`hold_now`, `lock_budget`); in the lock, a timeout, a closed
      connection or any error answers a hold instead of an error (`RouterModel._flux_held`). Every hold is logged with session, reason and elapsed
      time, and the session's total at its end.
    Any of 3a or 3c also runs the backend through the launcher (with `--encode-ahead max(1, flux_encode_ahead)`).

    `stall_kick` and the other `stall_*` (MolmoBot route only; stage2-suite-v2 fix 2e, the #26 stall kick ported as
    it was): stall detection and kicks, see `MolmoBotModel` and docs/stage-src-stallkick-20261109.md. The detector
    lives in `MolmoBotModel`, so FLUX (RoboLab, `robot`) sessions never build one. `stall_kick='off'` (default) is
    `stage2-suite-v1` unchanged; #26 serves `--model.stall_kick=nohist`.
    `guard` (stage-src-s2suite-v4-guard; FLUX rules only; the `droid_flux_suite_guard` command sets it): an input
    fault on the session's route, a model error (CUDA out-of-memory included: the cache is emptied), or an answer that
    is not finite or out of bounds answers a hold chunk instead of an error (`RouterModel._guarded_call`); a FLUX
    backend found dead is restarted once in the background while FLUX sessions hold; one `session end:` line per
    session counts its holds by cause. Off by default (stage r3 exactly). With the guard, a request frame that fails
    to decode is an image fault answered with a hold (`gpulock`, `guard.deserialise_tolerant`).
    `prompt_cap=n` (needs `guard`): the prompt each route's model gets (MolmoBot's task, FLUX's prompt and the caption
    sent for encoding) is cut to n characters at a word boundary, so a very long prompt can neither recompile MolmoBot's
    compiled head nor keep FLUX's caption encoder busy for every session; the route still reads the whole prompt.
    0 (default): off.
    r6 `flux_preload` (needs `flux_encode_port`): at start-up, before the server reports ready, the encode worker
    encodes every FLUX warm prompt (`flux_warm_prompts`: the MolmoSpaces warm tasks that route to FLUX, then the
    RoboLab ones from `warm_tasks_robolab`, or the packaged `warm_tasks_robolab.json` when that is unset; each cut by
    `prompt_cap` as a call's caption is) and puts its context in BFL's cache, so the first call of those tasks does
    not wait for the CPU encoder. No FLUX call is made for it (`flux_warm_routed` stays the slower alternative).
    r6 `flux_fresh_submit` (needs the encode channel): a new FLUX session re-asks the worker for its caption
    (`RouterModel(fresh_submit=True)`), for BFL's LRU caption cache.
    """
    if flux_preload and not flux_encode_port:
        raise ValueError('flux_preload needs flux_encode_port')
    if guard and RULE_TARGET[route_rule] != FLUX3:
        raise ValueError('guard is for the FLUX rules (the droid_flux_suite_guard command)')
    if prompt_cap and not guard:
        raise ValueError('prompt_cap needs guard=True')
    if prompt_cap < 0:
        raise ValueError(f'prompt_cap must be >= 0, got {prompt_cap}')
    if stall_kick not in STALL_KICKS:
        raise ValueError(f'stall_kick must be one of {STALL_KICKS}, got {stall_kick!r}')
    if stall_kick != 'off' and inpaint is not None:
        raise ValueError('stall_kick is not supported with inpaint')
    stall = dict(stall_kick=stall_kick, stall_n=stall_n, stall_eps_cmd=stall_eps_cmd, stall_eps_state=stall_eps_state,
                 stall_use_cmd=stall_use_cmd, stall_use_state=stall_use_state, stall_nohist_calls=stall_nohist_calls,
                 stall_noise_scale=stall_noise_scale, stall_noise_tries=stall_noise_tries,
                 stall_max_kicks=stall_max_kicks, stall_nudge_rad=stall_nudge_rad, stall_nudge_step=stall_nudge_step,
                 stall_log_calls=stall_log_calls)
    if flux_call_timeout is not None and flux_call_timeout <= 0:
        raise ValueError(f'flux_call_timeout must be > 0 or None, got {flux_call_timeout}')
    if flux_encode_ahead < 0:
        raise ValueError(f'flux_encode_ahead must be >= 0, got {flux_encode_ahead}')
    if flux_encode_ahead and flux_encode_ahead_timeout <= 0:
        raise ValueError(f'flux_encode_ahead_timeout must be > 0, got {flux_encode_ahead_timeout}')
    if flux_te_mode not in FLUX_TE_MODES:
        raise ValueError(f'flux_te_mode must be one of {FLUX_TE_MODES}, got {flux_te_mode!r}')
    if not 0 <= flux_encode_port <= 65535 or (flux_encode_port and flux_encode_port == flux_port):
        raise ValueError(f'flux_encode_port must be 0-65535 and not flux_port, got {flux_encode_port}')
    if flux_encode_batch < 1:
        raise ValueError(f'flux_encode_batch must be >= 1, got {flux_encode_batch}')
    if flux_hold and not 0 < flux_hold_wait < flux_hold_deadline:
        raise ValueError(f'flux_hold needs 0 < flux_hold_wait < flux_hold_deadline, got {flux_hold_wait}, '
                         f'{flux_hold_deadline}')
    if inpaint == 'aligned' and lead_skip_steps <= 0:
        raise ValueError('inpaint=aligned needs lead_skip_steps > 0')
    if (play_speed != 1.0 or play_speed_pick not in (None, 1.0) or play_speed_open not in (None, 1.0)) \
            and lead_skip_steps:
        raise ValueError('play_speed != 1 is not supported with lead_skip_steps (the skip counts 1x ticks)')
    if stock_compile not in (None, 'inductor'):
        raise ValueError(f'stock_compile must be None or "inductor", got {stock_compile!r}')
    route('', route_rule)  # check the rule before loading 20 GB of weights
    if play_speed_open is not None and route('open the drawer', route_rule) != MOLMOBOT:
        logger.warning(f'play_speed_open={play_speed_open} has no effect: route_rule={route_rule} sends open to stock')
    if RULE_TARGET[route_rule] == FLUX3:
        launcher = {}
        if flux_encode_ahead:
            launcher['encode_ahead'] = flux_encode_ahead
        if flux_te_mode != 'bf16':
            launcher['te_mode'] = flux_te_mode
        if flux_encode_port:
            launcher.update(encode_port=flux_encode_port, encode_batch=flux_encode_batch)
        if flux_strict_encode:  # r4
            if not (guard and flux_hold and flux_encode_port):
                raise ValueError('flux_strict_encode needs guard, flux_hold and flux_encode_port')
            launcher['encode_table'] = FLUX_STRICT_ENCODE_TABLE
        flux = start_flux_backend(flux_python, flux_checkpoint, flux_revision, flux_subfolder, flux_port, **launcher)
        try:
            bot = _load_molmobot(checkpoint_dir, device, num_flow_steps, execute_steps, max_joint_delta, seed,
                                 compile_head, warm_tasks, lead_skip_steps, inpaint, inpaint_tau, inpaint_soft,
                                 splice_guard, inpaint_align, state_from, play_speed, play_speed_pick,
                                 play_speed_open, zero_noise, stall)
            flux = finish_flux_backend(*flux)
        except BaseException:
            close_flux_backend(flux)
            raise
        if flux_warm_routed:
            warm_flux_route(flux, warm_tasks, route_rule,
                            warm_tasks_robolab if route_rule in SUITE_RULES else None)
        flux.set_call_timeout(flux_call_timeout)  # after every warm-up call: those compile and may be slow
        ahead = channel = None
        if flux_encode_port:
            from roboperst.molmobot.flux_client import EncodeChannel

            channel = EncodeChannel(flux_encode_port)
            if flux_encode_ahead:
                logger.info('encode channel (3c) in place of the per-request encode-ahead client (2a)')
        elif flux_encode_ahead:
            from roboperst.molmobot.flux_client import EncodeAhead

            ahead = EncodeAhead(flux_port, flux_encode_ahead_timeout)
        if flux_hold:
            logger.info(f'FLUX hold path on: wait {flux_hold_wait:g} s, deadline {flux_hold_deadline:g} s')
        extra = {} if channel is None and not flux_hold else dict(
            encode_channel=channel, hold=flux_hold, hold_wait=flux_hold_wait, hold_deadline=flux_hold_deadline)
        if guard:
            def restart() -> Model:  # fix 4: the backend as started above, warmed once, without the caption warm-up
                started = start_flux_backend(flux_python, flux_checkpoint, flux_revision, flux_subfolder, flux_port,
                                             **launcher)
                try:
                    model = finish_flux_backend(*started)
                except BaseException:
                    close_flux_backend(started)
                    raise
                model.set_call_timeout(flux_call_timeout)
                return model

            extra.update(guard=True, flux_restart=restart, prompt_cap=prompt_cap)
            if mem_log_sec or cuda_idle_release:  # r5
                extra.update(mem_log_sec=mem_log_sec, idle_release=cuda_idle_release)
                logger.info(f'memory log every {mem_log_sec:g} s; idle release {"on" if cuda_idle_release else "off"}')
            if flux_strict_encode:  # r4: after the backend's start-up and warm-up calls, which encode in-call
                extra['strict_encode'] = True
                channel.enable_strict()
                logger.info(f'strict encode on (r4): no FLUX call encodes text under the GPU lock; worker table '
                            f'{FLUX_STRICT_ENCODE_TABLE}')
            logger.info('guard on (stage-src-s2suite-v4-guard): input faults, model errors and bad answers hold; '
                        'a dead FLUX backend is restarted once')
        if flux_preload:  # r6, before the server reports ready
            preload_flux_captions(channel, warm_tasks, route_rule,
                                  (warm_tasks_robolab or PACKAGED_WARM_TASKS_ROBOLAB)
                                  if route_rule in SUITE_RULES else None, prompt_cap if guard else 0,
                                  warm_tasks_lab=PACKAGED_WARM_TASKS_LAB if route_rule == 'suite_flux_lab' else None)
        if flux_fresh_submit and channel is not None:  # r6
            extra['fresh_submit'] = True
        return RouterModel({MOLMOBOT: bot, FLUX3: FluxRoute(flux)}, route_rule=route_rule,
                           lead_skip_steps=lead_skip_steps, encode_ahead=ahead, **extra)
    bot = _load_molmobot(checkpoint_dir, device, num_flow_steps, execute_steps, max_joint_delta, seed, compile_head,
                         warm_tasks, lead_skip_steps, inpaint, inpaint_tau, inpaint_soft, splice_guard,
                         inpaint_align, state_from, play_speed, play_speed_pick, play_speed_open, zero_noise,
                         stall)
    # Imported here: the MolmoAct2 policy module imports torch and transformers at the top.
    from positronic.vendors.molmoact2.policy import MolmoAct2Model
    from positronic.vendors.molmoact2.policy import warm_observation as ma_warm_observation

    logger.info(f'Loading MolmoAct2 {hf_repo} (num_steps={num_steps})')
    act = MolmoAct2Model(hf_repo, device_map=device, norm_tag='franka_droid', num_steps=num_steps)
    if stock_compile:
        import torch

        expert = act._model.model.action_expert
        expert.forward_with_context = torch.compile(expert.forward_with_context, mode=None)
    warmup(act, ma_warm_observation())
    if stock_compile:
        warm_stock_route(act, ma_warm_observation, warm_tasks, route_rule)
    return RouterModel({MOLMOBOT: bot, MOLMOACT2: act}, route_rule=route_rule, lead_skip_steps=lead_skip_steps)


def _load_molmobot(checkpoint_dir, device, num_flow_steps, execute_steps, max_joint_delta, seed, compile_head,
                   warm_tasks, lead_skip_steps, inpaint, inpaint_tau, inpaint_soft, splice_guard, inpaint_align,
                   state_from, play_speed, play_speed_pick, play_speed_open, zero_noise, stall=None) -> Model:
    """MolmoBot loaded, warmed once and (with `compile_head`) warmed on the warm tasks, as v3.6 does it.

    `stall`: the `stall_*` keyword arguments of `MolmoBotModel` (None: its defaults, `stall_kick='off'`)."""
    logger.info(f'Loading MolmoBot from {checkpoint_dir} on {device}')
    bot = MolmoBotModel(
        checkpoint_dir,
        device=device,
        num_flow_steps=num_flow_steps,
        execute_steps=execute_steps,
        max_joint_delta=max_joint_delta,
        seed=seed,
        compile_head=compile_head,
        inpaint=inpaint,
        inpaint_lead_steps=lead_skip_steps if inpaint == 'aligned' else 0,
        inpaint_tau=inpaint_tau,
        inpaint_soft=inpaint_soft,
        splice_guard=splice_guard,
        inpaint_align=inpaint_align,
        state_from=state_from,
        play_speed=play_speed,
        play_speed_pick=play_speed_pick,
        play_speed_open=play_speed_open,
        zero_noise=zero_noise,
        **(stall or {}),
    )
    t0 = time.monotonic()
    warmup(bot, mb_warm_observation())
    logger.info(f'MolmoBot first warmup call done in {time.monotonic() - t0:.1f}s')
    if compile_head:
        warm_compiled_head(bot, warm_tasks)
    return bot


# The request fields of BFL's server (`positronic.vendors.flux3_action`). Kept as literals so that this module
# imports without the FLUX vendor package; a test checks them against it.
FLUX_FIELDS = (
    'observation/joint_position',
    'observation/gripper_position',
    'observation/wrist_image_left',
    'observation/exterior_image_1_left',
    'observation/exterior_image_2_left',
    'prompt',
)


class FluxRoute(Model):
    """The FLUX 3 Action model behind the router: it gets only BFL's request fields of the combined observation.

    `Flux3ActionModel` sends its whole observation to BFL's server, and the `droid_flux` codec also writes
    MolmoBot's keys (images and state as arrays), so the router's observation is filtered first.
    """

    def __init__(self, model: Model):
        self._model = model

    def __call__(self, obs: dict[str, Any], *, session_id: str) -> Any:
        return self._model({k: obs[k] for k in FLUX_FIELDS}, session_id=session_id)

    def call_within(self, obs: dict[str, Any], *, session_id: str, seconds: float) -> Any:
        """One call bounded by `seconds` (fix 3b), through the model's `call_within` (`BoundedFlux3ActionModel`)."""
        inner = getattr(self._model, 'call_within', None)
        filtered = {k: obs[k] for k in FLUX_FIELDS}
        if inner is None:
            return self._model(filtered, session_id=session_id)
        return inner(filtered, session_id=session_id, seconds=seconds)

    def end_session(self, session_id: str) -> None:
        self._model.end_session(session_id)

    def alive(self) -> bool:
        """False once the backend process has exited (fix 4); True for a model without one."""
        backend = getattr(self._model, '_backend', None)
        return backend is None or backend.poll() is None

    def replace(self, model: Model) -> Model:
        """Serve `model` from now on (a restarted backend, fix 4); returns the old one."""
        old, self._model = self._model, model
        return old

    def meta(self) -> dict[str, Any]:
        return self._model.meta()

    def close(self) -> None:
        self._model.close()


def start_flux_backend(flux_python: str, checkpoint: str, revision: str | None, subfolder: str | None,
                       port: int, *, encode_ahead: int = 0, te_mode: str = 'bf16', encode_port: int = 0,
                       encode_batch: int = FLUX_ENCODE_BATCH, encode_table: int = 0) -> tuple:
    """Start BFL's server in its own interpreter, as `flux3_action_model` does, without waiting for it.

    It inherits this process's environment (HF_HOME, HF_HUB_OFFLINE, FLUX3_*). Returns what `finish_flux_backend`
    needs.

    `encode_ahead` > 0 runs the same backend command through `FLUX_BACKEND_LAUNCHER` with that many parallel caption
    encodes (stage-2 latency fix 2a); 0 is the command as before. `te_mode` other than `'bf16'` (3a) or an
    `encode_port` (3c, with `encode_batch`) also run it through the launcher, with `--encode-ahead max(1, encode_ahead)`;
    their defaults add nothing to the command.
    """
    import subprocess
    from pathlib import Path

    from positronic.policy import keys as policy_keys
    from positronic.vendors.flux3_action.server import BACKEND_SCRIPT

    if not Path(flux_python).exists():
        raise FileNotFoundError(f'FLUX interpreter {flux_python} not found')
    command = [flux_python, '-P', str(BACKEND_SCRIPT), '--checkpoint', checkpoint, '--port', str(port)]
    for flag, value in (('--revision', revision), ('--subfolder', subfolder)):
        if value is not None:
            command += [flag, value]
    if encode_ahead or te_mode != 'bf16' or encode_port:
        extra = [] if te_mode == 'bf16' else ['--te-mode', te_mode]
        if encode_port:
            extra += ['--encode-port', str(int(encode_port)), '--encode-batch', str(int(encode_batch))]
        if encode_table:  # r4
            extra += ['--encode-table', str(int(encode_table))]
        command = [flux_python, '-P', FLUX_BACKEND_LAUNCHER, '--encode-ahead', str(int(encode_ahead or 1)), *extra,
                   '--backend-script', str(BACKEND_SCRIPT), '--', *command[3:]]
        logger.info(f'FLUX backend through {FLUX_BACKEND_LAUNCHER} (encode_ahead={encode_ahead}'
                    + (f', te_mode={te_mode}' if te_mode != 'bf16' else '')
                    + (f', encode_port={encode_port}, encode_batch={encode_batch}' if encode_port else '') + ')')
    logger.info(f'Starting FLUX 3 Action backend {checkpoint} subfolder={subfolder} on port {port}')
    backend = subprocess.Popen(command)
    meta = {policy_keys.CHECKPOINT_ID: checkpoint, policy_keys.TYPE: 'flux3_action', 'revision': revision,
            'subfolder': subfolder}
    return backend, port, meta, time.monotonic()


def finish_flux_backend(backend, port: int, meta: dict[str, Any], t_start: float) -> Model:
    """Wait for the backend started by `start_flux_backend` and warm it once, as `flux3_action_model` does.

    The model is a `BoundedFlux3ActionModel` with no call timeout yet; `router_model` sets it after the warm-up.
    """
    from functools import partial

    from platform_client.policy_container import WARMUP_DEADLINE_S
    from positronic.offboard.roboarena import RoboarenaClient
    from positronic.offboard.server_utils import wait_for_subprocess_ready
    from positronic.vendors.flux3_action.server import _exit_status, _warm_observation

    from roboperst.molmobot.flux_client import BoundedFlux3ActionModel

    model = BoundedFlux3ActionModel(backend, port, meta)  # unbounded until `set_call_timeout`
    probe = RoboarenaClient(port=port)
    wait_for_subprocess_ready(lambda: probe.probe() is None, partial(_exit_status, backend), 'FLUX 3 Action backend',
                              max_wait=max(60.0, WARMUP_DEADLINE_S - (time.monotonic() - t_start)))
    logger.info(f'FLUX backend ready {time.monotonic() - t_start:.1f}s after start')
    t0 = time.monotonic()
    warmup(model, _warm_observation())
    logger.info(f'FLUX first warmup call done in {time.monotonic() - t0:.1f}s')
    return model


def close_flux_backend(flux) -> None:
    """Stop the backend from either stage: a started tuple or a finished model."""
    if isinstance(flux, Model):
        flux.close()
        return
    backend = flux[0]
    backend.terminate()
    try:
        backend.wait(timeout=10)
    except Exception:
        backend.kill()
        backend.wait()


def flux_warm_prompts(warm_tasks: str | None, route_rule: str, warm_tasks_robolab: str | None = None,
                      cap: int = FLUX_WARM_CAPTION_CAP, warm_tasks_lab: str | None = None) -> list[str]:
    """The distinct prompts the FLUX warm-up encodes: warm tasks that route to FLUX (as MolmoSpaces sessions), then
    the RoboLab ones (as RoboLab sessions), then (r6) the lab ones that route to FLUX (as MolmoSpaces sessions), at
    most `cap` in all."""
    from roboperst.molmobot.model import load_warm_tasks

    tasks = [t for t in load_warm_tasks(warm_tasks) if route(t, route_rule, 'molmo_spaces') == FLUX3]
    tasks += [t for t in load_warm_tasks(warm_tasks_robolab) if route(t, route_rule, 'robolab') == FLUX3]
    if warm_tasks_lab:
        tasks += [t for t in load_warm_tasks(warm_tasks_lab) if route(t, route_rule, 'molmo_spaces') == FLUX3]
    tasks = list(dict.fromkeys(tasks))
    if len(tasks) > cap:
        logger.warning(f'FLUX warm-up: {len(tasks)} distinct prompts, keeping the first {cap} '
                       f'(caption cache {FLUX_CAPTION_CACHE})')
        tasks = tasks[:cap]
    return tasks


def preload_flux_captions(channel: Any, warm_tasks: str | None, route_rule: str, warm_tasks_robolab: str | None,
                          prompt_cap: int = 0, timeout: float = FLUX_PRELOAD_TIMEOUT_SEC,
                          warm_tasks_lab: str | None = None) -> dict:
    """r6: put the FLUX warm prompts' contexts in BFL's cache through the encode worker (`EncodeChannel.preload`),
    as the calls will send them (cut by `prompt_cap`). Logs one line with the counts and the time; never raises (a
    caption that is not preloaded encodes on demand, as without this). Returns a summary for the tests."""
    t0 = time.monotonic()
    try:
        prompts = list(dict.fromkeys(cap_prompt(p, prompt_cap) for p in
                                     flux_warm_prompts(warm_tasks, route_rule, warm_tasks_robolab,
                                                       warm_tasks_lab=warm_tasks_lab)))
    except Exception:  # noqa: BLE001
        logger.exception('flux preload: no warm prompts')
        return {'requested': 0, 'ready': 0, 'failed': 0, 'sec': 0.0}
    reply = channel.preload(prompts, timeout) if prompts else {'ready': [], 'failed': {}}
    sec = time.monotonic() - t0
    if reply is None:
        logger.warning(f'flux preload: no reply from the encode worker in {timeout:g} s; {len(prompts)} captions '
                       f'encode on demand')
        return {'requested': len(prompts), 'ready': 0, 'failed': len(prompts), 'sec': sec}
    ready, failed = list(reply.get('ready') or ()), dict(reply.get('failed') or {})
    level = logging.INFO if not failed and 'error' not in reply else logging.WARNING
    logger.log(level, f'flux preload: {len(ready)} of {len(prompts)} FLUX warm prompts in BFL\'s cache in {sec:.1f}s'
               + (f'; not ready: {len(failed)}, e.g. {next(iter(failed.items()))!r}' if failed else '')
               + (f'; error: {reply["error"]}' if 'error' in reply else ''))
    return {'requested': len(prompts), 'ready': len(ready), 'failed': len(failed), 'sec': sec}


def warm_flux_route(flux: Model, warm_tasks: str | None, route_rule: str,
                    warm_tasks_robolab: str | None = None) -> None:
    """Run FLUX once on each warm prompt that routes to it (`flux_warm_prompts`), which caches its caption."""
    from positronic.vendors.flux3_action.server import _warm_observation

    tasks = flux_warm_prompts(warm_tasks, route_rule, warm_tasks_robolab)
    t0, slowest = time.monotonic(), 0.0
    for prompt in tasks:
        obs = _warm_observation()
        obs['prompt'] = prompt
        t = time.monotonic()
        flux(obs, session_id='warm-flux')
        slowest = max(slowest, time.monotonic() - t)
    flux.end_session('warm-flux')
    logger.info(f'FLUX route warmed on {len(tasks)} routed warm tasks in {time.monotonic() - t0:.1f}s, '
                f'slowest call {slowest:.2f}s')


def warm_stock_route(act: Model, make_obs, warm_tasks: str | None, route_rule: str) -> None:
    """Run the compiled stock route on each distinct prompt it may serve (generic sweep + routed warm tasks)."""
    from roboperst.molmobot.model import load_warm_tasks

    sweep = [' '.join(['open'] + ['red'] * k) for k in range(33)]
    tasks = [t for t in load_warm_tasks(warm_tasks) if route(t, route_rule) == MOLMOACT2]
    prompts = list(dict.fromkeys(sweep + tasks))
    t0, slowest = time.monotonic(), 0.0
    for prompt in prompts:
        obs = make_obs()
        obs[molmoact2.TASK] = prompt
        t = time.monotonic()
        act(obs, session_id='warm-stock')
        slowest = max(slowest, time.monotonic() - t)
    end = getattr(act, 'end_session', None)
    if end:
        end('warm-stock')
    logger.info(f'stock route warmed on {len(prompts)} prompts ({len(tasks)} routed warm tasks) in '
                f'{time.monotonic() - t0:.1f}s, slowest call {slowest:.2f}s')


_action = codecs.absolute_joints_action.override(tgt_joints_key=keys.TARGET_JOINTS, tgt_grip_key=keys.TARGET_GRIP)
_ma_obs = ma_codecs.molmoact2_obs.override(exterior_camera_2=keys.EXTERIOR_IMAGE_2)


@cfn.config(exterior_camera=keys.EXTERIOR_IMAGE)
def router_obs(exterior_camera: str) -> Codec:
    return mb_codecs.molmobot_obs.override(exterior_camera=exterior_camera).instantiate() & _ma_obs.instantiate()


droid_codec = codecs.compose.override(
    obs=router_obs, action=codecs.droid_execution.override(action=_action), training_fps=15.0
)


@cfn.config(exterior_camera=keys.EXTERIOR_IMAGE)
def router_flux_obs(exterior_camera: str) -> Codec:
    """MolmoBot's keys and FLUX's request fields (FLUX `droid`: one exterior view in both exterior slots)."""
    from positronic.vendors.flux3_action import codecs as flux_codecs

    view = (exterior_camera, flux_codecs.VIEW_SIZE)
    images = {**flux_codecs._views_3cam, FLUX_FIELDS[3]: view, FLUX_FIELDS[4]: view}
    flux_obs = flux_codecs._obs_3cam.override(images=images).instantiate()
    return mb_codecs.molmobot_obs.override(exterior_camera=exterior_camera).instantiate() & flux_obs


droid_flux_codec = droid_codec.override(obs=router_flux_obs)


class SuiteFluxObsCodec(Codec):
    """FLUX's request fields with the exterior views chosen per request by its suite (`roboperst.molmobot.suite`).

    A RoboLab or `robot` request with two exteriors (`WRIST_LEFT_RIGHT`, positronic's default) sends both, as FLUX's
    `droid_3cam` and BFL's own RoboLab server do: `image.exterior` (left shoulder) -> exterior_1, `image.exterior_2`
    (right shoulder) -> exterior_2. Every other request sends `exterior_camera` in both slots, as `droid_flux` does.
    """

    def __init__(self, exterior_camera: str = keys.EXTERIOR_IMAGE):
        from positronic.vendors.flux3_action import codecs as flux_codecs

        view = (exterior_camera, flux_codecs.VIEW_SIZE)
        self._dup = flux_codecs._obs_3cam.override(
            images={**flux_codecs._views_3cam, FLUX_FIELDS[3]: view, FLUX_FIELDS[4]: view}).instantiate()
        self._both = flux_codecs._obs_3cam.instantiate()

    def encode(self, inputs: dict[str, Any]) -> dict[str, Any]:
        from roboperst.molmobot.suite import BOTH_EXTERIORS, detect_suite

        both = inputs.get(keys.EXTERIOR_IMAGE_2) is not None and detect_suite(inputs)[0] in BOTH_EXTERIORS
        return (self._both if both else self._dup).encode(inputs)

    @property
    def meta(self) -> dict[str, Any]:
        return self._dup.meta


@cfn.config(exterior_camera=keys.EXTERIOR_IMAGE)
def router_flux_suite_obs(exterior_camera: str) -> Codec:
    """MolmoBot's keys, the suite tag, and FLUX's request fields with per-suite exteriors (`SuiteFluxObsCodec`)."""
    from roboperst.molmobot.suite import SuiteTagCodec

    return (mb_codecs.molmobot_obs.override(exterior_camera=exterior_camera).instantiate() & SuiteTagCodec()
            & SuiteFluxObsCodec(exterior_camera))


droid_flux_suite_codec = droid_codec.override(obs=router_flux_suite_obs)


@cfn.config(exterior_camera=keys.EXTERIOR_IMAGE)
def router_flux_suite_guard_obs(exterior_camera: str) -> Codec:
    """`router_flux_suite_obs` with each part isolated (stage-src-s2suite-v4-guard fix 1, `guard.GuardedSuiteObsCodec`)."""
    from roboperst.molmobot.guard import GuardedSuiteObsCodec

    return GuardedSuiteObsCodec(exterior_camera)


droid_flux_suite_guard_codec = droid_codec.override(obs=router_flux_suite_guard_obs)


class DeclaredRTCSchedule(ChunkedSchedule):
    """Declare positronic's real-time-chunking client schedule (wire `rtc_schedule` v1, positronic 0.4.3).

    The server never runs its client stack. It sends `to_spec()` in the READY handshake and merges `meta()` into the
    session meta; the evaluator builds and runs the stack. The image's positronic (copied 2026-10-28, version 0.4.2)
    has an `RTCSchedule` with no wire spec, so this class writes the 0.4.3 spec by hand:

        {'name': 'rtc_schedule', 'version': 1,
         'args': {'fps': 15.0, 'call_after_sec': c, 'latency_estimate': {'statistic': 'max', 'last': 5, 'max_sec': m}}}

    A 0.4.3 evaluator builds `RTCSchedule` from it. A 0.4.4 evaluator builds its `RTCScheduleV1` compatibility shim
    (`positronic/policy/compatibility.py`), which plays the same schedule. An evaluator older than 0.4.3 cannot
    build the stack: 0.4.2 raises "Unknown local-stack entry 'rtc_schedule'" at the handshake, and its TaskDriver
    ends the whole run on a failed episode. Use `schedule='aligned'` where the evaluator may be 0.4.2.

    The evaluator then calls the next chunk `call_after_sec` after the observation of the current one (or as soon
    as the current answer arrives, if that is later) and plays the current chunk while the call runs. Action i of
    a chunk is due at its observation time + i / fps, so the evaluator skips the actions whose time has passed when
    the answer arrives. The request also carries the RTC context (`action_prefix`, `estimated_latency_sec`,
    `measured_latency_sec`). With `--model.inpaint=rtc` the MolmoBot route samples each chunk with its first
    `ceil(estimated_latency_sec * fps)` actions pinned to `action_prefix` (prefix inpainting); without it, or on the
    stock route, the context is ignored (naive splice).
    """

    WIRE_NAME = 'rtc_schedule'
    WIRE_VERSION = 1

    def __init__(self, fps: float, call_after_sec: float, latency_max_sec: float, latency_last: int = 5):
        super().__init__(fps, None)
        if not (call_after_sec >= 0 and latency_max_sec >= 0 and latency_last >= 1):
            raise ValueError('call_after_sec and latency_max_sec must be >= 0 and latency_last >= 1')
        self._rtc_fps = float(fps)
        self._call_after_sec = float(call_after_sec)
        self._latency_max_sec = float(latency_max_sec)
        self._latency_last = int(latency_last)

    def to_spec(self) -> dict[str, Any]:
        estimate = {'statistic': 'max', 'last': self._latency_last, 'max_sec': self._latency_max_sec}
        args = {'fps': self._rtc_fps, 'call_after_sec': self._call_after_sec, 'latency_estimate': estimate}
        return {'name': self.WIRE_NAME, 'version': self.WIRE_VERSION, 'args': args}


# r5 (14 Nov): the per-call `call timings:` line, ported unchanged from stage-src-skcct r2 (#28's image).
CALL_ID = 'call_id'
CALL_TIMINGS = 'call_timings'
CALL_TIMINGS_REPR_MAX = 300
CALL_TIMINGS_TAIL = 4


def describe_call_timings(inputs: Any) -> str:
    """The request's `call_id` and `call_timings` as received (the client's records of its completed calls, e.g.
    {call_id, elapsed_sec}), for the per-call log line. Reads only. A list or tuple longer than `CALL_TIMINGS_TAIL`
    shows its last `CALL_TIMINGS_TAIL` records (the newest, if the client appends), anything else as it is; the
    shown repr is bounded; a missing key reads as `None`; `records` is the length when the value has one, else `?`."""
    cid = repr(inputs.get(CALL_ID))[:40]
    raw = inputs.get(CALL_TIMINGS)
    try:
        n = len(raw) if raw is not None and not isinstance(raw, (str, bytes)) else ('?' if raw is not None else 0)
    except Exception:  # noqa: BLE001 - log only
        n = '?'
    shown = raw[-CALL_TIMINGS_TAIL:] if isinstance(raw, (list, tuple)) and len(raw) > CALL_TIMINGS_TAIL else raw
    return f'call_id={cid} records={n} raw={repr(shown)[:CALL_TIMINGS_REPR_MAX]}'


class CallTimingsLogCodec(Codec):
    """Log only (12 Nov): one `call timings:` line per call with the session id, the session's call number, the
    request's `call_id` and `call_timings` as received (`describe_call_timings`, read from the raw request before any
    codec), and `server_sec`, the time this server spent on the call from the codec in to the answer out (codecs and
    model; the lock wait is the server's and not seen here). Every codec method and every call goes to the inner
    codec unchanged; a logging failure becomes a warning and never fails the call; a failing call is still logged."""

    def __init__(self, inner: Codec):
        self._inner = inner

    @property
    def inner(self) -> Codec:
        return self._inner

    def encode(self, data: dict) -> dict:
        return self._inner.encode(data)

    def decode(self, data: Any) -> Any:
        return self._inner.decode(data)

    @property
    def training_encoder(self):
        return self._inner.training_encoder

    @property
    def meta(self) -> dict:
        return self._inner.meta

    def to_spec(self) -> dict[str, Any]:
        return self._inner.to_spec()

    def wrap(self, function):
        if isinstance(function, cabc.Generator):
            return self._inner.wrap(function)
        try:  # the server wraps partial(model, session_id=...) in telemetry.traced (functools.wraps)
            sid = getattr(function, '__wrapped__', function).keywords.get('session_id', '?')
        except Exception:  # noqa: BLE001 - log only
            sid = '?'
        inner_call = self._inner.wrap(function)
        state = {'n': 0}

        def call(obs):
            state['n'] += 1
            try:
                text = describe_call_timings(obs)
            except Exception as e:  # noqa: BLE001 - logging must not fail the call
                text = None
                logger.warning(f'call timings: session={sid} n={state["n"]} not logged ({e!r})')
            t0 = time.monotonic()
            try:
                return inner_call(obs)
            finally:
                if text is not None:
                    try:
                        logger.info(f'call timings: session={sid} n={state["n"]} {text} '
                                    f'server_sec={time.monotonic() - t0:.3f}')
                    except Exception as e:  # noqa: BLE001
                        logger.warning(f'call timings: session={sid} n={state["n"]} not logged ({e!r})')

        return call


@cfn.config(codec=droid_codec)
def pipeline(
    codec: Codec,
    fps: float = 15.0,
    horizon_sec: float | None = None,
    compress_images: bool = False,
    schedule: str = 'chunked',
    rtc_call_after_sec: float = 0.3,
    rtc_latency_max_sec: float = 1.0,
    lead_sec: float = 0.4,
    camside: str | None = None,
    camside_margin: float = 5.0,
    camside_sha256: str | None = None,
    camside_left_key: str = keys.EXTERIOR_IMAGE,
    camside_scope: str = 'molmobot',
    guard: bool = False,
    log_call_timings: bool = False,
):
    """The client schedule the server declares, and the optional per-session camera-side codec.

    Camside (ported from v36skccam / v36skccam2 unchanged, stage2-suite-v3-hold r3; the image sets margin 15):
    - `camside`: path to fork-2's camera-side CNN weights (a `torch.save` state_dict, loaded with
      `weights_only=True` on the CPU). Unset (default): no camera-side codec, the server codec is exactly as before.
      Set: `CameraSideCodec` gives the MolmoBot route the left shoulder camera per session, keeping today's frame
      when |margin| < `camside_margin`. With scope 'molmobot' only MolmoBot's input (`mb.EXO_IMAGE`) changes, so the
      FLUX route (RoboLab, `robot`, close, next-to) keeps its frames; the choice is still computed and logged for
      every session.
    - `camside_scope`: 'molmobot' (default) or 'all' (both raw exterior frames trade keys before the router codec).
    - `camside_sha256`: if set, the weights file must have this sha256 (the digest is logged either way).
    - `camside_left_key`: the raw key the MolmoBot codec reads (`droid_exterior_2` sets it to `image.exterior_2`).
    - `guard` (stage-src-s2suite-v4-guard; the `droid_flux_suite_guard` command sets it): the outermost
      `guard.GuardCodec` (frames normalised to 3 channels; a codec failure answers a hold). Off by default.
    - `log_call_timings` (r5; off by default, on in `droid_flux_suite_guard`): `CallTimingsLogCodec` outermost,
      above the guard: one log-only `call timings:` line per call (the request's `call_id`, its `call_timings`
      records as received, this server's time on the call), as in #28's stage-1 image.

    - `schedule='chunked'` (v1–v3.1): `ChunkedSchedule` without a lead: the next call goes out when a chunk ends.
    - `schedule='rtc'`: `DeclaredRTCSchedule` (positronic >= 0.4.3 evaluators only; `horizon_sec` unused).
    - `schedule='aligned'`: `ChunkedSchedule` with `inference_lead=ConstantDuration(lead_sec)` (wire
      `chunked_schedule` v3, built by 0.4.2, 0.4.3 and 0.4.4). The next call goes out `lead_sec` before the current
      chunk ends, and the answer plays from that end. Pair it with `--model.lead_skip_steps=round(lead_sec * fps)`,
      or each answer plays `lead_sec` late.
    """
    if schedule == 'chunked':
        local = ChunkedSchedule(fps, horizon_sec)
    elif schedule == 'rtc':
        local = DeclaredRTCSchedule(fps, rtc_call_after_sec, rtc_latency_max_sec)
    elif schedule == 'aligned':
        if not lead_sec > 0:
            raise ValueError(f'lead_sec must be > 0 for schedule=aligned, got {lead_sec}')
        local = ChunkedSchedule(fps, horizon_sec, inference_lead=ConstantDuration(lead_sec))
    else:
        raise ValueError(f"schedule must be 'chunked', 'rtc' or 'aligned', got {schedule!r}")
    if camside is not None:
        from roboperst.molmobot.camside import EXTERIOR_KEYS, SCOPES, CameraSideCodec, TorchPairScorer

        if camside_left_key not in EXTERIOR_KEYS:
            raise ValueError(f'camside_left_key must be one of {EXTERIOR_KEYS}, got {camside_left_key!r}')
        if camside_scope not in SCOPES:
            raise ValueError(f'camside_scope must be one of {SCOPES}, got {camside_scope!r}')
        t0 = time.monotonic()
        scorer = TorchPairScorer.load(camside, camside_sha256)
        codec = CameraSideCodec(codec, scorer, camside_left_key, camside_margin, camside_scope)
        logger.info(f'camside on (scope {camside_scope}): weights {camside} sha256 {scorer.sha256}, '
                    f'MolmoBot key {camside_left_key}, margin {camside_margin}, '
                    f'loaded once in {1000 * (time.monotonic() - t0):.0f} ms')
    if guard:  # stage-src-s2suite-v4-guard: outermost, above camside
        from roboperst.molmobot.guard import GuardCodec

        codec = GuardCodec(codec)
    if log_call_timings:  # r5: outermost, so a call the guard answers is logged too
        codec = CallTimingsLogCodec(codec)
    return PolicyDeployment(
        Sequential(local, TransformImages(640, 640, mode=ResizeMode.BOUND)), codec, compress_images=compress_images
    )


droid = pipeline
droid_exterior_2 = pipeline.override(**{'codec.obs.exterior_camera': keys.EXTERIOR_IMAGE_2,
                                         'camside_left_key': keys.EXTERIOR_IMAGE_2})
droid_flux = pipeline.override(codec=droid_flux_codec)
droid_flux_suite = pipeline.override(codec=droid_flux_suite_codec)
droid_flux_suite_guard = pipeline.override(codec=droid_flux_suite_guard_codec, guard=True, log_call_timings=True)

COMMANDS = {
    **{k: serve.override(model=router_model, pipeline=droid) for k in ('', 'serve', 'droid')},
    'droid_exterior_2': serve.override(model=router_model, pipeline=droid_exterior_2),
    'droid_flux': serve.override(model=router_model.override(route_rule='close_next_to_flux'), pipeline=droid_flux),
    # stage2-suite-v2: one GPU call at a time, MolmoBot calls first (`roboperst.molmobot.gpulock`).
    'droid_flux_suite': serve_priority.override(model=router_model.override(route_rule='suite_flux'),
                                                pipeline=droid_flux_suite),
    # stage-src-s2suite-v4-guard: droid_flux_suite with input tolerance and hold fallbacks (`roboperst.molmobot.guard`).
    # r4: with strict encode (no FLUX call encodes text under the GPU lock).
    'droid_flux_suite_guard': serve_priority.override(
        model=router_model.override(route_rule='suite_flux_lab', guard=True, flux_strict_encode=True, mem_log_sec=300.0,
                                    flux_preload=True, flux_fresh_submit=True),  # r6: preload and fresh submit
        pipeline=droid_flux_suite_guard),
    # stage2-suite-v1's server (positronic's FIFO lock), for A/B runs.
    'droid_flux_suite_fifo': serve.override(model=router_model.override(route_rule='suite_flux'),
                                            pipeline=droid_flux_suite),
}


if __name__ == '__main__':
    init_logging()
    cfn.cli(COMMANDS)
