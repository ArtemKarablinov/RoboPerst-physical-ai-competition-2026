"""BFL's FLUX backend with an `encode_only` request: captions encoded ahead of the call (stage-2 latency fix 2a).

With the text encoder kept on the CPU (`FLUX3_KEEP_TE_OFFLOAD=1`, `FLUX3_TE_CPU=1`, the L4 layout), the first FLUX
call of a session with a new caption encodes it on the CPU inside the call, while the call holds the GPU lock. This
launcher lets the router ask for that encode as soon as the session's first request arrives, before it waits for the
lock (`RouterModel.prepare`, `roboperst.molmobot.flux_client.EncodeAhead`), so the encode overlaps the queue wait.

It runs in BFL's interpreter in place of positronic's `backend.py`, which it then runs unchanged:

    <flux python> -P flux_backend.py --encode-ahead <cap> [--encode-table 16] [--encode-wait 10] \\
        --backend-script <positronic .../flux3_action/backend.py> -- <backend.py arguments>

Before `backend.py` starts it checks that the files it hooks into are the ones it was written against (`PINS`, by
sha256). On any mismatch it logs a warning, installs no hook and runs `backend.py` as it is. Otherwise it installs
two hooks:

1. `flux_action.serving.robolab._handle` gets a proxy websocket. A small frame (under `SMALL_FRAME` bytes) that
   decodes to a dict with the key `ENCODE_ONLY` is answered on the proxy and never reaches BFL's loop; every other
   frame is passed on as the same object, so `_handle` sees the same bytes as without the hook. The reply comes at
   once (`submitted`, `pending`, `encoded`, `cached`, `full`, `unsupported` or `error`); the encode runs in a worker
   thread, not on BFL's asyncio loop.
2. `flux_action.policy.text_contexts` (the name `FluxActionPolicy._contexts` calls) looks the captions up in the
   ahead table first. A hit that is done or running is used (waiting at most `--encode-wait` seconds) and removed;
   a hit still queued is cancelled; a miss, an error or a timeout falls back to the original encode, as without the
   hook. The table holds at most `--encode-table` entries, keyed by the exact caption and the fixed length; the
   oldest finished entry is evicted first, and a full table of unfinished entries answers `full`.

The ahead encode reproduces `text_contexts` exactly (the same encoder call, pinned with that file), stopping before
its last step, the move to the call's device; the in-call hit performs that step (`ctx.to(device=device,
dtype=torch.bfloat16).clone()`) on the loop thread, as the original does. Ahead and in-call encodes share one gate
(`--encode-ahead` parallel encodes at most; the bench picks it), so an in-call encode may wait for a running ahead
encode of another caption, at most one encode time.

`encode_only` acts only when the encoder stays on the CPU for good (the policy's offload flag and `FLUX3_TE_CPU=1`);
otherwise it answers `unsupported` and nothing changes.

This file imports only the standard library at the top: torch and flux_action are imported in BFL's interpreter.
`--check-pins` prints the pin report as JSON and exits (1 on a mismatch), without starting the backend.

Stage2-suite-v3-hold adds two switches, both off by default (off, the launcher is exactly v2-latency's):

- `--te-mode stream|resident` (fix 3a): the caption encoder computes in fp32 (this CPU has no native bf16). Both
  forms first make the exact cut: the decoder layers past the deepest output layer (33 of 36 stay), the vision tower
  and the unused (tied) lm_head are removed; the embedding table stays bf16 and its output is upcast, which is
  exact. `resident` converts the kept weights to fp32 once (about +10 GB of RAM). `stream` keeps them bf16 and
  upcasts one decoder layer (and the final norm) just before it runs, putting the bf16 tensors back after; the
  arithmetic is the resident model's, bit for bit (te_stream.py, 11 Nov), at about 1.6-2 s more per encoder pass.
  The form is applied on the first encode, under the gate, and checked before every encode (`EncoderForm`).
  `bf16` (default) leaves the encoder as BFL loads it.
- `--encode-port P --encode-batch K` (fix 3c): an encode worker on its own port and thread (`EncodeWorker`), so a
  request never waits for BFL's loop. It answers each caption at once (`ready`, `pending`, `failed`, `unsupported`,
  `unknown`) and again when the encode finishes; one thread encodes the queued captions in batches of at most K.
  Its results go into the same ahead table as `encode_only`'s, so the in-call hook uses them alike.

stage-src-s2suite-v4-guard r4 (14 Nov) adds a strict mode, off until the router turns it on over the worker channel
(`{"op": "strict"}`), after the backend's start-up and warm-up calls, which encode in-call as before:

- the in-call hook never encodes text. A caption that is not in BFL's context cache and has no finished entry in the
  ahead table raises `CaptionNotReady` at once (no wait under the GPU lock) and is queued on the encode worker; BFL's
  handler then closes that connection, the router answers a hold and dials anew on the next call. The router checks
  the caption with the worker right before each FLUX call (`EncodeChannel.check`), so this is a backstop for a race
  (an entry evicted between the check and the call), logged as `strict miss`;
- a worker reply echoes the request's `rid`, so the router can wait for the answer to its own check.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import importlib.util
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

ENCODE_ONLY = 'roboperst/encode_only'
SMALL_FRAME = 4096
DEFAULT_TABLE = 16
DEFAULT_WAIT_SEC = 10.0
TE_MODES = ('bf16', 'stream', 'resident')
DEFAULT_ENCODE_BATCH = 4
PRELOAD_WAIT_SEC = 600.0  # r6: the longest a preload waits for one chunk's encodes

# The files the hooks are written against: BFL's flux_action (with roboperst's policy.py patch) and positronic's
# FLUX backend (with roboperst's patch), as in the stage-2 image.
# r6: `policy` is r6's BFL layer (runs/s2-lru/bfl-r6: the LRU caption cache, `ctx_cache_touch`); the r5 pin was
# 398581d37a8d06cf..., the policy.py of r4/r5's images. Without this the r6 gate found no hook installed (27 Nov).
PINS = {
    'backend': 'f44e4448c21feb085737cc3a4374abcb26a6345b846f0ffd1fe6b8abf8811936',
    'robolab': 'f78eed26f8e292c8aeba5abadecba2327b2862ab6e583fd237483106fc04b2c4',
    'protocol': 'd9c277e50262e000a46c9a131f334eed16a362f625c5b10e727d9a5919ea8896',
    'policy': '5dee5afeb21d1ab1e83a3115b8ecb9c0b0fdcf88b51cab326e541e654f249edb',
    'text_encoder': 'fb76e4cbb8654c6007c4c9a8dc43abfb623dc164d85bbc285b79d522cb851063',
}
PIN_MODULES = {
    'robolab': 'flux_action.serving.robolab',
    'protocol': 'flux_action.serving.protocol',
    'policy': 'flux_action.policy',
    'text_encoder': 'flux_action.models.text_encoder',
}


def log(message: str) -> None:
    print(f'encode-ahead: {message}', file=sys.stderr, flush=True)


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pin_report(files: dict[str, str]) -> dict[str, dict[str, Any]]:
    """{name: {path, sha256, pinned, ok}} for the named files (a missing file is not ok)."""
    out = {}
    for name, pinned in PINS.items():
        path = files.get(name)
        try:
            digest = sha256_file(path) if path else None
        except OSError:
            digest = None
        out[name] = {'path': path, 'sha256': digest, 'pinned': pinned, 'ok': digest == pinned}
    return out


def module_files(backend_script: str) -> dict[str, str]:
    """The pinned files as BFL's interpreter resolves them."""
    files = {'backend': str(backend_script)}
    for name, module in PIN_MODULES.items():
        files[name] = importlib.import_module(module).__file__
    return files


def _touch_ctx(policy_module, policy, cache_key):
    """r6: tell BFL's LRU caption cache (`flux_action.policy.ctx_cache_touch`) that a session is about to use this
    caption, so it is not evicted before its call. A BFL without the r6 patch has no such function: nothing to do."""
    touch = getattr(policy_module, 'ctx_cache_touch', None)
    if touch is not None:
        try:
            touch(policy, cache_key)
        except Exception as e:  # noqa: BLE001 - bookkeeping only: never fail a reply over it
            log(f'ctx_cache_touch failed ({type(e).__name__}: {e})')


def _caption_key(caption: str, fixed_length: int | None) -> tuple[str, int | None]:
    return (caption, fixed_length)


class CaptionNotReady(RuntimeError):
    """r4 strict mode: the call's caption has no context yet; the router answers a hold (never an in-call encode)."""


class EncodeAhead:
    """The ahead table, the gate and both hooks. `robolab`, `protocol`, `policy_module`, `torch`: the modules."""

    def __init__(self, robolab, protocol, policy_module, torch, *, cap: int, table: int = DEFAULT_TABLE,
                 wait_sec: float = DEFAULT_WAIT_SEC, te_mode: str = 'bf16'):
        if cap < 1:
            raise ValueError(f'cap must be >= 1, got {cap}')
        if table < 1:
            raise ValueError(f'table must be >= 1, got {table}')
        if te_mode not in TE_MODES:
            raise ValueError(f'te_mode must be one of {TE_MODES}, got {te_mode!r}')
        self.robolab, self.protocol, self.policy_module, self.torch = robolab, protocol, policy_module, torch
        self.cap, self.bound, self.wait_sec = int(cap), int(table), float(wait_sec)
        self.gate = threading.BoundedSemaphore(self.cap)
        self.executor = concurrent.futures.ThreadPoolExecutor(self.cap, thread_name_prefix='encode-ahead')
        self.table: collections.OrderedDict[tuple, concurrent.futures.Future] = collections.OrderedDict()
        self.mu = threading.Lock()
        self.original_text_contexts = policy_module.text_contexts
        self.original_handle = robolab._handle
        self.counts = collections.Counter()
        self.adapter = None  # BFL's adapter, from the first connection (the encode worker reads the policy from it)
        self.form = None if te_mode == 'bf16' else EncoderForm(torch, te_mode)
        self.strict = False  # r4: set by the router (`{"op": "strict"}` on the worker channel) once serving starts
        self.worker = None  # r4: the `EncodeWorker`, which a strict miss queues the caption on
        self._commit = threading.local()  # r6: `EncodeWorker.preload` commits finished entries through the strict path

    # -- installation -------------------------------------------------------------------------------------------
    def install(self) -> None:
        original_handle = self.original_handle

        async def _handle(websocket, adapter, metadata):
            self.adapter = adapter
            return await original_handle(_ProxySocket(websocket, adapter, self), adapter, metadata)

        _handle.__wrapped__ = original_handle
        self.robolab._handle = _handle
        self.policy_module.text_contexts = self.text_contexts
        log(f'installed: cap={self.cap} table={self.bound} wait={self.wait_sec:g}s'
            + ('' if self.form is None else f' te_mode={self.form.mode}'))

    # -- the encodes --------------------------------------------------------------------------------------------
    def _formed(self, text_encoder):
        """The encoder in the `--te-mode` form (fix 3a); with `bf16` the encoder as it is. Call under the gate."""
        if self.form is not None:
            self.form.ensure(text_encoder)
        return text_encoder

    def _gated_original(self, text_encoder, captions, device, *, fixed_length=None):
        """The original `text_contexts` under the gate; retried once (a concurrent tokenizer may refuse a call)."""
        for attempt in (1, 2):
            with self.gate:
                try:
                    text_encoder = self._formed(text_encoder)
                    return self.original_text_contexts(text_encoder, captions, device, fixed_length=fixed_length)
                except Exception as e:
                    if attempt == 2:
                        raise
                    log(f'in-call encode failed ({type(e).__name__}: {e}); retrying once')
        raise AssertionError('unreachable')

    def _encode_raw(self, text_encoder, caption: str, fixed_length: int | None):
        """`text_contexts(text_encoder, [caption], ...)` up to (not including) its move to the call's device."""
        t0 = time.perf_counter()
        with self.gate, self.torch.no_grad():  # as `text_contexts` (the encoder enters inference_mode itself)
            text_encoder = self._formed(text_encoder)
            encode = getattr(text_encoder, 'forward_bucketed_batch', None)
            kwargs = {} if fixed_length is None else {'fixed_length': fixed_length}
            ctx = (encode([caption], **kwargs) if encode is not None
                   else [text_encoder.forward_bucketed(caption, **kwargs)])[0]
            ctx = ctx.clone()  # the encoder's output may be a buffer it reuses
        ms = (time.perf_counter() - t0) * 1000
        log(f'encoded caption={caption[:80]!r} ms={ms:.0f} shape={tuple(ctx.shape)}')
        return ctx

    def _encode_batch_raw(self, text_encoder, captions: list[str], fixed_length: int | None) -> list:
        """`_encode_raw` for several captions in one encoder call (the encode worker's batch, fix 3c).

        In fp32 a caption's context from a batch can differ from its single encode by one bf16 step of the output
        (cosine 0.99999988 on 12 captions, 11 Nov); in bf16 by much more (cosine 0.9955), so `--encode-batch 1` is
        the exact setting there.
        """
        with self.gate, self.torch.no_grad():
            text_encoder = self._formed(text_encoder)
            encode = getattr(text_encoder, 'forward_bucketed_batch', None)
            kwargs = {} if fixed_length is None else {'fixed_length': fixed_length}
            ctxs = (encode(list(captions), **kwargs) if encode is not None
                    else [text_encoder.forward_bucketed(c, **kwargs) for c in captions])
            return [ctx.clone() for ctx in ctxs]

    def text_contexts(self, text_encoder, captions, device, *, fixed_length=None):
        """The hook in place of `flux_action.policy.text_contexts`."""
        captions = list(captions)
        keys = [_caption_key(c, fixed_length) for c in captions]
        if self.strict or getattr(self._commit, 'on', False):  # r6: a preload commit never encodes in-call either
            return self._strict_contexts(captions, keys, device)
        with self.mu:
            futures = [self.table.get(k) for k in keys]
        # Only a call that encodes one caption uses the table: the original encodes a list in one batch, and the
        # ahead encode is a batch of one, so only then is the result the same by construction.
        if len(captions) == 1 and futures[0] is not None:
            f = futures[0]
            t0 = time.perf_counter()
            try:
                if f.cancel():  # still queued: the in-call encode is sooner
                    raise _Fallback('queued')
                ctx = f.result(timeout=self.wait_sec)
                with self.torch.no_grad():  # the last step of `text_contexts`, as it does it
                    out = [ctx.to(device=device, dtype=self.torch.bfloat16).clone()]
            except Exception as e:  # noqa: BLE001 - every failure falls back to the in-call encode
                reason = str(e) if isinstance(e, _Fallback) else f'{type(e).__name__}: {e}'
                self.counts['fallback'] += 1
                log(f'fallback caption={captions[0][:80]!r} reason={reason}')
            else:
                self.counts['used'] += 1
                log(f'used caption={captions[0][:80]!r} wait_ms={(time.perf_counter() - t0) * 1000:.0f}')
                return out
            finally:
                with self.mu:
                    for k in keys:
                        self.table.pop(k, None)
        log(f'in-call encode captions={[c[:60] for c in captions]!r}')  # r4: countable (never once strict is on)
        return self._gated_original(text_encoder, captions, device, fixed_length=fixed_length)

    def _strict_contexts(self, captions, keys, device):
        """r4: the hook with no in-call encode. Every caption needs a finished ahead entry (BFL's own cache hits never
        reach this hook); otherwise the call raises `CaptionNotReady` at once and the missing captions are queued on
        the worker. Entries are removed only when used, so a miss leaves a running encode in place."""
        with self.mu:
            futures = [self.table.get(k) for k in keys]
        missing = [c for c, f in zip(captions, futures) if f is None or not f.done() or f.cancelled()
                   or f.exception() is not None]
        if missing:
            self.counts['strict_miss'] += 1
            log(f'strict miss captions={[c[:60] for c in missing]!r} '
                f'states={["none" if f is None else ("done" if f.done() else "pending") for f in futures]!r}')
            worker = self.worker
            if worker is not None:
                for c in missing:
                    try:
                        worker.submit(c)
                    except Exception:  # noqa: BLE001 - the router resubmits after its hold anyway
                        pass
            raise CaptionNotReady(f'{len(missing)} caption(s) not encoded yet: {missing[0][:60]!r}')
        with self.torch.no_grad():  # the last step of `text_contexts`, as it does it
            out = [f.result().to(device=device, dtype=self.torch.bfloat16).clone() for f in futures]
        with self.mu:
            for k, f in zip(keys, futures):
                if self.table.get(k) is f:
                    del self.table[k]
        self.counts['used'] += len(captions)
        log(f'used caption={captions[0][:80]!r} wait_ms=0 strict')
        return out

    # -- the request ----------------------------------------------------------------------------------------------
    def encode_only(self, adapter, caption: Any) -> dict[str, Any]:
        """Answer one `encode_only` request (on BFL's loop: it only submits)."""
        reply = {ENCODE_ONLY: 'error'}
        try:
            if not isinstance(caption, str):
                reply['reason'] = f'caption is {type(caption).__name__}, not str'
                return reply
            policy = adapter.policy
            if not (getattr(policy, '_offload_text_encoder', False) and getattr(self.policy_module, '_TE_CPU', False)):
                reply[ENCODE_ONLY] = 'unsupported'
                return reply
            config = policy.config
            fixed_length = config.text_fixed_length if config.inference_profile == 'history' else None
            cache_key = caption if fixed_length is None else (caption, fixed_length)
            hit = policy._ctx_cache.get(cache_key)
            if hit is not None and hit[0].device == policy.device:
                _touch_ctx(self.policy_module, policy, cache_key)  # r6: a caption reported cached counts as used
                reply[ENCODE_ONLY] = 'cached'
                return reply
            key = _caption_key(caption, fixed_length)
            with self.mu:
                f = self.table.get(key)
                if f is not None:
                    reply[ENCODE_ONLY] = 'encoded' if f.done() else 'pending'
                    return reply
                if len(self.table) >= self.bound:
                    done = next((k for k, v in self.table.items() if v.done()), None)
                    if done is None:
                        reply[ENCODE_ONLY] = 'full'
                        return reply
                    del self.table[done]
                    self.counts['evicted'] += 1
                f = self.executor.submit(self._encode_raw, policy.text_encoder, caption, fixed_length)
                self.table[key] = f
                reply[ENCODE_ONLY] = 'submitted'
                reply['table'] = len(self.table)
            # outside `mu`: a future that is already done runs the callback here, and the callback takes `mu`
            f.add_done_callback(self._drop_failed(key))
            return reply
        except Exception as e:  # noqa: BLE001 - never fails BFL's handler
            reply[ENCODE_ONLY] = 'error'
            reply['reason'] = f'{type(e).__name__}: {e}'
            return reply
        finally:
            self.counts[reply[ENCODE_ONLY]] += 1
            log(f'request caption={str(caption)[:80]!r} reply={reply[ENCODE_ONLY]}'
                + (f' reason={reply["reason"]}' if 'reason' in reply else ''))

    def _drop_failed(self, key):
        def done(f: concurrent.futures.Future) -> None:
            if f.cancelled() or f.exception() is None:
                return
            log(f'encode failed caption={key[0][:80]!r} ({type(f.exception()).__name__}: {f.exception()})')
            with self.mu:
                if self.table.get(key) is f:
                    del self.table[key]
        return done


class EncoderForm:
    """The fp32 forms of BFL's Qwen3-VL caption encoder (fix 3a), applied in place to a `Qwen3VLEmbedder`.

    The cut (both modes) keeps `max(output_layer) + 1` decoder layers (the deepest hidden state the encoder returns
    is unchanged by the layers after it), replaces the vision tower and the lm_head by modules that refuse to run
    (text input never reaches them; the lm_head is tied to the embedding), puts every floating buffer outside the
    embedding in fp32 (the rotary frequencies, as the fp32 model has them), and upcasts the embedding's output.
    - `resident`: every kept weight but the embedding table is converted to fp32 once.
    - `stream`: the weights stay bf16; a forward pre-hook upcasts one decoder layer (or the final norm) just before
      it runs and the post-hook puts the bf16 tensors back. The embedding table is copied into anonymous memory.
    Encoder calls are serialized by a lock on its two encode methods (`stream` swaps weights during a call).
    `ensure` applies the form once and puts the dtypes and buffers right again if something cast the encoder (BFL's
    policy casts an offloaded encoder on a `.to(dtype)`; its serving path moves it without a dtype). The fp32 buffers
    (the rotary frequencies) are kept from the first application and restored from that copy, because a bf16 round
    trip would round them. It refuses a compiled encoder.
    """

    def __init__(self, torch, mode: str):
        if mode not in ('stream', 'resident'):
            raise ValueError(f'fp32 form must be stream or resident, got {mode!r}')
        self.torch, self.mode = torch, mode
        self.applied: dict[int, dict] = {}
        self.saved: dict[int, dict] = {}  # id(encoder) -> {(id(module), buffer name): fp32 copy}

    def ensure(self, enc) -> dict:
        info = self.applied.get(id(enc))
        if info is None:
            t0 = time.perf_counter()
            info = self._apply(enc)
            info['ms'] = round((time.perf_counter() - t0) * 1000)
            self.applied[id(enc)] = info
            log(f'encoder form: {json.dumps(info, sort_keys=True)}')
        elif not self._dtypes_ok(enc):
            log(f'encoder form: dtypes or buffers changed since the form was applied; re-applying {self.mode}')
            self._set_dtypes(enc)
        return info

    def _parts(self, enc):
        inner = enc.model.model
        lm = inner.language_model
        return inner, lm, lm.embed_tokens

    def _apply(self, enc) -> dict:
        torch = self.torch
        inner, lm, emb = self._parts(enc)
        layers = list(lm.layers)
        if any(hasattr(layer.forward, '_torchdynamo_orig_callable') or hasattr(layer, '_compiled_call_impl')
               and layer._compiled_call_impl is not None for layer in layers):
            raise RuntimeError('the caption encoder is compiled; the fp32 forms support the eager encoder only')
        keep = max(enc.output_layer) + 1
        head = getattr(enc.model, 'lm_head', None)
        info = {'mode': self.mode, 'layers_before': len(layers), 'keep': keep,
                'lm_head_tied': bool(head is not None and head.weight.data_ptr() == emb.weight.data_ptr())}
        lm.layers = torch.nn.ModuleList(layers[:keep])
        inner.visual = _removed_module(torch, 'vision tower')
        if head is not None:
            enc.model.lm_head = _removed_module(torch, 'lm_head')
        with torch.inference_mode(False), torch.no_grad():
            if self.mode == 'stream':
                emb.weight.data = emb.weight.data.clone()  # anonymous copy: drops the last reference into the file
        emb.register_forward_hook(_upcast_output)
        if self.mode == 'stream':
            for m in list(lm.layers) + [lm.norm]:
                m.register_forward_pre_hook(_stream_in, with_kwargs=True)
                m.register_forward_hook(_stream_out, with_kwargs=True)
            info['streamed_modules'] = len(lm.layers) + 1
        info['buffer_dtypes_before'] = sorted({str(b.dtype) for m in self._floating_outside_embedding(enc)
                                               for b in m.buffers(recurse=False)
                                               if b is not None and b.is_floating_point()})
        self._set_dtypes(enc)
        self.saved[id(enc)] = {(id(m), name): b.detach().clone() for m in self._floating_outside_embedding(enc)
                               for name, b in m.named_buffers(recurse=False)
                               if b is not None and b.is_floating_point()}
        lock = threading.RLock()
        for name in ('forward_bucketed_batch', 'forward_bucketed'):
            method = getattr(enc, name, None)
            if method is not None:
                setattr(enc, name, _locked(lock, method))
        info['param_dtypes'] = sorted({str(p.dtype) for p in enc.model.parameters()})
        info['params_b'] = round(sum(p.numel() for p in enc.model.parameters()) / 1e9, 3)
        return info

    def _floating_outside_embedding(self, enc):
        _, _, emb = self._parts(enc)
        for m in enc.model.modules():
            if m is emb:
                continue
            yield m

    def _set_dtypes(self, enc) -> None:
        torch = self.torch
        saved = self.saved.get(id(enc), {})
        with torch.inference_mode(False), torch.no_grad():
            for m in self._floating_outside_embedding(enc):
                for name, b in list(m.named_buffers(recurse=False)):
                    if b is None or not b.is_floating_point():
                        continue
                    keep = saved.get((id(m), name))
                    if keep is not None and (b.dtype != keep.dtype or not torch.equal(b, keep)):
                        m._buffers[name] = keep.clone()
                    elif keep is None and b.dtype != torch.float32:
                        m._buffers[name] = b.float()
                if self.mode == 'resident':
                    for p in m.parameters(recurse=False):
                        if p.dtype != torch.float32:
                            p.data = p.data.float()

    def _dtypes_ok(self, enc) -> bool:
        torch = self.torch
        saved = self.saved.get(id(enc), {})
        for m in self._floating_outside_embedding(enc):
            for name, b in m.named_buffers(recurse=False):
                if b is None or not b.is_floating_point():
                    continue
                keep = saved.get((id(m), name))
                if b.dtype != torch.float32 or (keep is not None and not torch.equal(b, keep)):
                    return False
            if self.mode == 'resident':
                for p in m.parameters(recurse=False):
                    if p.dtype != torch.float32:
                        return False
        return True


def _removed_module(torch, what: str):
    class Removed(torch.nn.Module):
        def forward(self, *args, **kwargs):
            raise RuntimeError(f'the caption encoder\'s {what} was removed (fix 3a: text input only)')

    return Removed()


def _upcast_output(module, args, output):
    return output.float()


def _stream_in(module, args, kwargs):
    import torch

    module._roboperst_bf16 = {n: p.data for n, p in module.named_parameters()}
    with torch.inference_mode(False), torch.no_grad():  # ordinary tensors, as the resident model's weights
        for p in module.parameters():
            p.data = p.data.float()


def _stream_out(module, args, kwargs, output):
    saved = module.__dict__.pop('_roboperst_bf16', None)
    if saved is not None:
        for n, p in module.named_parameters():
            p.data = saved[n]


def _locked(lock, method):
    def call(*args, **kwargs):
        with lock:
            return method(*args, **kwargs)

    call.__wrapped__ = method
    return call


class EncodeWorker:
    """The encode worker on its own port and thread (fix 3c); the router's side is `flux_client.EncodeChannel`.

    Protocol: one JSON object per line. The router sends `{"op": "submit", "caption": ..., "session": ...}`; the
    worker answers `{"caption": ..., "state": ...}` at once, and for a `pending` caption once more when its encode
    ends (`ready` with `ms` and `batch`, or `failed` with `reason`). States:
    - `ready`: in the policy's context cache on its device, or encoded in the ahead table;
    - `pending`: queued or encoding; `failed`: the encode raised (the entry is dropped, a new submit queues again);
    - `unsupported`: the encoder does not stay on the CPU (the call encodes it, as without the worker);
    - `unknown`: no BFL connection yet, a full table, an error, or the in-call hook took the entry over.
    One thread encodes: it takes the queued captions, up to `batch` with the same fixed length, in one encoder call.
    Results go into `EncodeAhead.table`, where the in-call hook finds them.
    """

    def __init__(self, ahead: EncodeAhead, port: int, batch: int = DEFAULT_ENCODE_BATCH, host: str = '127.0.0.1'):
        if batch < 1:
            raise ValueError(f'batch must be >= 1, got {batch}')
        import queue
        import socketserver

        self.ahead, self.batch = ahead, int(batch)
        ahead.worker = self  # r4: a strict miss queues its caption here
        self.queue: queue.Queue = queue.Queue()
        self.subs: dict[tuple, list] = {}
        self.sub_mu = threading.Lock()
        self.counts = collections.Counter()
        worker = self

        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                conn = _LineWriter(self.wfile)
                for raw in self.rfile:
                    rid = None
                    try:
                        request = json.loads(raw)
                        rid = request.get('rid')
                        if request.get('op') in ('mem', 'empty_cache'):  # r5, log only
                            conn.send(worker.memory(request['op']))
                            continue
                        if request.get('op') == 'preload':  # r6: start-up pre-encode into BFL's context cache
                            reply = worker.preload(request.get('captions'))
                            conn.send(reply if rid is None else {**reply, 'rid': rid})
                            continue
                        if request.get('op') == 'strict':  # r4: no in-call encode from now on
                            worker.ahead.strict = True
                            log('strict on: the in-call hook no longer encodes text')
                            conn.send({'op': 'strict', 'state': 'on'})
                            continue
                        caption = request.get('caption') if request.get('op') == 'submit' else None
                    except Exception:  # noqa: BLE001
                        caption = None
                    if not isinstance(caption, str):
                        conn.send({'caption': None, 'state': 'unknown', 'reason': 'bad request',
                                   **({} if rid is None else {'rid': rid})})
                        continue
                    reply = worker.submit(caption, conn)
                    if rid is not None:
                        reply = {**reply, 'rid': rid}
                    conn.send(reply)

        class Server(socketserver.ThreadingTCPServer):
            daemon_threads = True
            allow_reuse_address = True

        self.server = Server((host, int(port)), Handler)
        self.port = self.server.server_address[1]
        self.threads = [threading.Thread(target=self.server.serve_forever, name='encode-worker-serve', daemon=True),
                        threading.Thread(target=self._encode_loop, name='encode-worker', daemon=True)]

    def memory(self, op: str) -> dict[str, Any]:
        """r5: this process's torch CUDA figures in MiB (`mem`), after emptying its cache first (`empty_cache`).
        Never raises: an error is the reply."""
        reply: dict[str, Any] = {'op': op}
        try:
            cuda = self.ahead.torch.cuda
            if op == 'empty_cache':
                reply['reserved_before_mib'] = cuda.memory_reserved() >> 20
                cuda.empty_cache()
            reply.update(allocated_mib=cuda.memory_allocated() >> 20, reserved_mib=cuda.memory_reserved() >> 20,
                         max_reserved_mib=cuda.max_memory_reserved() >> 20)
        except Exception as e:  # noqa: BLE001
            reply['error'] = f'{type(e).__name__}: {e}'
        return reply

    def preload(self, captions: Any, wait_sec: float = PRELOAD_WAIT_SEC) -> dict[str, Any]:
        """r6: encode `captions` here and put their contexts in BFL's context cache, before the router serves.

        The ahead table holds `ahead.bound` entries, so the captions go in chunks of `bound - batch`: each chunk is
        submitted (the encode loop batches it), waited for (at most `wait_sec`), then committed with BFL's own
        `policy._contexts`, whose encode hook takes the finished entries through the strict path (no in-call encode;
        the entries leave the table, which frees it for the next chunk). A caption already in the cache counts as
        ready. The reply lists the ready captions and the reason for each one that is not; it never raises.
        Only for start-up: the commit changes BFL's cache, which must not happen while a FLUX call runs.
        """
        t0 = time.perf_counter()
        reply: dict[str, Any] = {'op': 'preload', 'requested': 0, 'ready': [], 'failed': {}}
        try:
            if not isinstance(captions, list) or not all(isinstance(c, str) for c in captions):
                reply['error'] = 'captions must be a list of str'
                return reply
            unique = list(dict.fromkeys(captions))
            reply['requested'] = len(unique)
            ahead = self.ahead
            adapter = ahead.adapter
            if adapter is None:
                reply['error'] = 'no backend connection yet'
                return reply
            policy = adapter.policy
            if not (getattr(policy, '_offload_text_encoder', False) and getattr(ahead.policy_module, '_TE_CPU', False)):
                reply['error'] = 'unsupported (the encoder does not stay on the CPU)'
                return reply
            config = policy.config
            fixed_length = config.text_fixed_length if config.inference_profile == 'history' else None

            def cached(caption):
                hit = policy._ctx_cache.get(caption if fixed_length is None else (caption, fixed_length))
                return hit is not None and hit[0].device == policy.device

            chunk = max(1, ahead.bound - self.batch)
            for i in range(0, len(unique), chunk):
                part = unique[i:i + chunk]
                for caption in part:
                    if not cached(caption):
                        self.submit(caption)
                with ahead.mu:
                    futures = {c: ahead.table.get(_caption_key(c, fixed_length)) for c in part}
                concurrent.futures.wait([f for f in futures.values() if f is not None], timeout=wait_sec)
                commit = []
                for caption, f in futures.items():
                    if cached(caption):
                        continue
                    if f is None:
                        reply['failed'][caption] = 'not queued'
                    elif not f.done():
                        reply['failed'][caption] = f'not encoded in {wait_sec:g} s'
                    elif f.cancelled() or f.exception() is not None:
                        reply['failed'][caption] = 'encode failed' if not f.cancelled() else 'cancelled'
                    else:
                        commit.append(caption)
                if commit:
                    ahead._commit.on = True
                    try:
                        with ahead.torch.no_grad():
                            policy._contexts(commit, policy.device, fixed_length=fixed_length)
                    except Exception as e:  # noqa: BLE001 - the chunk is reported, the next one goes on
                        for caption in commit:
                            reply['failed'][caption] = f'commit failed ({type(e).__name__}: {e})'
                    finally:
                        ahead._commit.on = False
                for caption in part:
                    if cached(caption):
                        reply['ready'].append(caption)
                        reply['failed'].pop(caption, None)
                    else:
                        reply['failed'].setdefault(caption, 'not in the cache after the commit')
            self.counts['preloaded'] += len(reply['ready'])
        except Exception as e:  # noqa: BLE001 - never fails the worker
            reply['error'] = f'{type(e).__name__}: {e}'
        finally:
            reply['ms'] = round((time.perf_counter() - t0) * 1000)
            log(f'preload requested={reply["requested"]} ready={len(reply["ready"])} failed={len(reply["failed"])} '
                f'ms={reply["ms"]}' + (f' error={reply["error"]}' if 'error' in reply else ''))
        return reply

    def start(self) -> 'EncodeWorker':
        for t in self.threads:
            t.start()
        log(f'encode worker on port {self.port}, batch {self.batch}')
        return self

    def stop(self) -> None:
        self.queue.put(None)
        self.server.shutdown()
        self.server.server_close()

    # -- requests -------------------------------------------------------------------------------------------------
    def submit(self, caption: str, conn=None) -> dict[str, Any]:
        reply = {'caption': caption, 'state': 'unknown'}
        try:
            ahead = self.ahead
            adapter = ahead.adapter
            if adapter is None:
                reply['reason'] = 'no backend connection yet'
                return reply
            policy = adapter.policy
            if not (getattr(policy, '_offload_text_encoder', False) and getattr(ahead.policy_module, '_TE_CPU', False)):
                reply['state'] = 'unsupported'
                return reply
            config = policy.config
            fixed_length = config.text_fixed_length if config.inference_profile == 'history' else None
            cache_key = caption if fixed_length is None else (caption, fixed_length)
            hit = policy._ctx_cache.get(cache_key)
            if hit is not None and hit[0].device == policy.device:
                _touch_ctx(ahead.policy_module, policy, cache_key)  # r6: a caption reported ready counts as used
                reply['state'] = 'ready'
                return reply
            key = _caption_key(caption, fixed_length)
            with ahead.mu:
                f = ahead.table.get(key)
                if f is None:
                    if len(ahead.table) >= ahead.bound:
                        done = next((k for k, v in ahead.table.items() if v.done()), None)
                        if done is None:
                            reply['reason'] = 'table full'
                            return reply
                        del ahead.table[done]
                        ahead.counts['evicted'] += 1
                    f = concurrent.futures.Future()
                    ahead.table[key] = f
                    new = True
                else:
                    new = False
                # Under `sub_mu`: a future seen unfinished here notifies this connection (its callbacks run after
                # `done()` turns true and pop the subscribers under the same lock); one seen finished is answered here.
                with self.sub_mu:
                    pending = not f.done()
                    if pending and conn is not None:
                        self.subs.setdefault(key, []).append(conn)
                if pending:
                    reply['state'] = 'pending'
                elif f.cancelled():
                    reply['reason'] = 'taken over by the call'
                elif f.exception() is not None:
                    reply['state'] = 'failed'
                    reply['reason'] = f'{type(f.exception()).__name__}: {f.exception()}'
                else:
                    reply['state'] = 'ready'
            if new:
                f.add_done_callback(ahead._drop_failed(key))
                f.add_done_callback(self._notify(key))
                self.queue.put((key, f, policy.text_encoder))
            return reply
        except Exception as e:  # noqa: BLE001 - never fails the worker
            reply['state'] = 'unknown'
            reply['reason'] = f'{type(e).__name__}: {e}'
            return reply
        finally:
            self.counts[reply['state']] += 1
            log(f'worker request caption={caption[:80]!r} reply={reply["state"]}'
                + (f' reason={reply["reason"]}' if 'reason' in reply else ''))

    def _notify(self, key):
        def done(f: concurrent.futures.Future) -> None:
            with self.sub_mu:
                conns = self.subs.pop(key, [])
            if f.cancelled():
                message = {'caption': key[0], 'state': 'unknown', 'reason': 'taken over by the call'}
            elif f.exception() is not None:
                message = {'caption': key[0], 'state': 'failed',
                           'reason': f'{type(f.exception()).__name__}: {f.exception()}'}
            else:
                message = {'caption': key[0], 'state': 'ready', **getattr(f, 'roboperst_info', {})}
            for conn in conns:
                conn.send(message)
        return done

    # -- the encodes --------------------------------------------------------------------------------------------------
    def _encode_loop(self) -> None:
        import queue

        carry: list = []
        while True:
            item = carry.pop(0) if carry else self.queue.get()
            if item is None:
                return
            group, rest = [item], []
            while len(group) < self.batch:
                try:
                    nxt = carry.pop(0) if carry else self.queue.get_nowait()
                except queue.Empty:
                    break
                if nxt is None:
                    rest.append(None)
                    break
                (group if nxt[0][1] == item[0][1] and nxt[2] is item[2] else rest).append(nxt)
            carry = rest + carry
            live = [(key, f, enc) for key, f, enc in group if f.set_running_or_notify_cancel()]
            if not live:
                continue
            captions = [key[0] for key, _, _ in live]
            t0 = time.perf_counter()
            try:
                ctxs = self.ahead._encode_batch_raw(live[0][2], captions, live[0][0][1])
                if len(ctxs) != len(live):
                    raise RuntimeError(f'the encoder returned {len(ctxs)} contexts for {len(live)} captions')
            except BaseException as e:  # noqa: BLE001 - every caption of the batch fails; the worker goes on
                log(f'worker encode failed batch={len(live)} ({type(e).__name__}: {e})')
                for _, f, _ in live:
                    f.set_exception(e)
                continue
            ms = round((time.perf_counter() - t0) * 1000)
            log(f'worker encoded batch={len(live)} ms={ms} captions={[c[:40] for c in captions]!r}')
            for (_, f, _), ctx in zip(live, ctxs):
                f.roboperst_info = {'ms': ms, 'batch': len(live)}
                f.set_result(ctx)


class _LineWriter:
    def __init__(self, wfile):
        self.wfile, self.mu = wfile, threading.Lock()

    def send(self, message: dict) -> None:
        try:
            with self.mu:
                self.wfile.write((json.dumps(message) + '\n').encode())
                self.wfile.flush()
        except Exception:  # noqa: BLE001 - the router left; its next connection asks again
            pass


class _Fallback(Exception):
    pass


class _ProxySocket:
    """BFL's websocket, with `encode_only` frames answered here and every other frame passed on unchanged."""

    def __init__(self, websocket, adapter, ahead: EncodeAhead):
        self._ws, self._adapter, self._ahead = websocket, adapter, ahead

    async def recv(self, *args, **kwargs):
        while True:
            message = await self._ws.recv(*args, **kwargs)
            caption = self._encode_only_caption(message)
            if caption is _NOT_ENCODE_ONLY:
                return message
            reply = self._ahead.encode_only(self._adapter, caption)
            await self._ws.send(self._ahead.protocol.Packer().pack(reply))

    def _encode_only_caption(self, message):
        if not isinstance(message, (bytes, bytearray)) or len(message) >= SMALL_FRAME:
            return _NOT_ENCODE_ONLY
        try:
            request = self._ahead.protocol.unpackb(message)
        except Exception:  # noqa: BLE001 - not ours: BFL decodes it and answers as it always does
            return _NOT_ENCODE_ONLY
        if isinstance(request, dict) and ENCODE_ONLY in request:
            return request[ENCODE_ONLY]
        return _NOT_ENCODE_ONLY

    def __getattr__(self, name):
        return getattr(self._ws, name)


_NOT_ENCODE_ONLY = object()


def run_backend(backend_script: str, argv: list[str]) -> None:
    spec = importlib.util.spec_from_file_location('flux3_backend', backend_script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main(argv)


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    backend_argv: list[str] = []
    if '--' in argv:
        i = argv.index('--')
        argv, backend_argv = argv[:i], argv[i + 1:]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--backend-script', required=True)
    parser.add_argument('--encode-ahead', type=int, default=1, help='parallel encodes at most (the gate)')
    parser.add_argument('--encode-table', type=int, default=DEFAULT_TABLE)
    parser.add_argument('--encode-wait', type=float, default=DEFAULT_WAIT_SEC)
    parser.add_argument('--te-mode', choices=TE_MODES, default='bf16', help='fix 3a: the caption encoder form')
    parser.add_argument('--encode-port', type=int, default=0, help='fix 3c: the encode worker port (0: no worker)')
    parser.add_argument('--encode-batch', type=int, default=DEFAULT_ENCODE_BATCH, help='fix 3c: captions per encode')
    parser.add_argument('--check-pins', action='store_true')
    args = parser.parse_args(argv)
    if args.encode_batch < 1:
        parser.error(f'--encode-batch must be >= 1, got {args.encode_batch}')
    if not 0 <= args.encode_port <= 65535:
        parser.error(f'--encode-port must be 0-65535, got {args.encode_port}')

    report = pin_report(module_files(args.backend_script))
    ok = all(r['ok'] for r in report.values())
    if args.check_pins:
        print(json.dumps(report, indent=2, sort_keys=True))
        raise SystemExit(0 if ok else 1)
    if ok:
        import torch
        from flux_action import policy as policy_module
        from flux_action.serving import protocol, robolab

        ahead = EncodeAhead(robolab, protocol, policy_module, torch, cap=args.encode_ahead, table=args.encode_table,
                            wait_sec=args.encode_wait, te_mode=args.te_mode)
        ahead.install()
        if args.encode_port:
            EncodeWorker(ahead, args.encode_port, args.encode_batch).start()
    else:
        bad = ', '.join(f'{n} {r["sha256"]} (pinned {r["pinned"][:16]})' for n, r in report.items() if not r['ok'])
        log(f'WARNING pins do not match, no hook installed, backend runs as it is: {bad}')
    run_backend(args.backend_script, backend_argv)


if __name__ == '__main__':
    main()
