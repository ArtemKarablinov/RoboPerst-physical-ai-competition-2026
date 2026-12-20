"""roboperst patch (r6, fork-1, 20 Nov 2026): a least-recently-used bound for BFL's per-caption caches.

`FluxActionPolicy` keeps two caches per caption on the GPU: `_ctx_cache` (the text context and its ids, keyed by the
caption or by `(caption, fixed_length)`) and `_prepared_text_cache` (the DiT's prepared text, keyed by the caption).
Upstream clears both whole when a new caption would take `_ctx_cache` past 256 entries. After such a clear every live
session's caption is gone, so each live FLUX session's next call fails the router's in-lock check and holds while its
caption is encoded again. The 16 Nov soak measured about 4.6 MiB of GPU per cached caption.

With a budget set (`FLUX3_CTX_CACHE_BUDGET`), room is made by evicting the least recently used entries instead:
- An entry used (or reported cached / ready to the router) within `FLUX3_CTX_LIVE_SEC` seconds (default 120) is live
  and is never evicted. Neither is any caption of the batch being served.
- If live entries alone would keep the cache over the budget, it stays over the budget (no hold, no clear) up to the
  upstream hard cap of 256. Past that the upstream behaviour applies unchanged: both caches are cleared whole.
- Without a budget (the variable unset or empty) the upstream behaviour is kept exactly.

Pure Python, standard library only, so it can be tested without torch.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable, Hashable, Iterable, MutableMapping

HARD_CAP = 256
DEFAULT_LIVE_SEC = 120.0


def budget_from_env() -> int | None:
    value = os.environ.get("FLUX3_CTX_CACHE_BUDGET", "").strip()
    if not value:
        return None
    budget = int(value)
    if not 1 <= budget <= HARD_CAP:
        raise ValueError(f"FLUX3_CTX_CACHE_BUDGET={value}: must be 1..{HARD_CAP}")
    return budget


def live_sec_from_env() -> float:
    value = os.environ.get("FLUX3_CTX_LIVE_SEC", "").strip()
    live = float(value) if value else DEFAULT_LIVE_SEC
    if not live >= 0:
        raise ValueError(f"FLUX3_CTX_LIVE_SEC={value}: must be >= 0")
    return live


def caption_of(key: Hashable) -> str:
    """`_ctx_cache` keys are the caption or `(caption, fixed_length)`; `_prepared_text_cache` keys are the caption."""
    return key[0] if isinstance(key, tuple) else key


class CaptionCachePolicy:
    """Decides what leaves the two caches before new captions are encoded. It owns only the last-use times."""

    def __init__(self, budget: int | None, live_sec: float = DEFAULT_LIVE_SEC, hard_cap: int = HARD_CAP,
                 clock: Callable[[], float] = time.monotonic):
        if budget is not None and not 1 <= budget <= hard_cap:
            raise ValueError(f"budget {budget}: must be 1..{hard_cap}")
        self.budget, self.live_sec, self.hard_cap, self.clock = budget, float(live_sec), hard_cap, clock
        self.used: dict[Hashable, float] = {}
        self.counts = {"evicted": 0, "clears": 0, "over_budget": 0}
        self._mu = threading.Lock()  # `touch` also runs on the encode channel's thread

    @classmethod
    def from_env(cls) -> CaptionCachePolicy:
        return cls(budget_from_env(), live_sec_from_env())

    def touch(self, keys: Iterable[Hashable]) -> None:
        now = self.clock()
        with self._mu:
            for key in keys:
                self.used[key] = now

    def make_room(self, ctx_cache: MutableMapping, prepared: MutableMapping, wanted: Iterable[Hashable],
                  n_new: int) -> bool:
        """Before `n_new` entries are added for a batch whose keys are `wanted` (already touched).

        Returns True when both caches were cleared whole (the upstream path); the caller then encodes every caption
        of the batch again, as upstream does.
        """
        with self._mu:
            return self._make_room(ctx_cache, prepared, set(wanted), n_new)

    def _make_room(self, ctx_cache, prepared, wanted, n_new):
        if self.budget is not None:
            excess = len(ctx_cache) + n_new - self.budget
            if excess > 0:
                now = self.clock()
                stale = sorted((self.used.get(k, float("-inf")), i, k) for i, k in enumerate(ctx_cache)
                               if k not in wanted)
                for last, _, key in stale:
                    if excess <= 0 or now - last <= self.live_sec:
                        break
                    del ctx_cache[key]
                    caption = caption_of(key)
                    if not any(caption_of(k) == caption for k in ctx_cache):
                        prepared.pop(caption, None)
                    self.used.pop(key, None)
                    self.counts["evicted"] += 1
                    excess -= 1
                if excess > 0:
                    self.counts["over_budget"] += 1
        if len(ctx_cache) + n_new > self.hard_cap:
            ctx_cache.clear()
            prepared.clear()
            self.used = {k: t for k, t in self.used.items() if k in wanted}
            self.counts["clears"] += 1
            return True
        for key in [k for k in self.used if k not in ctx_cache and k not in wanted]:
            del self.used[key]  # entries cleared elsewhere (reset, set_compute_dtype)
        return False
