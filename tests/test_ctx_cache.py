"""r6 LRU caption cache (`flux_action/ctx_cache.py`), fork-1, 20 Nov 2026. Pure Python: runs on the Mac without torch.

    python -m unittest discover -s runs/s2-lru/tests -v      (from the repo root)

- `LegacyTests`: without a budget the policy is upstream's `_contexts` exactly (clear both caches past 256).
- `BudgetTests`: least recently used first; never a caption of the batch, never a live one; prepared text leaves with
  its context; live overflow stays (no clear) up to 256; past 256 the upstream clear.
- `TouchTests`: a caption reported cached / ready to the router (r6 `_touch_ctx`) is not evicted before its call;
  touch is safe from another thread.
- `MixTests`: a stage-2-like stream (12 concurrent sessions, RoboLab full_120 captions plus MolmoSpaces close /
  next-to captions) with > 128 and > 256 distinct captions. r6 at budget 160: no hold, no clear, the entry bound holds,
  and the GPU estimate stays under 22 500 MiB. The upstream clear at 256 and the plain cap 128 do hold.
"""

import importlib.util
import pathlib
import random
import threading
import unittest

HERE = pathlib.Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    'ctx_cache', HERE.parent / 'patches/ctx_cache.py')
cc = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cc)

MIB_PER_CAPTION = 4.6   # 16 Nov soak: 672 MiB over 145 new captions
BASE_MIB = 21_600       # the soak's co-resident level extrapolated to an empty cache (22 387 - 171 x 4.6)
GATE_MIB = 22_500
R6_BUDGET = 160         # 21 600 + 160 x 4.6 = 22 336 MiB, 164 MiB under the gate


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class FakePolicy:
    """`FluxActionPolicy._contexts` as patched in r6, with the encoder replaced by a counter."""

    def __init__(self, cache_policy, fixed_length=None):
        self.ctx, self.prepared, self.p, self.fixed = {}, {}, cache_policy, fixed_length
        self.encoded = 0

    def key(self, c):
        return c if self.fixed is None else (c, self.fixed)

    def contexts(self, captions):
        keys = {c: self.key(c) for c in captions}
        wanted = set(captions)
        self.p.touch(keys[c] for c in wanted)
        todo = sorted(c for c in wanted if keys[c] not in self.ctx)
        if todo:
            if self.p.make_room(self.ctx, self.prepared, [keys[c] for c in wanted], len(todo)):
                todo = sorted(wanted)
            self.encoded += len(todo)
            for c in todo:
                self.ctx[keys[c]] = ('ctx', c)
        for c in captions:
            self.prepared.setdefault(c, ('prep', c))  # `_prepared_text`, filled on the call
        return [self.ctx[keys[c]] for c in captions]


def upstream_contexts(ctx, prepared, captions):
    """The unpatched code path (policy.py before r6)."""
    wanted = set(captions)
    todo = sorted(c for c in wanted if c not in ctx)
    if todo:
        if len(ctx) + len(todo) > 256:
            ctx.clear()
            prepared.clear()
            todo = sorted(wanted)
        for c in todo:
            ctx[c] = ('ctx', c)
    for c in captions:
        prepared.setdefault(c, ('prep', c))


class LegacyTests(unittest.TestCase):
    def test_identical_to_upstream_on_a_random_stream(self):
        rng = random.Random(7)
        p = FakePolicy(cc.CaptionCachePolicy(None, clock=Clock()))
        ctx, prepared = {}, {}
        for _ in range(3000):
            batch = [f'c{rng.randrange(600)}' for _ in range(rng.choice([1, 1, 1, 4]))]
            p.contexts(batch)
            upstream_contexts(ctx, prepared, batch)
            self.assertEqual(p.ctx, ctx)
            self.assertEqual(p.prepared, prepared)
        self.assertGreater(p.p.counts['clears'], 5)
        self.assertEqual(p.p.counts['evicted'], 0)

    def test_env(self):
        import os
        from unittest import mock
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(cc.budget_from_env())
            self.assertEqual(cc.live_sec_from_env(), 120.0)
        with mock.patch.dict(os.environ, {'FLUX3_CTX_CACHE_BUDGET': '160', 'FLUX3_CTX_LIVE_SEC': '60'}):
            p = cc.CaptionCachePolicy.from_env()
            self.assertEqual((p.budget, p.live_sec), (160, 60.0))
        for bad in ('0', '257', 'x'):
            with mock.patch.dict(os.environ, {'FLUX3_CTX_CACHE_BUDGET': bad}), self.assertRaises(ValueError):
                cc.budget_from_env()
        with mock.patch.dict(os.environ, {'FLUX3_CTX_LIVE_SEC': '-1'}), self.assertRaises(ValueError):
            cc.live_sec_from_env()


class BudgetTests(unittest.TestCase):
    def make(self, budget=4, live=10.0, fixed=None):
        clock = Clock()
        return FakePolicy(cc.CaptionCachePolicy(budget, live, clock=clock), fixed), clock

    def test_least_recently_used_goes_first(self):
        p, clock = self.make()
        for c in 'abcd':
            p.contexts([c])
            clock.t += 20
        p.contexts(['a'])            # a is now the most recent
        clock.t += 20
        p.contexts(['e'])
        self.assertEqual(sorted(p.ctx), ['a', 'c', 'd', 'e'])
        self.assertNotIn('b', p.prepared)
        self.assertEqual(p.p.counts, {'evicted': 1, 'clears': 0, 'over_budget': 0})

    def test_live_entries_stay_over_budget(self):
        p, clock = self.make(budget=4, live=10.0)
        for c in 'abcdef':           # all used within 10 s
            p.contexts([c])
            clock.t += 1
        self.assertEqual(len(p.ctx), 6)
        self.assertEqual(p.p.counts['evicted'], 0)
        self.assertGreater(p.p.counts['over_budget'], 0)
        self.assertEqual(p.p.counts['clears'], 0)
        clock.t += 60                # now all stale: the next new caption brings it back to the budget
        p.contexts(['g'])
        self.assertEqual(len(p.ctx), 4)
        self.assertIn('g', p.ctx)

    def test_batch_captions_are_never_evicted(self):
        p, clock = self.make(budget=2, live=0.0)
        p.contexts(['a', 'b'])
        clock.t += 5
        p.contexts(['a', 'c'])      # b goes, a (in the batch) stays
        self.assertEqual(sorted(p.ctx), ['a', 'c'])

    def test_hard_cap_falls_back_to_the_upstream_clear(self):
        clock = Clock()
        p = FakePolicy(cc.CaptionCachePolicy(8, 1e9, hard_cap=10, clock=clock))
        for i in range(10):
            p.contexts([f'c{i}'])
        self.assertEqual(len(p.ctx), 10)
        p.contexts(['c0', 'new'])    # 10 live + 1 > hard cap: clear both, re-encode the batch
        self.assertEqual(sorted(p.ctx), ['c0', 'new'])
        self.assertEqual(sorted(p.prepared), ['c0', 'new'])
        self.assertEqual(p.p.counts['clears'], 1)

    def test_fixed_length_keys(self):
        p, clock = self.make(budget=2, live=0.0, fixed=77)
        p.contexts(['a'])
        clock.t += 1
        p.contexts(['b'])
        clock.t += 1
        p.contexts(['c'])
        self.assertEqual(sorted(p.ctx), [('b', 77), ('c', 77)])
        self.assertEqual(sorted(p.prepared), ['b', 'c'])

    def test_used_times_are_pruned(self):
        p, clock = self.make(budget=3, live=0.0)
        for i in range(50):
            p.contexts([f'c{i}'])
            clock.t += 1
        self.assertLessEqual(len(p.p.used), 3)

    def test_budget_bounds(self):
        with self.assertRaises(ValueError):
            cc.CaptionCachePolicy(0)
        with self.assertRaises(ValueError):
            cc.CaptionCachePolicy(257)


class TouchTests(unittest.TestCase):
    def test_reported_cached_caption_survives_until_its_call(self):
        clock = Clock()
        p = FakePolicy(cc.CaptionCachePolicy(3, 120.0, clock=clock))
        for c in 'xab':
            p.contexts([c])
            clock.t += 200          # x, a, b: each stale by the time of the next
        # a new session's encode_only finds x cached: r6's `_touch_ctx` touches it
        p.p.touch(['x'])
        p.contexts(['new'])         # another session's call needs room
        self.assertIn('x', p.ctx)   # x stays for its call; the stale a went instead
        self.assertNotIn('a', p.ctx)
        before = p.encoded
        p.contexts(['x'])
        self.assertEqual(p.encoded, before)  # a hit: no hold, no encode

    def test_touch_from_another_thread(self):
        clock = Clock()
        p = FakePolicy(cc.CaptionCachePolicy(16, 0.0, clock=clock))
        stop = threading.Event()
        errors = []

        def toucher():
            i = 0
            while not stop.is_set():
                try:
                    p.p.touch([f'c{i % 500}'])
                except Exception as e:  # noqa: BLE001
                    errors.append(e)
                i += 1

        t = threading.Thread(target=toucher)
        t.start()
        try:
            for i in range(5000):
                clock.t += 0.01
                p.contexts([f'c{i % 500}'])
        finally:
            stop.set()
            t.join()
        self.assertEqual(errors, [])
        self.assertLessEqual(len(p.ctx), 16)


def run_mix(cache_policy, n_robolab=120, n_ms=60, sessions=12, minutes=240, seed=0):
    """Closed-loop stream of FLUX calls. Each session holds one caption for 20-60 calls; one FLUX call in the server
    every 0.5 s on average (lock-bound); a new session starts with a random caption from the pool and reports it
    to the backend first (encode_only), as the router does. A call whose caption is missing after the session's first
    call is a hold (the in-lock check fails and the caption is encoded again)."""
    rng = random.Random(seed)
    clock = cache_policy.clock
    pool = [f'robolab task {i}' for i in range(n_robolab)] + [f'molmo_spaces close/next-to {i}' for i in range(n_ms)]
    p = FakePolicy(cache_policy)
    live = []
    stats = {'calls': 0, 'holds': 0, 'first_misses': 0, 'peak_entries': 0, 'sessions': 0, 'distinct': set()}

    def new_session():
        caption = rng.choice(pool)
        stats['sessions'] += 1
        stats['distinct'].add(caption)
        if caption in p.ctx:
            cache_policy.touch([caption])  # `_touch_ctx` on the encode_only 'cached' reply
        return {'caption': caption, 'left': rng.randint(20, 60), 'first': True}

    live = [new_session() for _ in range(sessions)]
    end = clock.t + minutes * 60
    while clock.t < end:
        s = rng.choice(live)
        clock.t += rng.uniform(0.3, 0.7)
        if s['caption'] not in p.ctx:
            if s['first']:
                stats['first_misses'] += 1   # a cold caption: encode-ahead's job, as today
            else:
                stats['holds'] += 1
        p.contexts([s['caption']])
        stats['calls'] += 1
        s['first'] = False
        s['left'] -= 1
        stats['peak_entries'] = max(stats['peak_entries'], len(p.ctx))
        if s['left'] == 0:
            live[live.index(s)] = new_session()
    stats['distinct'] = len(stats['distinct'])
    stats.update(p.p.counts)
    return stats


class MixTests(unittest.TestCase):
    def check_r6(self, n_ms):
        for seed in range(3):
            st = run_mix(cc.CaptionCachePolicy(R6_BUDGET, 120.0, clock=Clock()), n_ms=n_ms, seed=seed)
            self.assertEqual(st['holds'], 0, st)
            self.assertEqual(st['clears'], 0, st)
            self.assertLessEqual(st['peak_entries'], R6_BUDGET, st)
            self.assertLessEqual(BASE_MIB + st['peak_entries'] * MIB_PER_CAPTION, GATE_MIB, st)
        return st

    def test_over_128_distinct(self):
        st = self.check_r6(n_ms=60)               # 180 in the pool
        self.assertGreater(st['distinct'], 128)
        # the plain cap 128 (upstream clear at 128) holds live sessions on this stream
        cap128 = run_mix(cc.CaptionCachePolicy(None, hard_cap=128, clock=Clock()), n_ms=60)
        self.assertGreater(cap128['clears'], 0)
        self.assertGreater(cap128['holds'], 0)

    def test_over_256_distinct(self):
        st = self.check_r6(n_ms=200)              # 320 in the pool
        self.assertGreater(st['distinct'], 256)
        self.assertGreater(st['evicted'], 0)
        up = run_mix(cc.CaptionCachePolicy(None, clock=Clock()), n_ms=200)
        self.assertGreater(up['clears'], 0)
        self.assertGreater(up['holds'], 0)


if __name__ == '__main__':
    unittest.main()
