"""EGM store LRU order, on a fake region (no GPU)."""

import unittest

from sglang.srt.mem_cache.storage.egm.service import ALIGN, EXISTS, FULL, SlotStore
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def _store(slots, lru_order="batch", clock=None):
    return SlotStore(
        region=None,
        capacity=slots * ALIGN,
        lru_order=lru_order,
        clock=clock or _Clock(),
    )


def _write(store, keys, evict=True):
    token, offsets, _ = store.alloc(keys, ALIGN, evict=evict)
    if any(o >= 0 for o in offsets):
        store.commit(token)
    return offsets


def _evicted_by_next_write(store, key="next"):
    before = set(store.objects)
    _write(store, [key])
    return before - set(store.objects)


class TestSlotStoreOrder(unittest.TestCase):
    def test_batch_order_evicts_a_prefix_tail_first(self):
        for order, victim in (("batch", "k2"), ("prefix", "k0")):
            store = _store(3, order)
            _write(store, ["k0", "k1", "k2"])
            self.assertEqual(_evicted_by_next_write(store), {victim}, order)

    def test_commit_keeps_the_held_head_newer_than_the_new_tail(self):
        # The head is touched at alloc, the tail lands at commit; batch order must
        # still leave the head newest, prefix order keeps the tail newest.
        for order, victim in (("batch", "k3"), ("prefix", "k0")):
            store = _store(4, order)
            _write(store, ["k0", "k1"])
            offsets = _write(store, ["k0", "k1", "k2", "k3"])
            self.assertEqual(offsets[:2], [EXISTS, EXISTS])
            self.assertEqual(_evicted_by_next_write(store), {victim}, order)

    def test_acquire_touches_in_the_same_order(self):
        for order, victim in (("batch", "k2"), ("prefix", "k0")):
            store = _store(3, order)
            _write(store, ["k0", "k1", "k2"])
            token, _, _ = store.acquire(["k0", "k1", "k2"])
            store.release(token)
            self.assertEqual(_evicted_by_next_write(store), {victim}, order)

    def test_alloc_never_evicts_its_own_held_prefix(self):
        for order in ("batch", "prefix"):
            store = _store(2, order)
            _write(store, ["k0"])
            _write(store, ["other"])  # k0 is now the oldest
            offsets = _write(store, ["k0", "k1"])
            self.assertEqual(offsets[0], EXISTS, order)
            self.assertIn("k0", store.objects, order)
            self.assertNotIn("other", store.objects, order)

    def test_a_lease_blocks_eviction_until_it_lapses(self):
        clock = _Clock()
        store = _store(1, clock=clock)
        _write(store, ["k0"])
        store.acquire(["k0"], ttl_ms=1000)  # never released, like a lookup lease
        self.assertEqual(_write(store, ["k1"]), [FULL])
        clock.now = 2.0
        store.reap()
        self.assertEqual(_evicted_by_next_write(store, "k1"), {"k0"})


if __name__ == "__main__":
    unittest.main()
