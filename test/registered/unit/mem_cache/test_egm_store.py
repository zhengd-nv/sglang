"""EGM store LRU order and the linker's write-store plan, on fake stores (no GPU)."""

import unittest
from types import SimpleNamespace

import numpy as np

from sglang.srt.mem_cache.storage.egm.linker import EGMDirectLinker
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


class _FakeClient:
    def __init__(self, store_id, fail=False):
        self.store_id, self.fail = store_id, fail
        self.acquired = []

    def acquire(self, keys, ttl_ms=None):
        self.acquired.append(list(keys))
        return None if self.fail else ("token", [0] * len(keys), 1e9)


class _FakeStores:
    def __init__(self, clients):
        self.clients = {c.store_id: c for c in clients}

    def ids(self):
        return list(self.clients)

    def hold(self, store_id):
        return self.clients.get(store_id)

    def unhold(self, client):
        pass


def _linker(write_ids, clients=(), master=None):
    linker = EGMDirectLinker.__new__(EGMDirectLinker)
    linker.write_ids = list(write_ids)
    linker.write_id = write_ids[0]
    linker.master = master
    linker.no_spill = False
    linker._evict_turn = 0
    linker.lease_ttl_ms = None
    linker.stores = _FakeStores(clients)
    linker.audits = []
    linker._audit = lambda op, **fields: linker.audits.append((op, fields))
    return linker


class TestWritePlan(unittest.TestCase):
    def test_one_write_store_keeps_the_single_store_plan(self):
        self.assertEqual(_linker(["a"])._write_plan(), [("a", True)])
        with_master = _linker(["a"], master=object())
        self.assertEqual(
            with_master._write_plan(), [("a", False), (None, False), ("a", True)]
        )

    def test_write_stores_fill_first_then_take_turns_evicting(self):
        linker = _linker(["a", "b"], master=object())
        fill = [("a", False), ("b", False), (None, False)]
        self.assertEqual(linker._write_plan(), fill + [("a", True), ("b", True)])
        self.assertEqual(linker._write_plan(), fill + [("b", True), ("a", True)])

    def test_a_page_held_by_a_write_store_is_only_written_there(self):
        linker = _linker(["a", "b"], master=object())
        written = []

        def write_step(*, store_id, keys, rows, pending, evict):
            idx = np.flatnonzero(pending)
            written.append((store_id, evict, [keys[i] for i in idx]))
            # Every store takes all it is offered.
            left = np.zeros_like(pending)
            return left, dict(store=store_id, evict=evict, new=0, dedup=0, full=0)

        linker._keys = lambda keys: list(keys)
        linker._entry_rows = lambda by_name: np.zeros((1, 4), dtype=np.uint64)
        linker._holders = lambda keys: [None, "b", "remote", None]
        linker._place = lambda pages: None
        linker._write_step = write_step
        by_name = {"kv": SimpleNamespace(keys=["p0", "p1", "p2", "p3"])}
        ready = SimpleNamespace(synchronize=lambda: None)
        self.assertTrue(linker._offload_one(by_name, ready, 0.0))
        # p1 stays on b (its holder), p2 is held elsewhere and skipped.
        self.assertEqual(written, [("a", False, ["p0", "p3"]), ("b", False, ["p1"])])


class TestLookupLease(unittest.TestCase):
    def test_a_failed_store_lease_ends_the_hit_at_its_first_page(self):
        a, b = _FakeClient("a"), _FakeClient("b", fail=True)
        linker = _linker(["a"], clients=[a, b])
        keys = ["p0", "p1", "p2", "p3"]
        holders = ["a", "a", "b", "a"]
        self.assertEqual(linker._lease_prefix("r", keys, holders), ["a", "a"])
        self.assertEqual(a.acquired, [["p0", "p1", "p3"]])
        self.assertEqual(b.acquired, [["p2"]])


if __name__ == "__main__":
    unittest.main()
