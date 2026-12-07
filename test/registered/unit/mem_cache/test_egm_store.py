"""EGM store LRU order and the linker's write-store plan, on fake stores (no GPU)."""

import time
import unittest
from collections import Counter, OrderedDict
from queue import Queue
from types import SimpleNamespace

import numpy as np

from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.storage.egm import linker as egm_linker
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

    def test_touch_moves_a_prefix_after_later_writes_and_leaves_it_evictable(self):
        # Untouched, the prefix's tail k2 is the oldest page. A touch must make the
        # later page x the oldest, keep the head newest, skip a key evicted since,
        # and pin nothing, so the tail is still the next victim after x.
        store = _store(4)
        _write(store, ["k0", "k1", "k2"])
        _write(store, ["x"])
        self.assertEqual(store.touch(["k0", "k1", "k2", "gone"]), 3)
        self.assertEqual(_evicted_by_next_write(store, "n0"), {"x"})
        self.assertEqual(_evicted_by_next_write(store, "n1"), {"k2"})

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

    def test_renew_keeps_a_lease_past_its_first_deadline(self):
        clock = _Clock()
        store = _store(1, clock=clock)
        _write(store, ["k0"])
        token, _, _ = store.acquire(["k0"], ttl_ms=1000)
        clock.now = 0.8
        self.assertEqual(store.renew(token, ttl_ms=1000), 1000)
        clock.now = 1.5  # past the first deadline, inside the renewed one
        store.reap()
        self.assertEqual(_write(store, ["k1"]), [FULL])
        store.release(token)
        self.assertIsNone(store.renew(token))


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


class _Ready:
    def __init__(self, calls):
        self.calls = calls

    def synchronize_indices(self):
        self.calls.append("indices")

    def synchronize(self):
        self.calls.append("forward")


class _RenewClient:
    store_id = "a"

    def __init__(self, calls, lapsed=False):
        self.calls, self.lapsed = calls, lapsed

    def renew(self, token, ttl_ms=None):
        self.calls.append("renew")
        return None if self.lapsed else time.monotonic() + 10.0


def _load_linker(
    calls, *, overlap, num_layers=2, lease_s=10.0, layer_s=0.0, client=None
):
    linker = _linker(["a"])
    linker.overlap_load_prep = overlap
    linker.lease_renewals = 4
    linker.lease_ttl_ms = None
    linker.num_layers = num_layers
    linker._routes = {}
    linker._keys = lambda keys: list(keys)
    linker._entry_rows = lambda t: np.zeros((1, len(t[PoolName.KV].keys)), np.uint64)
    linker._take_fault = lambda name: None
    linker.layout = SimpleNamespace(local_pages=lambda rows: rows)
    client = client or _RenewClient(calls)

    def acquire_all(keys):
        calls.append("pin")
        return [
            (
                client,
                np.arange(len(keys)),
                "t",
                [0] * len(keys),
                time.monotonic() + lease_s,
            )
        ]

    def read_plan(groups, local):
        calls.append("plan")
        return ["g"], list(range(num_layers))

    def wait_group(batch, index):
        time.sleep(layer_s)
        return SimpleNamespace(groups_done=index + 1, state=None, error=None)

    linker._acquire_all = acquire_all
    linker._read_plan = read_plan
    linker.reader = SimpleNamespace(
        read=lambda groups: calls.append("copy") or "batch", wait_group=wait_group
    )
    linker.layer_done_counter = SimpleNamespace(complete=lambda index, layer: None)
    linker._finish_batch = lambda batch: None
    linker._release_quietly = lambda client, token: calls.append("release")
    linker.stores = SimpleNamespace(unhold=lambda client: None)
    pending = {"r": {PoolName.KV: SimpleNamespace(keys=["p0", "p1"])}}
    return linker, pending


class TestLoadBatch(unittest.TestCase):
    def test_overlap_builds_the_load_before_waiting_for_the_forward(self):
        for overlap, order in (
            (True, ["indices", "pin", "plan", "forward", "copy", "release"]),
            (False, ["forward", "pin", "plan", "copy", "release"]),
        ):
            calls = []
            linker, pending = _load_linker(calls, overlap=overlap)
            linker._load_batch(0, pending, _Ready(calls), time.perf_counter())
            self.assertEqual(calls, order, overlap)
            load = next(f for op, f in linker.audits if op == "load")
            self.assertEqual(load["renewals"], 0)

    def test_a_long_load_renews_its_pins_between_layers(self):
        calls = []
        linker, pending = _load_linker(
            calls, overlap=True, num_layers=3, lease_s=0.4, layer_s=0.12
        )
        linker._load_batch(0, pending, _Ready(calls), time.perf_counter())
        self.assertIn("renew", calls)
        load = next(f for op, f in linker.audits if op == "load")
        self.assertGreaterEqual(load["renewals"], 1)

    def test_a_lapsed_renewal_fails_the_load_and_still_releases(self):
        calls = []
        client = _RenewClient(calls, lapsed=True)
        linker, pending = _load_linker(
            calls, overlap=True, num_layers=3, lease_s=0.4, layer_s=0.12, client=client
        )
        with self.assertRaisesRegex(RuntimeError, "lapsed before it was renewed"):
            linker._load_batch(0, pending, _Ready(calls), time.perf_counter())
        self.assertEqual(calls[-1], "release")


class TestFreezeGc(unittest.TestCase):
    def test_freezes_once_and_only_when_enabled(self):
        frozen = []
        original = egm_linker.freeze_gc
        egm_linker.freeze_gc = frozen.append
        try:
            for enabled, expected in ((True, 1), (False, 0)):
                frozen.clear()
                linker = _linker(["a"])
                linker.freeze_gc, linker.gc_frozen = enabled, False
                linker.freeze_gc_once()
                linker.freeze_gc_once()
                self.assertEqual(len(frozen), expected, enabled)
        finally:
            egm_linker.freeze_gc = original


class _TouchClient:
    def __init__(self, store_id):
        self.store_id, self.touched = store_id, []

    def touch(self, keys):
        self.touched.append(list(keys))
        return len(keys)


class TestPrefixTouch(unittest.TestCase):
    def test_a_touch_runs_after_the_queued_offload_and_reports_no_result(self):
        # The cache matches offload results to its pending offloads one by one, so a
        # touch on the same queue must not add a result; it must land after the commit.
        calls = []
        linker = _linker(["a"])
        linker.prefix = "ns:"
        linker.stats = Counter()
        linker.offload_queue, linker.offload_results = Queue(), Queue()
        linker._offload_one = lambda *task: calls.append("offload") or True
        linker._touch_stored = lambda keys: calls.append(("touch", keys))
        linker.offload_queue.put(("by_name", "ready", 0.0))
        linker.touch_prefix(["h0", "h1"])
        linker.offload_queue.put(None)
        linker._offload_loop()
        self.assertEqual(calls, ["offload", ("touch", ["ns:h0", "ns:h1"])])
        self.assertEqual(linker.offload_results.qsize(), 1)

    def test_one_touch_per_store_keeps_the_prefix_head_first(self):
        a, b = _TouchClient("a"), _TouchClient("b")
        linker = _linker(["a"], clients=[a, b])
        linker.stats = Counter()
        linker._routes = OrderedDict(k1="b")
        linker._offloaded = OrderedDict(k0="a", k2="a")
        linker._touch_stored(["k0", "k1", "k2", "unknown"])
        self.assertEqual(a.touched, [["k0", "k2"]])
        self.assertEqual(b.touched, [["k1"]])

    def test_touch_gate_evict_skips_non_evicting_stores_and_parallelizes(self):
        from concurrent.futures import ThreadPoolExecutor

        a, b, c = _TouchClient("a"), _TouchClient("b"), _TouchClient("c")
        a.evicting = False
        b.evicting = True
        c.evicting = False
        linker = _linker(["a"], clients=[a, b, c])
        linker.stats = Counter()
        linker.touch_gate = "evict"
        linker.parallel_touch = True
        linker._fanout_pool = ThreadPoolExecutor(max_workers=4)
        linker._store_evicting = {"c": True}
        linker._store_usage = {}
        linker._routes = OrderedDict(k1="b", k2="c")
        linker._offloaded = OrderedDict(k0="a")
        try:
            linker._touch_stored(["k0", "k1", "k2"])
        finally:
            linker._fanout_pool.shutdown(wait=True)
        self.assertEqual(a.touched, [])
        self.assertEqual(b.touched, [["k1"]])
        self.assertEqual(c.touched, [["k2"]])
        audit = next(f for op, f in linker.audits if op == "touch")
        self.assertEqual(audit["stores"], 2)
        self.assertEqual(audit["skipped_stores"], 1)

    def test_touch_gate_usage_threshold(self):
        a, b = _TouchClient("a"), _TouchClient("b")
        linker = _linker(["a"], clients=[a, b])
        linker.stats = Counter()
        linker.touch_gate = 0.85
        linker._store_evicting = {}
        linker._store_usage = {"a": 0.50, "b": 0.90}
        linker._routes = OrderedDict(k1="b")
        linker._offloaded = OrderedDict(k0="a")
        linker._touch_stored(["k0", "k1"])
        self.assertEqual(a.touched, [])
        self.assertEqual(b.touched, [["k1"]])


class _TrackingClient:
    def __init__(self, store_id, fail=False, delay_s=0.0, offset_base=100):
        self.store_id, self.fail, self.delay_s = store_id, fail, delay_s
        self.offset_base = offset_base
        self.acquired = []
        self.released = []
        self._seq = 0

    def acquire(self, keys, ttl_ms=None):
        if self.delay_s:
            time.sleep(self.delay_s)
        self.acquired.append(list(keys))
        if self.fail:
            return None
        self._seq += 1
        token = f"{self.store_id}-{self._seq}"
        offsets = [self.offset_base + i * 64 for i in range(len(keys))]
        ttl = 10.0 if ttl_ms is None else ttl_ms / 1e3
        return token, offsets, time.monotonic() + ttl

    def release(self, token):
        self.released.append(token)


class TestParallelAcquireAndLeaseReuse(unittest.TestCase):
    def test_parallel_acquire_all_releases_siblings_on_failure(self):
        from concurrent.futures import ThreadPoolExecutor

        a = _TrackingClient("a")
        b = _TrackingClient("b", fail=True)
        c = _TrackingClient("c")
        linker = _linker(["a"], clients=[a, b, c])
        linker.parallel_acquire = True
        linker._fanout_pool = ThreadPoolExecutor(max_workers=4)
        linker._routes = {"k0": "a", "k1": "b", "k2": "c"}
        try:
            with self.assertRaisesRegex(RuntimeError, "evicted before load"):
                linker._acquire_all(["k0", "k1", "k2"])
        finally:
            linker._fanout_pool.shutdown(wait=True)
        self.assertEqual(a.released, ["a-1"])
        self.assertEqual(c.released, ["c-1"])

    def test_reuse_lookup_lease_skips_second_acquire_and_releases_after_load(self):
        import threading

        a = _TrackingClient("a", offset_base=1024)
        b = _TrackingClient("b", offset_base=2048)
        calls = []
        linker, _ = _load_linker(calls, overlap=False)
        linker.stores = _FakeStores([a, b])
        linker.reuse_lookup_lease = True
        linker._lookup_leases_lock = threading.Lock()
        linker._lookup_leases = {}
        linker._release_quietly = lambda client, token: (
            client.release(token) if hasattr(client, "release") else calls.append("release")
        )
        linker._routes = {"p0": "a", "p1": "b"}

        got = linker._lease_prefix("r1", ["p0", "p1"], ["a", "b"])
        self.assertEqual(got, ["a", "b"])
        self.assertEqual(len(a.acquired), 1)
        self.assertEqual(len(b.acquired), 1)

        pending = {"r1": {PoolName.KV: SimpleNamespace(keys=["p0", "p1"])}}
        linker._load_batch(0, pending, _Ready(calls), time.perf_counter())
        # _acquire_all ("pin") was skipped, and both lookup leases were released on finish.
        self.assertNotIn("pin", calls)
        self.assertEqual(a.released, ["a-1"])
        self.assertEqual(b.released, ["b-1"])
        load = next(f for op, f in linker.audits if op == "load")
        self.assertTrue(load["reused_lease"])

    def test_reuse_lookup_lease_falls_back_when_expired_and_cancel_releases(self):
        import threading

        a = _TrackingClient("a")
        calls = []
        linker, _ = _load_linker(calls, overlap=False)
        linker.stores = _FakeStores([a])
        linker.reuse_lookup_lease = True
        linker.lease_ttl_ms = 500  # < 1.0s safety margin -> forces fallback
        linker._lookup_leases_lock = threading.Lock()
        linker._lookup_leases = {}
        linker._release_quietly = lambda client, token: (
            client.release(token) if hasattr(client, "release") else calls.append("release")
        )
        linker.pending_loads = {"r2": "dummy"}

        linker._lease_prefix("r1", ["p0"], ["a"])
        pending = {"r1": {PoolName.KV: SimpleNamespace(keys=["p0"])}}
        linker._load_batch(0, pending, _Ready(calls), time.perf_counter())
        self.assertIn("pin", calls)
        self.assertEqual(a.released, ["a-1"])
        load = next(f for op, f in linker.audits if op == "load")
        self.assertFalse(load["reused_lease"])

        linker.lease_ttl_ms = 10000
        linker._lease_prefix("r2", ["p0"], ["a"])
        self.assertTrue(linker.cancel_queued_load("r2"))
        self.assertEqual(a.released, ["a-1", "a-2"])

    def test_store_status_tracks_evicted_count(self):
        store = _store(1)
        _write(store, ["k0"])
        self.assertEqual(store.status()["evicted"], 0)
        _write(store, ["k1"])
        self.assertEqual(store.status()["evicted"], 1)


class TestMasterCompactProtocol(unittest.TestCase):
    def test_defaults_enable_msgpack_and_compact_keys(self):
        from sglang.srt.mem_cache.storage.egm.master import MasterClient, serve

        server, directory = serve(bind="127.0.0.1:0", secret="s3cr3t")
        port = server.server_address[1]
        addr = f"tcp://127.0.0.1:{port}"
        c_default = MasterClient(addr, secret="s3cr3t")
        c_json = MasterClient(addr, secret="s3cr3t", protocol="json")
        try:
            self.assertTrue(directory.compact_keys)
            self.assertEqual(c_default.protocol, "msgpack")
            c_json.rpc(
                "register",
                store_id="s0",
                address="tcp://127.0.0.1:29600",
                host="h0",
                numa=0,
                cluster_uuid="dom0",
                epoch=1,
                capacity=1024,
            )
            c_default.rpc(
                "report",
                store_id="s0",
                epoch=1,
                add=["ns:k0", "ns:k1"],
                status=dict(free=512, objects=2, evicted=1),
            )
            # Both JSON and default msgpack clients resolve the exact same compact 16B keys
            for client in (c_json, c_default):
                got = client.rpc(
                    "lookup", keys=["ns:k0", "ns:k1", "ns:missing"], host="h0", numa=0
                )
                self.assertEqual(got["stores"], ["s0"])
                self.assertEqual(got["pages"], [0, 0])
            members = c_default.rpc("members")
            self.assertEqual(members[0]["evicted"], 1)
            self.assertTrue(
                all(isinstance(k, bytes) and len(k) == 16 for k in directory.holders)
            )
        finally:
            c_json.close()
            c_default.close()
            server.stop()


if __name__ == "__main__":
    unittest.main()
