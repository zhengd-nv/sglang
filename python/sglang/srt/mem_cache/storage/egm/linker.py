# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to SGLang project

"""Direct linker over standalone EGM store services (FULL MHA, MLA, DSA; TP, no PP / CP).

Loaded through the ``dynamic`` external-linker backend::

    --enable-unified-cache-external-linker --unified-cache-external-linker-backend dynamic
    --unified-cache-external-linker-config '{"linker": "EGMDirectLinker",
        "linker_module_path": "sglang.srt.mem_cache.storage.egm.linker",
        "linker_extra_config": {"stores": ["/tmp/egm-numa0.sock", "tcp://10.0.0.2:29600"],
                                "secret_file": "/shared/job/egm.secret", "namespace": "<model+weights>",
                                "master": "tcp://10.0.0.1:29700"}}'

The Engine never owns EGM: the services (``service.py``) do, so the Engine can
run CUDA Graph and read any NUMA's slab, on this node or another node of the same
NVLink domain. One page is one object holding every pool entry of the page, in
entry order: K of every layer then V (MHA), or latent KV of every layer then
indexer K (DSA). A head-sharded pool (MHA) keys its objects per TP rank and
every rank writes its own; a replicated pool (MLA / DSA) shares one object across
ranks and only rank 0 writes it. Every rank reads by default; with
``"broadcast": true`` rank 0 reads and broadcasts each layer to the other ranks.

Placement and discovery:

* With ``master`` (``master.py``): a lookup and the pre-write dedup are one
  master RPC each; the Engine connects to every store the master lists and
  re-imports a store's slab when it restarts. Offloads go to the write stores
  without evicting; pages that do not fit go to the store the master places them
  on, and only then to a write store with LRU eviction. If the master is
  unreachable, the Engine falls back to the mode below.
* Write stores: ``write_store`` alone by default. ``write_stores`` (indices into
  ``stores``, normally every store on this node) fills each of them and takes
  turns evicting them, so no store only ever receives spill and stops rotating.
* Without a master: offloads go to ``write_store`` (by default the first
  configured store, normally this GPU's NUMA); a lookup asks every connected
  store in parallel and loads each page from the first store that holds it.

Data plane: ``kv_peer_read``. Each store slab is imported once, writable, through
one ``KvPeerReader`` per Engine process (default ``num_read_streams=6`` and
``num_blocks=16``, spreading multi-store reads across CUDA streams by source
region while keeping CTA usage within SM budgets). A lookup on a reading rank
already leases the pages it found (``pin_on_lookup``, default on, like a Mooncake
lookup) and caches those leases per request (``reuse_lookup_lease``, default on)
so ``_load_batch`` reuses them without a second acquire RPC and releases them
immediately on load completion or cancellation; ``parallel_acquire`` (default on)
issues multi-store acquire RPCs concurrently. Loads wait for the forward, reuse
or pin every page (one lease per store), build the read plan, then submit one
batch with read groups of ``layers_per_group`` layers per store ("auto": every
layer in one group for a small load, else 4); layer ``l`` completes as soon as
its group lands, so the forward overlaps the remaining layers. Three switches are
off by default: ``overlap_load_prep`` builds the read plan once the page indices
exist and waits for the forward only before submitting; ``lease_renewals`` lets a
load still running with a quarter of its pins left renew them; ``freeze_gc``
freezes GC at the first load or offload. Offloads run on their own thread:
``alloc`` (skips keys already stored), one write batch of whole page objects,
``commit``. With ``touch_prefix`` (default on, gated by ``touch_gate="evict"``
and parallelized by ``parallel_touch``, default on) each offloaded chain is
followed, on the same thread, by one ``touch`` per evicting store holding pages
of its whole prefix, keeping a reused prefix's head newer than tails written
after it while skipping all touch RPCs when stores are not evicting. Master RPCs
default to binary ``msgspec`` msgpack (``master_protocol="msgpack"``) with
automatic JSON fallback on the master.
"""

import hashlib
import json
import logging
import os
import socket
import threading
import time
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, Queue
from typing import NamedTuple

import numpy as np
import torch

from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import (
    resolve_hybrid_device_pool_group,
)
from sglang.srt.mem_cache.kv_peer_read import (
    KvPeerReader,
    PeerBuffer,
    PeerWriteBuffer,
    ReadGroup,
    ReadState,
    WriteGroup,
)
from sglang.srt.mem_cache.unified_cache.linker_mla_dedup import (
    LinkerMLADedupBroadcaster,
)
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    LayerWiseLoadCounter,
    UnifiedCacheLinker,
)
from sglang.srt.utils import freeze_gc

from .service import EXISTS, FULL, StoreClient, cluster_uuid

logger = logging.getLogger(__name__)

# Measured on Qwen2-1.5B (M19d): 32 pages (56 MiB) gain from one group, 256 pages (448 MiB) from 4 layers per group.
_AUTO_SINGLE_GROUP_BYTES = 128 << 20
_AUTO_LAYERS_PER_GROUP = 4


def _chunks(num_layers, per_group):
    return tuple(
        tuple(range(first, min(first + per_group, num_layers)))
        for first in range(0, num_layers, per_group)
    )


# kv_peer_read's alignment for page sizes, strides and offsets (PAGE_ALIGN_BYTES).
_PAGE_ALIGN = 128
# Arbitrary bound on remembered key -> store routes between lookup and load.
_ROUTE_CACHE_KEYS = 1 << 20
# Arbitrary; one thread per store asked in parallel, an NVL72 has at most 36 stores.
_FANOUT_THREADS = 36
_MASTER_ERRORS = (ConnectionError, RuntimeError, PermissionError)


def _ms(start, end):
    return round((end - start) * 1e3, 3)


class _PrefixTouch(NamedTuple):
    """An offload-queue task that touches a stored prefix; it reports no offload result."""

    keys: list


class _Layout:
    """Page-object geometry over every pool entry, for ``kv_peer_read``.

    The object holds each entry's buffers in entry order, e.g. K of every layer
    then V for MHA, or latent KV of every layer then indexer K for DSA. A store
    slot holds one object, so ``slot offset // slot_bytes`` is the page id on the
    store side. ``rows`` is uint64 [entries, pages]: an entry's row of a page (its
    first token for a token-row pool, the page itself for a page-row pool such as
    the indexer).
    """

    def __init__(self, entries, num_layers):
        # (entry, local base, page bytes, local buffer capacity in pages, offset in the object)
        self.items = []
        rows_per_page = []
        per_layer = [[] for _ in range(num_layers)]
        offset = 0
        for e, entry in enumerate(entries):
            if not entry.packed or len(entry.components) != 1:
                raise ValueError(
                    f"EGM linker needs one packed component group per pool ({entry.name})"
                )
            spans, first = set(), len(self.items)
            for (base, stride, size), buffer in zip(
                entry.buffer_meta[0], entry.kv_buffer
            ):
                if size % stride or size % _PAGE_ALIGN or base % _PAGE_ALIGN:
                    raise ValueError(
                        f"EGM linker needs whole, {_PAGE_ALIGN}-byte aligned pages ({entry.name})"
                    )
                spans.add(size // stride)
                self.items.append((e, base, size, buffer.nbytes // size, offset))
                offset += size
            if len(spans) != 1:
                raise ValueError(
                    f"EGM linker needs one page geometry per pool ({entry.name})"
                )
            rows_per_page.append(spans.pop())
            for layer in range(num_layers):
                mapped = entry.layer_mapping.get(layer)
                if mapped is None:
                    continue
                mapped = [mapped] if isinstance(mapped, int) else list(mapped)
                per_layer[layer] += [first + i for i in mapped]
        self.object_bytes = offset
        # The store rounds a slot up to its alignment; every item size is aligned, so this is exact.
        self.slot_bytes = -(-offset // _PAGE_ALIGN) * _PAGE_ALIGN
        self.rows_per_page = np.array(rows_per_page, dtype=np.uint64)
        # A compact DSA indexer skips shared-topk layers, so layers may carry different item counts.
        self.layer_items = tuple(tuple(x) for x in per_layer)

    def local_pages(self, rows):
        """int64 [entries, pages]: page ids in each entry's own buffers."""
        per_page = self.rows_per_page[:, None]
        if (rows % per_page).any():
            raise ValueError("EGM linker: a page row is not on a page boundary")
        return (rows // per_page).astype(np.int64)

    @staticmethod
    def spaces(local):
        """Entries whose page ids agree, as tuples; one tuple when every pool is indexed alike."""
        groups = []
        for e in range(local.shape[0]):
            for group in groups:
                if np.array_equal(local[group[0]], local[e]):
                    group.append(e)
                    break
            else:
                groups.append([e])
        return tuple(tuple(g) for g in groups)


class _TimedCounter(LayerWiseLoadCounter):
    """Records how long the forward thread actually blocks on each load batch (M8 "exposed wait")."""

    def __init__(self, num_layers, on_layer_ready=None):
        super().__init__(num_layers, on_layer_ready)
        self.exposed = {}

    def wait_until(self, threshold):
        index = self.consumer_index
        start = time.perf_counter()
        super().wait_until(threshold)
        if index in self.futures:
            self.exposed[index] = (
                self.exposed.get(index, 0.0) + time.perf_counter() - start
            )


class _Stores:
    """Connected stores by store id; a replaced client is closed once no copy still uses it.

    A store that restarts owns a new slab; its old import must stay mapped until
    every in-flight gather through it has drained.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._clients = {}  # store_id -> StoreClient
        self._busy = Counter()  # id(client) -> holders
        self._retired = {}  # id(client) -> client still held

    def ids(self):
        with self._lock:
            return list(self._clients)

    def get(self, store_id):
        with self._lock:
            return self._clients.get(store_id)

    def install(self, client):
        with self._lock:
            old = self._clients.get(client.store_id)
            self._clients[client.store_id] = client
            idle = None
            if old is not None:
                self._retired[id(old)] = old
                idle = self._take_idle(old)
        if idle is not None:
            _close_quietly(idle)

    def hold(self, store_id):
        """The current client of ``store_id``, kept open until ``unhold``; None if unknown."""
        with self._lock:
            client = self._clients.get(store_id)
            if client is not None:
                self._busy[id(client)] += 1
            return client

    def unhold(self, client):
        with self._lock:
            self._busy[id(client)] -= 1
            idle = self._take_idle(client)
        if idle is not None:
            _close_quietly(
                idle
            )  # Outside the lock: closing unmaps and may wait on an RPC.

    def _take_idle(self, client):
        if id(client) in self._retired and self._busy[id(client)] <= 0:
            del self._retired[id(client)]
            self._busy.pop(id(client), None)
            return client
        return None

    def region_ids(self):
        """Region ids of every mapped slab, current or retired-but-held."""
        with self._lock:
            clients = list(self._clients.values()) + list(self._retired.values())
        return {c.region.region_id for c in clients if c.region is not None}

    def close_all(self):
        with self._lock:
            clients = list(self._clients.values()) + list(self._retired.values())
            self._clients, self._retired = {}, {}
        for client in clients:
            _close_quietly(client)


class _UncertainCopy(RuntimeError):
    """kv_peer_read could not tell whether a failed copy stopped writing."""


class _LeaseMiss(Exception):
    """Internal signal to fall back from cached lookup leases to _acquire_all."""


def _close_quietly(client):
    try:
        client.close()
    except Exception as error:  # noqa: BLE001 - an uncertain copy keeps its region mapped
        logger.error("EGM: keeping the slab of %s mapped: %s", client.store_id, error)


class EGMDirectLinker(UnifiedCacheLinker):
    def __init__(
        self, server_args, params, *, components, extra_config=None, forward_stream=None
    ):
        config = dict(extra_config or {})
        allowed = {
            "store_path",
            "stores",
            "write_store",
            "write_stores",
            "pin_on_lookup",
            "secret_file",
            "lease_ttl_ms",
            "namespace",
            "copy_mode",
            "audit_path",
            "fault_dir",
            "read_only",
            "master",
            "master_protocol",
            "refresh_s",
            "broadcast",
            "num_blocks",
            "num_read_streams",
            "layers_per_group",
            "single_group_bytes",
            "no_spill",
            "write_copy_engine",
            "debug_sync",
            "offload_rank",
            "overlap_load_prep",
            "freeze_gc",
            "lease_renewals",
            "touch_prefix",
            "touch_gate",
            "parallel_acquire",
            "parallel_touch",
            "reuse_lookup_lease",
        }
        if set(config) - allowed:
            raise ValueError(
                f"Unknown EGM linker settings: {sorted(set(config) - allowed)}"
            )
        addresses = list(
            config.get("stores")
            or ([config["store_path"]] if config.get("store_path") else [])
        )
        if not addresses or not config.get("namespace"):
            raise ValueError("EGM linker needs stores (or store_path) and namespace")
        if params.pp_size != 1 or params.attn_cp_size != 1:
            raise ValueError("EGM linker supports PP1 / attention CP1 only")
        self.forward_stream = forward_stream
        self.page_size = params.page_size
        kvcache = params.token_to_kv_pool_allocator.get_kvcache()
        self.pool_group = resolve_hybrid_device_pool_group(
            kvcache=kvcache,
            page_size=self.page_size,
            params=params,
            components=components,
        )
        self.pools = self.pool_group.entry_map
        self.entries = self.pool_group.entries
        # One object per page holds every entry, so every entry must be indexed by KV pages.
        if any(e.indices_from_pool != PoolName.KV for e in self.entries):
            raise ValueError(
                "EGM linker supports pools indexed by KV pages only (FULL MHA, MLA, DSA), "
                f"got {sorted((str(e.name), str(e.indices_from_pool)) for e in self.entries)}"
            )
        self.num_layers = self.pool_group.num_layers
        self.layout = _Layout(self.entries, self.num_layers)
        self.device = self.entries[0].kv_buffer[0].device.index
        # Debug switch: which TP rank writes the replicated pages (default 0), to move the
        # write-back copy off TP0 while rank 0 still reads and broadcasts.
        self._init_tp(params, offload_rank=int(config.get("offload_rank", 0)))
        self.prefix = self._key_prefix(config["namespace"])
        # copy_mode is accepted for old launch configs; kv_peer_read has one copy path.
        # 6 streams x 16 blocks (= 96 CTAs) saturates per-source C2C while parallelizing
        # multi-store reads with low SM contention.
        self.num_blocks = int(config.get("num_blocks", 16))
        self.num_read_streams = int(config.get("num_read_streams", 6))
        # "auto": a load up to single_group_bytes reads every layer in one group (each group costs
        # Python-side host time that a small, CPU-bound prefill feels), a larger one 4 layers per group
        # so the forward can start before the whole copy lands (measured on Qwen2-1.5B, M19d).
        per_group = config.get("layers_per_group", "auto")
        self._auto_groups = per_group == "auto"
        per_group = _AUTO_LAYERS_PER_GROUP if self._auto_groups else int(per_group)
        self._single_group_bytes = int(
            config.get("single_group_bytes", _AUTO_SINGLE_GROUP_BYTES)
        )
        self._layer_chunks = _chunks(self.num_layers, per_group)
        self._one_chunk = _chunks(self.num_layers, self.num_layers)
        self._buffers_lock = threading.Lock()
        self._buffers = {}  # (direction, region id, residue, layers, space) -> buffer tuple
        self.audit_path = config.get("audit_path")
        if self.audit_path and self.tp_size > 1:
            stem, dot, suffix = self.audit_path.rpartition(".")
            self.audit_path = (
                f"{stem}.tp{self.tp_rank}.{suffix}"
                if dot
                else f"{self.audit_path}.tp{self.tp_rank}"
            )
        # Opened once: lookup audits run on the scheduler thread, and an open per
        # event costs ~0.6 ms on a network filesystem (Lustre, measured).
        self._audit_lock = threading.Lock()
        self._audit_stream = (
            open(self.audit_path, "a", buffering=1) if self.audit_path else None
        )
        self.fault_dir = config.get("fault_dir")
        # A consumer-only Engine: restores from the store but never offloads to it.
        self.read_only = bool(config.get("read_only", False))
        # Only the rank that writes touches; the others would repeat its RPCs.
        # Enabled by default with touch_gate="evict" (zero touch RPCs while stores are not evicting).
        self.wants_prefix_touch = (
            bool(config.get("touch_prefix", True))
            and self.offload_owner
            and not self.read_only
        )
        # Gate prefix touches: "evict" (default, only stores that have evicted),
        # "always", or a usage ratio in (0, 1] (e.g. 0.85).
        self.touch_gate = config.get("touch_gate", "evict")
        # key -> store an offload wrote it to or found it in; read by touch_prefix only.
        self._offloaded = OrderedDict()
        self._store_evicting = {}
        self._store_usage = {}
        # Debug switches: evict the local store instead of spilling through the master,
        # and have the reader check every batch (slow, see KvPeerReader.debug_check).
        self.no_spill = bool(config.get("no_spill", False))
        self.debug_sync = bool(config.get("debug_sync", False))
        self.lease_ttl_ms = config.get("lease_ttl_ms")
        # Parallelize multi-store acquire / touch RPCs via _fanout_pool (default on).
        self.parallel_acquire = bool(config.get("parallel_acquire", True))
        self.parallel_touch = bool(config.get("parallel_touch", self.parallel_acquire))
        # Cache lookup leases per rid and reuse them in _load_batch instead of re-acquiring (default on).
        self.reuse_lookup_lease = bool(config.get("reuse_lookup_lease", True))
        self._lookup_leases_lock = threading.Lock()
        self._lookup_leases = {}
        # Like the Mooncake linker: build each load (rows, pins, read plan) once the page
        # indices exist, wait for the forward only before submitting the copy.
        self.overlap_load_prep = bool(config.get("overlap_load_prep", False))
        # Keep the model's long-lived objects out of cyclic GC scans once traffic starts.
        self.freeze_gc = bool(config.get("freeze_gc", False))
        self.gc_frozen = False
        # A load that outlives its pins renews them between layers, at most this many times.
        self.lease_renewals = int(config.get("lease_renewals", 0))
        self.secret = (
            Path(config["secret_file"]).read_text().strip()
            if config.get("secret_file")
            else None
        )
        self.master = None
        self.master_protocol = config.get("master_protocol", "msgpack")
        if config.get("master"):
            from .master import MasterClient

            self.master = MasterClient(
                config["master"],
                secret=self.secret,
                protocol=self.master_protocol,
            )
        start = time.perf_counter()
        self.domain = (
            cluster_uuid()
            if self.master is not None or any(a.startswith("tcp://") for a in addresses)
            else None
        )
        # One reader per Engine process (its device); every store slab is imported through it.
        # Write-throughs on the copy engines take no SMs from the forward beside them.
        self.write_copy_engine = bool(config.get("write_copy_engine", False))
        self.reader = KvPeerReader(
            self.device,
            num_blocks=self.num_blocks,
            num_read_streams=self.num_read_streams,
            debug_check=self.debug_sync,
            copy_engine_writes=self.write_copy_engine,
        )
        self.stores = _Stores()
        self._addresses = {}  # store_id -> configured address (Unix socket for local stores)
        configured = [self._connect(a) for a in addresses]
        for client, address in zip(configured, addresses):
            self.stores.install(client)
            self._addresses[client.store_id] = address
        write_index = int(config.get("write_store", 0))
        write_client = configured[write_index]
        self.write_id, self.numa = write_client.store_id, write_client.numa
        # write_store first: it is filled first and is this GPU's own NUMA.
        self.write_ids = list(
            dict.fromkeys(
                [self.write_id]
                + [
                    configured[int(i)].store_id
                    for i in config.get("write_stores", [write_index])
                ]
            )
        )
        self._evict_turn = 0
        self.pin_on_lookup = bool(config.get("pin_on_lookup", True))
        self.host = socket.gethostname()
        self._routes = OrderedDict()  # key -> id of the store that held it at lookup
        self._fanout_pool = ThreadPoolExecutor(
            max_workers=_FANOUT_THREADS, thread_name_prefix="egm-lookup"
        )
        connect_import_ms = (time.perf_counter() - start) * 1e3

        self.broadcaster = None
        self.broadcast_loads = {}
        if config.get("broadcast") and self.rank_replicated and self.tp_size > 1:
            self.broadcaster = LinkerMLADedupBroadcaster.build(
                self.pool_group, params.tp_cache_group, params.attn_tp_cache_group
            )
        self.layer_done_counter = _TimedCounter(
            self.num_layers,
            self._broadcast_loaded_layers if self.broadcaster is not None else None,
        )
        self.pending_loads = {}
        self.load_queue, self.offload_queue, self.offload_results = (
            Queue(),
            Queue(),
            Queue(),
        )
        self.stats = Counter(lookup=0, load=0, offload=0)
        self._stopping = threading.Event()
        self.load_thread = threading.Thread(
            target=self._load_loop, daemon=True, name="egm-load"
        )
        self.offload_thread = threading.Thread(
            target=self._offload_loop, daemon=True, name="egm-offload"
        )
        self.load_thread.start()
        self.offload_thread.start()
        self.membership_thread = None
        if self.master is not None:
            self.refresh_s = float(config.get("refresh_s", 1.0))
            self._sync_members()
            self.membership_thread = threading.Thread(
                target=self._membership_loop, daemon=True, name="egm-members"
            )
            self.membership_thread.start()
        # The slab is imported once here, so per-load "lease" is the acquire RPC only.
        self._audit(
            "init",
            device=self.device,
            numa=self.numa,
            prefix=self.prefix,
            object_bytes=self.layout.object_bytes,
            pools=[
                dict(name=str(e.name), buffers=len(e.kv_buffer)) for e in self.entries
            ],
            tp_rank=self.tp_rank,
            tp_size=self.tp_size,
            rank_replicated=self.rank_replicated,
            offload_owner=self.offload_owner,
            broadcast=self.broadcaster is not None,
            data_plane="kv_peer_read",
            num_blocks=self.num_blocks,
            num_read_streams=self.num_read_streams,
            write_copy_engine=self.write_copy_engine,
            layers_per_group="auto"
            if self._auto_groups
            else len(self._layer_chunks[0]),
            single_group_bytes=self._single_group_bytes if self._auto_groups else None,
            stores=[
                dict(store_id=c.store_id, address=a, host=c.host, numa=c.numa)
                for c, a in zip(configured, addresses)
            ],
            write_store=self.write_id,
            write_stores=self.write_ids,
            pin_on_lookup=self.pin_on_lookup,
            touch_prefix=self.wants_prefix_touch,
            touch_gate=self.touch_gate,
            parallel_acquire=self.parallel_acquire,
            parallel_touch=self.parallel_touch,
            reuse_lookup_lease=self.reuse_lookup_lease,
            master=config.get("master"),
            cluster_uuid=self.domain,
            connect_import_ms=round(connect_import_ms, 3),
        )
        logger.info(
            "EGM direct linker: stores=%s write_stores=%s master=%s device=%d object=%d B "
            "pools=%s tp=%d/%d replicated=%s broadcast=%s",
            addresses,
            self.write_ids,
            config.get("master"),
            self.device,
            self.layout.object_bytes,
            [str(e.name) for e in self.entries],
            self.tp_rank,
            self.tp_size,
            self.rank_replicated,
            self.broadcaster is not None,
        )

    def _init_tp(self, params, offload_rank):
        group = params.attn_tp_cache_group or params.tp_cache_group
        self.tp_group = group
        self.tp_rank, self.tp_size = 0, 1
        if torch.distributed.is_initialized():
            self.tp_rank = torch.distributed.get_rank(group=group)
            self.tp_size = torch.distributed.get_world_size(group=group)
        if not 0 <= offload_rank < self.tp_size:
            raise ValueError(
                f"EGM offload_rank {offload_rank} is outside TP size {self.tp_size}"
            )
        # MLA / DSA KV is identical on every rank: one rank writes it, every rank may read it.
        self.rank_replicated = self.pool_group.rank_replicated
        self.offload_owner = not self.rank_replicated or self.tp_rank == offload_rank

    def _key_prefix(self, namespace):
        schema = [
            namespace,
            self.page_size,
            [
                [
                    str(entry.name),
                    sorted(entry.layer_mapping.items()),
                    [(str(t.dtype), list(t.shape[1:])) for t in entry.kv_buffer],
                ]
                for entry in self.entries
            ],
        ]
        if not self.rank_replicated:
            schema.append(f"tp{self.tp_rank}/{self.tp_size}")  # A head-sharded pool
        return hashlib.sha256(json.dumps(schema).encode()).hexdigest()[:32] + ":"

    def _audit(self, op, **fields):
        if self._audit_stream is None:
            return
        line = json.dumps(dict(op=op, time_ns=time.time_ns(), **fields)) + "\n"
        with self._audit_lock:
            self._audit_stream.write(line)

    def _keys(self, keys):
        return [self.prefix + key for key in keys]

    def _connect(self, address):
        return StoreClient(
            address,
            device=self.device,
            secret=self.secret,
            local_cluster_uuid=self.domain,
            reader=self.reader,
            writable=not self.read_only,
        )

    # ---- membership (master only) ----

    def _membership_loop(self):
        while not self._stopping.wait(self.refresh_s):
            self._sync_members()

    def _sync_members(self):
        """Import every listed store not imported yet, or imported under an older epoch."""
        try:
            members = self.master.rpc("members")
        except _MASTER_ERRORS as error:
            self._audit("members_failed", error=str(error))
            return
        for member in members:
            sid = member["store_id"]
            if member.get("evicted"):
                self._store_evicting[sid] = True
            cap = member.get("capacity") or 0
            if cap > 0 and "free" in member:
                self._store_usage[sid] = max(0.0, 1.0 - member["free"] / cap)
            current = self.stores.get(sid)
            if current is not None and current.epoch == member["epoch"]:
                continue
            address = self._addresses.get(member["store_id"], member["address"])
            if not address.startswith("tcp://") and member["host"] != self.host:
                continue  # A Unix-only store on another node is out of reach.
            try:
                client = self._connect(address)
            except (
                ConnectionError,
                RuntimeError,
                ValueError,
                PermissionError,
            ) as error:
                self._audit("import_failed", store=member["store_id"], error=str(error))
                continue
            if client.epoch != member["epoch"]:
                _close_quietly(
                    client
                )  # Restarted again in between; the next round catches up.
                continue
            self.stores.install(client)
            self.stats["imports"] += 1
            if current is not None:
                self._forget_buffers(self.stores.region_ids())
            self._audit(
                "import",
                store=client.store_id,
                epoch=client.epoch,
                replaced=current is not None,
            )

    # ---- lookup / load ----

    def lookup(self, rid, transfers):
        kv = next((t for t in transfers if t.name == PoolName.KV), None)
        if kv is None or not kv.keys:
            return []
        start = time.perf_counter()
        keys = self._keys(kv.keys)
        holders, source = self._locate(rid, keys)
        found = len(holders)
        if holders and self.pin_on_lookup and self._reads_loads():
            holders = self._lease_prefix(rid, keys, holders)
        lookup_ms = (time.perf_counter() - start) * 1e3
        for key, holder in zip(keys, holders):
            self._remember(key, holder)
        self.stats["lookup"] += 1
        self._audit(
            "lookup",
            rid=rid,
            pages=len(kv.keys),
            hit_pages=len(holders),
            lost_pages=found - len(holders),
            stores_hit=sorted(set(holders)),
            source=source,
            lookup_ms=round(lookup_ms, 3),
        )
        return list(range(1, len(holders) + 1))

    def _reads_loads(self):
        """False on a rank that only receives loads through the broadcast."""
        return self.broadcaster is None or self.broadcaster.is_src

    def _release_cached_leases(self, entries):
        for store_id, _, token, _, _ in entries:
            client = self.stores.hold(store_id)
            if client is None:
                continue
            try:
                self._release_quietly(client, token)
            finally:
                self.stores.unhold(client)

    def _pop_lookup_lease(self, rid):
        lock = getattr(self, "_lookup_leases_lock", None)
        leases = getattr(self, "_lookup_leases", None)
        if lock is None or leases is None:
            return None
        with lock:
            return leases.pop(rid, None)

    def _store_lookup_lease(self, rid, entries):
        lock = getattr(self, "_lookup_leases_lock", None)
        leases = getattr(self, "_lookup_leases", None)
        if lock is None or leases is None:
            return
        now = time.monotonic()
        with lock:
            old = leases.pop(rid, None)
            if entries:
                leases[rid] = entries
            if len(leases) > 64:
                stale = [
                    k
                    for k, v in leases.items()
                    if all(item[4] <= now for item in v)
                ]
                for k in stale:
                    leases.pop(k, None)
        if old:
            self._release_cached_leases(old)

    def _lease_prefix(self, rid, keys, holders):
        """Lease the found pages so they survive until the load pins them; returns the leased prefix."""
        by_store = OrderedDict()
        for i, store_id in enumerate(holders):
            by_store.setdefault(store_id, []).append(i)
        items = list(by_store.items())

        def acquire_one(item):
            store_id, pos = item
            client = self.stores.hold(store_id)
            if client is None:
                return store_id, pos, None
            store_keys = [keys[i] for i in pos]
            try:
                lease = client.acquire(store_keys, self.lease_ttl_ms)
            except (ConnectionError, RuntimeError) as error:
                self._audit(
                    "lookup_lease_failed", rid=rid, store=store_id, error=str(error)
                )
                lease = None
            finally:
                self.stores.unhold(client)
            return store_id, pos, (store_keys, lease) if lease is not None else None

        pool = getattr(self, "_fanout_pool", None)
        if getattr(self, "parallel_acquire", False) and len(items) > 1 and pool is not None:
            results = list(pool.map(acquire_one, items))
        else:
            results = [acquire_one(item) for item in items]

        end = len(holders)
        acquired = []
        for store_id, pos, got in results:
            if got is None:
                # A page was evicted since the locate: a miss from there on.
                end = min(end, pos[0])
            else:
                store_keys, (token, offsets, deadline) = got
                acquired.append((store_id, store_keys, token, offsets, deadline))

        if getattr(self, "reuse_lookup_lease", False):
            if end > 0 and acquired:
                self._store_lookup_lease(rid, acquired)
            else:
                self._store_lookup_lease(rid, None)
                if acquired:
                    self._release_cached_leases(acquired)
        return holders[:end]

    def _locate(self, rid, keys):
        """Store id per page of the longest held prefix, and where the answer came from."""
        if self.master is not None:
            try:
                got = self.master.rpc(
                    "lookup", keys=keys, host=self.host, numa=self.numa
                )
            except _MASTER_ERRORS as error:
                self._audit("master_failed", rid=rid, call="lookup", error=str(error))
            else:
                known = set(self.stores.ids())
                holders = []
                for page in got["pages"]:
                    if got["stores"][page] not in known:
                        break  # Not imported yet: a miss until the next membership round.
                    holders.append(got["stores"][page])
                return holders, "master"
        return self._locate_fanout(rid, keys), "fanout"

    def _store_order(self):
        return self.write_ids + [
            s for s in self.stores.ids() if s not in self.write_ids
        ]

    def _exists_on(self, rid, store_ids, keys):
        """One exists RPC per store, in parallel; None for a store that is down (a miss)."""

        def ask(store_id):
            client = self.stores.get(store_id)
            try:
                return client.exists_many(keys)
            except (ConnectionError, RuntimeError) as error:
                self._audit("lookup_failed", rid=rid, store=store_id, error=str(error))
                return None

        if len(store_ids) == 1:
            return [ask(store_ids[0])]
        return list(self._fanout_pool.map(ask, store_ids))

    def _locate_fanout(self, rid, keys):
        order = self._store_order()
        per_store = self._exists_on(rid, order, keys)
        holders = []
        for i in range(len(keys)):
            # Prefer the store this Engine writes to (local NUMA), then the rest.
            holder = next(
                (
                    s
                    for s, flags in zip(order, per_store)
                    if flags is not None and flags[i]
                ),
                None,
            )
            if holder is None:
                break
            holders.append(holder)
        return holders

    def _holders(self, keys):
        """Id of a store holding each page (write stores preferred), or None."""
        if self.master is not None:
            try:
                got = self.master.rpc(
                    "lookup", keys=keys, host=self.host, numa=self.numa, prefix=False
                )
            except _MASTER_ERRORS as error:
                self._audit("master_failed", call="dedup", error=str(error))
            else:
                stores = got["stores"]
                return [stores[p] if p >= 0 else None for p in got["pages"]]
        holders = [None] * len(keys)
        order = self._store_order()
        for store_id, flags in zip(order, self._exists_on(None, order, keys)):
            for i, held in enumerate(flags or ()):
                if held and holders[i] is None:
                    holders[i] = store_id
        return holders

    def _remember(self, key, holder):
        self._routes[key] = holder
        self._routes.move_to_end(key)
        while len(self._routes) > _ROUTE_CACHE_KEYS:
            self._routes.popitem(last=False)

    def load(self, rid, transfers):
        expanded = self.pool_group.resolve_transfers(
            transfers, allow_partial=True, allow_missing_kv=True
        )
        by_name = self._by_entry(expanded)
        if by_name is None:
            return False
        if rid in self.pending_loads:
            raise RuntimeError(f"EGM load for rid={rid} is already queued")
        self.pending_loads[rid] = by_name
        return True

    def _by_entry(self, expanded):
        """{pool name: transfer} when every entry of the page object is present, else None."""
        by_name = {t.name: t for t in expanded if t.keys}
        if set(by_name) != set(self.pools):
            # A partial set cannot fill a page object; the caller recomputes (load) or skips (offload).
            if PoolName.KV in by_name:
                logger.warning(
                    "EGM linker skips a transfer without every pool: %s",
                    sorted(str(n) for n in by_name),
                )
            return None
        return by_name

    def _entry_rows(self, by_name):
        """uint64 [entries, pages]; runs on a linker thread (moves the indices to the host)."""
        return np.stack(
            [
                np.asarray(
                    entry.prepare_locations(by_name[entry.name].host_indices),
                    dtype=np.uint64,
                )
                for entry in self.entries
            ]
        )

    def cancel_queued_load(self, rid):
        if getattr(self, "reuse_lookup_lease", False):
            cached = self._pop_lookup_lease(rid)
            if cached:
                self._release_cached_leases(cached)
        return self.pending_loads.pop(rid, None) is not None

    def freeze_gc_once(self):
        if self.freeze_gc and not self.gc_frozen:
            freeze_gc("EGM direct linker")
            self.gc_frozen = True

    def start_layer_wise_loading(self):
        self.freeze_gc_once()
        broadcaster = self._agreed_broadcaster()
        if not self.pending_loads:
            return -1
        pending, self.pending_loads = self.pending_loads, {}
        index = self.layer_done_counter.update_producer()
        ready = self.record_transfer_ready()
        if broadcaster is not None:
            prepared = broadcaster.prepare_broadcast(
                {
                    name: torch.cat([t[name].host_indices for t in pending.values()])
                    for name in self.pools
                },
                torch.cuda.current_stream(),
            )
            self.broadcast_loads[index] = (0, prepared, ready)
            if not broadcaster.is_src:
                # The data arrives through the source's per-layer broadcast on the forward stream.
                for layer in range(self.num_layers):
                    self.layer_done_counter.complete(index, layer)
        if broadcaster is None or broadcaster.is_src:
            self.load_queue.put((index, pending, ready, time.perf_counter()))
        self.stats["load"] += len(pending)
        return index

    def _agreed_broadcaster(self):
        """The broadcaster when every rank queued the same logical loads, else None (all ranks read)."""
        if self.broadcaster is None:
            return None
        # Collective on every rank, empty batches included, before deciding.
        plan = [
            (rid, [(str(name), list(t.keys)) for name, t in by_name.items()])
            for rid, by_name in self.pending_loads.items()
        ]
        digest = hashlib.sha256(repr(plan).encode()).digest()
        digests = [None] * self.tp_size
        torch.distributed.all_gather_object(digests, digest, group=self.tp_group)
        if any(other != digest for other in digests):
            logger.warning("EGM load plans differ across ranks; every rank reads.")
            return None
        return self.broadcaster

    def _broadcast_loaded_layers(self, index, threshold):
        batch = self.broadcast_loads.get(index)
        if batch is None:
            return
        first, prepared, ready = batch
        if first == 0:
            ready.wait(torch.cuda.current_stream())
        # The forward may wait on a layer more than once, or skip layers; broadcast each once, in order.
        for layer in range(first, threshold + 1):
            self.broadcaster.broadcast_loaded_layer(layer, prepared)
        if threshold == self.num_layers - 1:
            del self.broadcast_loads[index]
        else:
            self.broadcast_loads[index] = (max(first, threshold + 1), prepared, ready)

    def finish_layer_wise_loading(self, counter_index):
        landed = self.layer_done_counter.finish(counter_index)
        exposed = self.layer_done_counter.exposed.pop(counter_index, 0.0)
        self._audit(
            "load_finish",
            index=counter_index,
            landed=landed,
            exposed_wait_ms=round(exposed * 1e3, 3),
        )
        return landed

    def _load_loop(self):
        while True:
            task = self.load_queue.get()
            try:
                if task is None:
                    return
                index, pending, ready, queued = task
                try:
                    self._load_batch(index, pending, ready, queued)
                except BaseException as error:
                    self.layer_done_counter.fail(index, error)
                    logger.exception("EGM layer-wise load batch failed")
            finally:
                self.load_queue.task_done()

    def _take_fault(self, name):
        if not self.fault_dir:
            return None
        trigger = os.path.join(self.fault_dir, name)
        try:
            with open(trigger) as f:
                spec = json.load(f)
            os.unlink(trigger)
        except FileNotFoundError:
            return None
        with open(os.path.join(self.fault_dir, "injected.jsonl"), "a") as f:
            f.write(
                json.dumps(dict(time=time.time(), pid=os.getpid(), fault=name, **spec))
                + "\n"
            )
        return spec

    def _load_batch(self, index, pending, ready, queued):
        t0 = time.perf_counter()
        if self.overlap_load_prep:
            ready.synchronize_indices()
        else:
            ready.synchronize()
        t_indices = time.perf_counter()
        transfers = list(pending.values())
        keys = [k for t in transfers for k in self._keys(t[PoolName.KV].keys)]
        rows = np.concatenate([self._entry_rows(t) for t in transfers], axis=1)
        fault = self._take_fault("fail-next-load")
        mode = None if fault is None else fault.get("mode", "copy")
        if mode == "evict":
            self.stores.get(self._routes.get(keys[0], self.write_id)).drop(keys)
        t1 = time.perf_counter()
        pinned_at = time.monotonic()
        # [(client, page positions, token, offsets, deadline)], each client held until released.
        groups = (
            self._try_reuse_lookup_leases(pending)
            if getattr(self, "reuse_lookup_lease", False) and mode != "evict"
            else None
        )
        reused_lease = groups is not None
        if groups is None:
            groups = self._acquire_all(keys)
        t2 = time.perf_counter()
        renewals = 0
        batch = None
        try:
            read_groups, layer_end = self._read_plan(
                groups, self.layout.local_pages(rows)
            )
            t3 = time.perf_counter()
            fail_layer = int(fault["layer"]) if mode == "copy" else None
            if self.overlap_load_prep:
                ready.synchronize()  # The copy writes slots the forward may still use.
            t_forward = time.perf_counter()
            batch = self.reader.read(read_groups)
            t4 = time.perf_counter()
            if mode == "stall":
                time.sleep(
                    float(fault.get("ms", 0)) / 1e3
                )  # A stuck reader: its lease must expire.
            deadline = min(g[4] for g in groups)
            # Renew once a quarter of the lease is left, so a renewal lands before it lapses.
            margin = (deadline - pinned_at) / 4
            first = None
            for layer in range(self.num_layers):
                status = self.reader.wait_group(batch, layer_end[layer])
                if status.groups_done <= layer_end[layer]:
                    raise RuntimeError(
                        f"EGM read failed before layer {layer} landed: "
                        f"{status.state.value} {status.error}"
                    )
                if fail_layer is not None and layer >= fail_layer:
                    raise RuntimeError(f"injected EGM load failure at layer {layer}")
                now = time.monotonic()
                if now > deadline:
                    # The store may already have unpinned and reused these slots.
                    raise RuntimeError(f"EGM lease expired before layer {layer} landed")
                if now > deadline - margin and renewals < self.lease_renewals:
                    groups = self._renew_groups(groups)
                    deadline = min(g[4] for g in groups)
                    renewals += 1
                self.layer_done_counter.complete(index, layer)
                first = first or time.perf_counter()
            t5 = time.perf_counter()
        finally:
            if batch is not None:
                self._finish_batch(
                    batch
                )  # Drains every group, including those after a failure.
            for client, _, token, _, _ in groups:
                self._release_quietly(client, token)
                self.stores.unhold(client)
        t6 = time.perf_counter()
        # M8 segments: lease_ms / read_ms (build + submit + every layer landed) / finalize_ms;
        # lookup_ms is in the lookup event, exposed_wait_ms in load_finish (joined by index).
        self._audit(
            "load",
            index=index,
            reqs=len(transfers),
            pages=len(keys),
            stores=[dict(store=g[0].store_id, pages=len(g[1])) for g in groups],
            queue_ms=_ms(queued, t0),
            # ready_ms: waiting for the page indices and the forward (both before t1, or
            # indices first and the forward after the read plan with overlap_load_prep).
            ready_ms=_ms(t0, t_indices) + _ms(t3, t_forward),
            indices_ms=_ms(t0, t_indices),
            forward_ms=_ms(t3, t_forward),
            lease_ms=_ms(t1, t2),
            reused_lease=reused_lease,
            read_ms=_ms(t2, t5),
            build_ms=_ms(t2, t3),
            submit_ms=_ms(t_forward, t4),
            renewals=renewals,
            first_layer_ms=_ms(t4, first),
            copy_ms=_ms(t4, t5),
            finalize_ms=_ms(t5, t6),
            total_ms=_ms(queued, t5),
        )

    def _read_plan(self, groups, local):
        """ReadGroups in layer-major order, and the index of the last group carrying each layer."""
        slot = self.layout.slot_bytes
        spaces = self.layout.spaces(local)
        parts = []  # (region, residue, store page ids, local page ids per space)
        for client, pos, _, offsets, _ in groups:
            offsets, pos = np.asarray(offsets, dtype=np.int64), np.asarray(pos)
            residues = offsets % slot
            for residue in np.unique(residues).tolist():
                mask = residues == residue
                dst = [local[space[0]][pos[mask]] for space in spaces]
                parts.append((client.region, residue, offsets[mask] // slot, dst))
        read_groups, layer_end = [], [0] * self.num_layers
        chunks = self._layer_chunks
        if (
            self._auto_groups
            and local.shape[1] * self.layout.object_bytes <= self._single_group_bytes
        ):
            chunks = self._one_chunk
        for layers in chunks:
            for region, residue, src, dst in parts:
                for space, dst_pages in zip(spaces, dst):
                    buffers = self._read_buffers(region, residue, layers, space)
                    if buffers:
                        read_groups.append(
                            ReadGroup(
                                buffers=buffers, src_pages=src, dst_pages=dst_pages
                            )
                        )
            for layer in layers:
                layer_end[layer] = len(read_groups) - 1
        return read_groups, layer_end

    def _read_buffers(self, region, residue, layers, space):
        """One tuple per (region, layers, space), reused so kv_peer_read's per-buffer checks are cached."""
        key = ("r", region.region_id, residue, layers, space)
        with self._buffers_lock:
            got = self._buffers.get(key)
        if got is None:
            items = self.layout.items
            got = tuple(
                PeerBuffer(
                    src_region=region,
                    src_offset=residue + items[i][4],
                    dst_base=items[i][1],
                    page_bytes=items[i][2],
                    dst_num_pages=items[i][3],
                    src_stride=self.layout.slot_bytes,
                )
                for layer in layers
                for i in self.layout.layer_items[layer]
                if items[i][0] in space
            )
            with self._buffers_lock:
                self._buffers[key] = got
        return got

    def _write_buffers(self, region, residue, space):
        """Every buffer of the entries in ``space``: an offload writes whole page objects."""
        key = ("w", region.region_id, residue, space)
        with self._buffers_lock:
            got = self._buffers.get(key)
        if got is None:
            got = tuple(
                PeerWriteBuffer(
                    dst_region=region,
                    dst_offset=residue + offset,
                    src_base=base,
                    page_bytes=size,
                    src_num_pages=pages,
                    dst_stride=self.layout.slot_bytes,
                )
                for entry, base, size, pages, offset in self.layout.items
                if entry in space
            )
            with self._buffers_lock:
                self._buffers[key] = got
        return got

    def _forget_buffers(self, live_regions):
        """Drop cached buffer tuples of regions no longer mapped (a restarted store)."""
        with self._buffers_lock:
            for key in [k for k in self._buffers if k[1] not in live_regions]:
                del self._buffers[key]

    def _finish_batch(self, batch):
        """Wait out every group, then release; an uncertain batch stays pinned by the reader."""
        status = self.reader.wait(batch)
        if status.state in (ReadState.SUCCESS, ReadState.FAILED_DRAINED):
            self.reader.release(batch)
        else:
            logger.error("EGM copy left %s: %s", status.state.value, status.error)
        return status

    def _try_reuse_lookup_leases(self, pending, margin_s=1.0):
        """Build load pin groups from unexpired lookup leases without re-acquiring, or return None."""
        popped = [(rid, self._pop_lookup_lease(rid)) for rid in pending]
        all_cached = [entry for _, entries in popped if entries for entry in entries]
        if any(not entries for _, entries in popped):
            if all_cached:
                self._release_cached_leases(all_cached)
            return None
        now = time.monotonic()
        groups = []
        used_tokens = set()
        base = 0
        try:
            for (rid, entries), by_name in zip(popped, pending.values()):
                req_keys = self._keys(by_name[PoolName.KV].keys)
                by_key = {}
                for entry in entries:
                    store_id, leased_keys, token, offsets, deadline = entry
                    if deadline <= now + margin_s:
                        raise _LeaseMiss
                    for k, off in zip(leased_keys, offsets):
                        by_key.setdefault(k, (entry, off))
                per_entry = OrderedDict()
                for local_i, k in enumerate(req_keys):
                    hit = by_key.get(k)
                    if hit is None:
                        raise _LeaseMiss
                    entry, off = hit
                    rec = per_entry.setdefault(id(entry), (entry, [], []))
                    rec[1].append(base + local_i)
                    rec[2].append(off)
                for entry, pos_list, off_list in per_entry.values():
                    store_id, _, token, _, deadline = entry
                    client = self.stores.hold(store_id)
                    if client is None:
                        raise _LeaseMiss
                    groups.append(
                        (
                            client,
                            np.asarray(pos_list, dtype=np.int64),
                            token,
                            off_list,
                            deadline,
                        )
                    )
                    used_tokens.add((store_id, token))
                base += len(req_keys)
        except _LeaseMiss:
            for client, _, _, _, _ in groups:
                self.stores.unhold(client)
            if all_cached:
                self._release_cached_leases(all_cached)
            return None
        unused = [e for e in all_cached if (e[0], e[2]) not in used_tokens]
        if unused:
            self._release_cached_leases(unused)
        return groups

    def _acquire_all(self, keys):
        """Pin every page on the store the lookup found it in; all-or-nothing."""
        by_store = OrderedDict()
        for i, key in enumerate(keys):
            by_store.setdefault(self._routes.get(key, self.write_id), []).append(i)
        items = list(by_store.items())

        def acquire_one(item):
            store_id, pos = item
            client = self.stores.hold(store_id)
            if client is None:
                return store_id, pos, None, RuntimeError(
                    f"EGM store {store_id} is no longer connected"
                )
            try:
                lease = client.acquire([keys[i] for i in pos], self.lease_ttl_ms)
            except BaseException as error:
                self.stores.unhold(client)
                return store_id, pos, None, error
            if lease is None:
                self.stores.unhold(client)
                return store_id, pos, None, RuntimeError(
                    f"EGM objects evicted before load ({len(pos)} pages on {store_id})"
                )
            token, offsets, deadline = lease
            return (
                store_id,
                pos,
                (client, np.asarray(pos, dtype=np.int64), token, offsets, deadline),
                None,
            )

        pool = getattr(self, "_fanout_pool", None)
        if getattr(self, "parallel_acquire", False) and len(items) > 1 and pool is not None:
            results = list(pool.map(acquire_one, items))
            groups, first_err = [], None
            for _, _, group, err in results:
                if group is not None:
                    groups.append(group)
                elif first_err is None:
                    first_err = err
            if first_err is not None:
                for client, _, token, _, _ in groups:
                    self._release_quietly(client, token)
                    self.stores.unhold(client)
                raise first_err
            return groups

        groups = []
        try:
            for item in items:
                _, _, group, err = acquire_one(item)
                if err is not None:
                    raise err
                groups.append(group)
        except BaseException:
            for client, _, token, _, _ in groups:
                self._release_quietly(client, token)
                self.stores.unhold(client)
            raise
        return groups

    def _renew_groups(self, groups):
        """Extend every pin of a load in flight; the slots, tokens and offsets stay the same."""
        renewed = []
        for client, pos, token, offsets, _ in groups:
            deadline = client.renew(token, self.lease_ttl_ms)
            if deadline is None:
                raise RuntimeError(
                    f"EGM lease on {client.store_id} lapsed before it was renewed"
                )
            renewed.append((client, pos, token, offsets, deadline))
        return renewed

    def _release_quietly(self, client, token):
        try:
            client.release(token)
        except (ConnectionError, RuntimeError) as error:
            # The lease still expires on the service side.
            self._audit("release_failed", store=client.store_id, error=str(error))

    # ---- offload ----

    def offload(self, transfers, session_id=None):
        if self.read_only:
            return False
        by_name = self._by_entry(
            self.pool_group.resolve_transfers(transfers, allow_partial=True)
        )
        if by_name is None:
            return False
        if not self.offload_owner:
            # Rank 0 writes the replicated pages; every rank reports so the per-rank counts match.
            self.offload_results.put(True)
            return True
        self.freeze_gc_once()
        self.offload_queue.put(
            (by_name, self.record_transfer_ready(), time.perf_counter())
        )
        return True

    def touch_prefix(self, keys):
        # Queued behind the chain's offloads, so the touch lands after their commits.
        self.offload_queue.put(_PrefixTouch(self._keys(keys)))

    def _offload_loop(self):
        while True:
            task = self.offload_queue.get()
            try:
                if task is None:
                    return
                if isinstance(task, _PrefixTouch):
                    try:
                        self._touch_stored(task.keys)
                    except Exception:
                        logger.exception("EGM prefix touch failed")
                    continue
                try:
                    success = self._offload_one(*task)
                    self.stats["offload"] += success
                except BaseException:
                    logger.exception("EGM offload failed")
                    success = False
                self.offload_results.put(success)
            finally:
                self.offload_queue.task_done()

    def _offload_one(self, by_name, ready, queued):
        t0 = time.perf_counter()
        ready.synchronize()
        keys = self._keys(by_name[PoolName.KV].keys)
        rows = self._entry_rows(by_name)
        t1 = time.perf_counter()
        holders = self._holders(keys)
        # A page a write store holds is only touched there (alloc reports it as
        # existing), never copied to another write store; other stores' pages are skipped.
        bound = [h if h in self.write_ids else None for h in holders]
        pending = np.array(
            [h is None or b is not None for h, b in zip(holders, bound)], dtype=bool
        )
        dedup_remote = int((~pending).sum())
        if self.wants_prefix_touch:
            for i in np.flatnonzero(~pending):
                self._note_offloaded(keys[i], holders[i])
        t2 = time.perf_counter()
        steps = []
        for store_id, evict in self._write_plan():
            if not pending.any():
                break
            if store_id is None:
                unbound = pending & np.array([b is None for b in bound], dtype=bool)
                store_id = self._place(int(unbound.sum()))
                if store_id is None:
                    continue
            mask = pending & np.array(
                [b is None or b == store_id for b in bound], dtype=bool
            )
            if not mask.any():
                continue
            left, step = self._write_step(
                store_id=store_id, keys=keys, rows=rows, pending=mask, evict=evict
            )
            pending = (pending & ~mask) | left
            bound = [None if b == store_id else b for b in bound]
            steps.append(step)
        self._audit(
            "offload",
            pages=len(keys),
            new=sum(s["new"] for s in steps),
            dedup=sum(s["dedup"] for s in steps),
            dedup_remote=dedup_remote,
            full=int(pending.sum()),
            steps=steps,
            queue_ms=_ms(queued, t0),
            ready_ms=_ms(t0, t1),
            dedup_ms=_ms(t1, t2),
            total_ms=_ms(queued, time.perf_counter()),
        )
        return not pending.any()

    def _write_plan(self):
        """(store id, evict) attempts in order; None means "ask the master where"."""
        evict = [(store_id, True) for store_id in self._evict_order()]
        if self.master is None and len(self.write_ids) == 1:
            return evict
        fill = [(store_id, False) for store_id in self.write_ids]
        if self.master is None or self.no_spill:
            return fill + evict
        # Fill free space anywhere in the domain before evicting a write store.
        return fill + [(None, False)] + evict

    def _evict_order(self):
        """Write stores starting from the next one in turn, so each of them keeps rotating."""
        turn = self._evict_turn % len(self.write_ids)
        self._evict_turn += 1
        return self.write_ids[turn:] + self.write_ids[:turn]

    def _place(self, pages):
        try:
            store_id = self.master.rpc(
                "place",
                nbytes=pages * self.layout.object_bytes,
                exclude=self.write_ids,
                host=self.host,
                numa=self.numa,
            )
        except _MASTER_ERRORS as error:
            self._audit("master_failed", call="place", error=str(error))
            return None
        return store_id if store_id in self.stores.ids() else None

    def _write_step(self, *, store_id, keys, rows, pending, evict):
        """Write the pending pages to one store; returns (pages still pending, audit record)."""
        client = self.stores.hold(store_id)
        if client is None:
            return pending, dict(store=store_id, evict=evict, new=0, dedup=0, full=0)
        try:
            return self._write_to(client, keys, rows, pending, evict)
        finally:
            self.stores.unhold(client)

    def _write_to(self, client, keys, rows, pending, evict):
        t0 = time.perf_counter()
        idx = np.flatnonzero(pending)
        token, offsets, deadline = client.alloc(
            [keys[i] for i in idx], self.layout.object_bytes, evict=evict
        )
        offsets = np.asarray(offsets, dtype=np.int64)
        new = offsets >= 0
        t1 = time.perf_counter()
        fault = self._take_fault("stall-next-offload")
        if fault is not None:
            time.sleep(
                float(fault.get("ms", 0)) / 1e3
            )  # A stuck writer: its reservation must expire.
        if new.any():
            try:
                if time.monotonic() > deadline:
                    # Too late to start: the service may already have quarantined these slots.
                    raise RuntimeError(
                        "EGM write reservation expired before the copy started"
                    )
                self._write_pages(client, rows[:, idx[new]], offsets[new])
            except BaseException as error:
                # A copy that may still land must not find its slots handed to someone else.
                client.abort(token, quarantine=isinstance(error, _UncertainCopy))
                raise
            if time.monotonic() > deadline:
                # The service has quarantined these slots; committing would publish nothing useful.
                client.abort(token)
                raise RuntimeError(
                    "EGM write reservation expired before the copy landed"
                )
            # A reservation with no new slot is never recorded, so only commit when one was taken.
            client.commit(token)
        t2 = time.perf_counter()
        full = offsets == FULL
        remaining = pending.copy()
        remaining[idx[~full]] = False
        if self.wants_prefix_touch:
            for i in idx[~full]:
                self._note_offloaded(keys[i], client.store_id)
        return remaining, dict(
            store=client.store_id,
            evict=evict,
            new=int(new.sum()),
            dedup=int((offsets == EXISTS).sum()),
            full=int(full.sum()),
            alloc_ms=_ms(t0, t1),
            copy_commit_ms=_ms(t1, t2),
        )

    def _write_pages(self, client, rows, offsets):
        """Scatter whole page objects into the store's reserved slots; returns once they landed."""
        status = self._finish_batch(
            self.reader.write(self._write_groups(client.region, rows, offsets))
        )
        if status.state == ReadState.FAILED_UNCERTAIN:
            raise _UncertainCopy(status.error)
        if status.state != ReadState.SUCCESS:
            raise RuntimeError(f"EGM write failed: {status.state.value} {status.error}")

    def _write_groups(self, region, rows, offsets):
        """WriteGroups for pages at ``rows`` going to the slots at byte ``offsets`` of ``region``."""
        local = self.layout.local_pages(rows)
        slot = self.layout.slot_bytes
        residues = offsets % slot
        groups = []
        for residue in np.unique(residues).tolist():
            mask = residues == residue
            for space in self.layout.spaces(local[:, mask]):
                groups.append(
                    WriteGroup(
                        buffers=self._write_buffers(region, residue, space),
                        src_pages=local[space[0]][mask],
                        dst_pages=offsets[mask] // slot,
                    )
                )
        return groups

    def _note_offloaded(self, key, store_id):
        self._offloaded[key] = store_id
        self._offloaded.move_to_end(key)
        while len(self._offloaded) > _ROUTE_CACHE_KEYS:
            self._offloaded.popitem(last=False)

    def _should_touch_store(self, store_id, client):
        gate = getattr(self, "touch_gate", "always")
        if gate in ("always", None, False, 0, 0.0):
            return True
        evicting = getattr(self, "_store_evicting", {}).get(store_id, False) or getattr(
            client, "evicting", False
        )
        if gate == "evict":
            return evicting
        if evicting:
            return True
        usage = getattr(self, "_store_usage", {}).get(store_id, 0.0)
        return usage >= float(gate)

    def _touch_stored(self, keys):
        """One touch per store known to hold pages of the prefix; unknown pages are skipped."""
        by_store = OrderedDict()
        for key in keys:
            store_id = self._offloaded.get(key) or self._routes.get(key)
            if store_id is not None:
                by_store.setdefault(store_id, []).append(key)

        targets = []
        skipped = 0
        for store_id, store_keys in by_store.items():
            client = self.stores.hold(store_id)
            if client is None:
                continue
            if not self._should_touch_store(store_id, client):
                self.stores.unhold(client)
                skipped += 1
                continue
            targets.append((store_id, client, store_keys))

        def touch_one(item):
            store_id, client, store_keys = item
            try:
                return client.touch(store_keys)
            except (ConnectionError, RuntimeError) as error:
                self._audit("touch_failed", store=store_id, error=str(error))
                return 0
            finally:
                self.stores.unhold(client)

        pool = getattr(self, "_fanout_pool", None)
        if getattr(self, "parallel_touch", False) and len(targets) > 1 and pool is not None:
            touched = sum(pool.map(touch_one, targets))
        else:
            touched = sum(touch_one(item) for item in targets)

        self.stats["touch"] += 1
        self._audit(
            "touch",
            pages=len(keys),
            located=sum(len(k) for k in by_store.values()),
            touched=touched,
            stores=len(targets),
            skipped_stores=skipped,
        )

    def num_completed_offloads(self):
        return self.offload_results.qsize()

    def pop_completed_offload(self):
        return self.offload_results.get_nowait()

    # ---- lifecycle ----

    def reset(self):
        self.pending_loads.clear()
        self.broadcast_loads.clear()
        lock = getattr(self, "_lookup_leases_lock", None)
        leases = getattr(self, "_lookup_leases", None)
        if lock is not None and leases is not None:
            with lock:
                leftover = [e for entries in leases.values() for e in entries]
                leases.clear()
            if leftover:
                self._release_cached_leases(leftover)
        self.load_queue.join()
        self.offload_queue.join()
        while True:
            try:
                self.offload_results.get_nowait()
            except Empty:
                break
        self.layer_done_counter.reset()

    def close(self):
        self.reset()
        self._stopping.set()
        self.load_queue.put(None)
        self.offload_queue.put(None)
        self.load_thread.join()
        self.offload_thread.join()
        if self.membership_thread is not None:
            self.membership_thread.join()
        if self.broadcaster is not None:
            self.broadcaster.destroy()
        self.stores.close_all()
        try:
            self.reader.close()
        except Exception as error:  # noqa: BLE001 - an uncertain batch keeps it open
            logger.error("EGM: kv_peer_read reader left open: %s", error)
        logger.info("EGM direct linker stats: %s", dict(self.stats))
        if self._audit_stream is not None:
            with self._audit_lock:
                self._audit_stream.close()
                self._audit_stream = None
