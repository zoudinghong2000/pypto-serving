# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Program identities and read-only PACE views of the A3 grouped cache."""

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from types import SimpleNamespace

from .pathwait import normalize_parent_frontier


@dataclass(frozen=True)
class ProgramCall:
    run: str
    job: str
    call: str
    parents: tuple[str, ...]
    last_call: str | None = None
    is_last_step: bool | None = None
    ephemeral: bool = False
    namespace: bytes = b""

    @property
    def program(self):
        return f"ordinary-{self.job}" if self.ephemeral else f"{self.run}:{self.job}"

    @classmethod
    def parse(cls, job, call, parents, salt, *, last_call=None, is_last_step=None, namespace="default"):
        parents = normalize_parent_frontier(parents)
        if not all(isinstance(item, str) and 0 < len(item) <= 1024 for item in (job, call)) or parents is None:
            raise ValueError("PACE requires job_id, this_func_call and explicit parent_func_calls")
        if salt is not None and (not isinstance(salt, str) or len(salt) > 1024):
            raise ValueError("Invalid cache_salt")
        return cls((salt or "").split(":", 1)[0], job, call, parents, last_call, is_last_step,
                   namespace=cls.cache_key(namespace, salt))

    @staticmethod
    def cache_key(namespace, salt=None):
        if not namespace or len(namespace) > 64 or any(c.isspace() for c in namespace):
            raise ValueError("Invalid X-PyPTO-Cache-Namespace")
        if namespace == "default" and not salt:
            return b""
        scope = json.dumps((namespace, salt or ""), separators=(",", ":"))
        return hashlib.sha256(scope.encode()).digest()

    @classmethod
    def ordinary(cls, rid, namespace="default"):
        # No colon in this internal ID, so user-supplied run:job cannot collide.
        return cls("", rid, rid, (), ephemeral=True, namespace=cls.cache_key(namespace))


class RequestView:
    def __init__(self, owner, raw, ingress_order):
        self.owner = owner
        self.raw = raw
        self.job_id = raw.pace_call.program
        self.request_id = raw.request_id
        self.arrival_time = owner.clock()
        # Tie-break equal timestamps at ingress, before a root can be held.
        self.arrival_key = (raw.arrival_time, ingress_order)
        self.num_preemptions = 0
        self.terminal = None
        self.potential = 0
        self.deferred_prefix = False
        self.restore_gain = 0
        self.restore_base = 0
        self.replay_target = 0
        self.started_at = None
        self.private_key = None
        self.confirmed = 0

    @property
    def status(self):
        return self.raw.status

    def is_finished(self):
        return self.terminal is not None or self.raw.status.is_finished

    @property
    def num_prompt_tokens(self):
        return self.raw.num_prompt_tokens

    @property
    def num_output_tokens(self):
        return len(self.raw.output_token_ids)

    @property
    def num_tokens(self):
        return self.num_prompt_tokens + self.num_output_tokens

    @property
    def num_computed_tokens(self):
        return self.owner.projected_frontiers.get(self.request_id, self.raw.num_computed_tokens)

    @property
    def block_hashes(self):
        return self.raw


class PolicyQueue:
    def __init__(self):
        self._requests = {}
        self._keys = {}

    def add_request(self, request):
        rid = request.request_id
        self._requests[rid] = request
        self._keys[rid] = (3, 0, request.num_prompt_tokens, request.arrival_time, rid)

    def remove_request(self, request):
        self._requests.pop(request.request_id, None)
        self._keys.pop(request.request_id, None)

    def refresh_priorities(self, priorities):
        self._keys.update(priorities)

    def __iter__(self):
        return iter([self._requests[rid] for rid in sorted(self._requests, key=self._keys.__getitem__)])

    def __len__(self):
        return len(self._requests)


class GroupedCacheView:
    """Charge full-history pages. Only the native allocator can grant a placement."""

    def __init__(self, manager):
        self.manager = manager
        self.pool = manager._group_pools["c1a"]
        self.block_size = self.pool.spec.spec.token_capacity
        self.blocks = self.pool.blocks
        self.enable_caching = manager.enable_prefix_cache
        self.capacity_blocks = self.gate_capacity_blocks = len(self.blocks)
        self.partitions = range(manager.group_partition_count)
        self._hints = {}
        self.min_gain = 0

    @property
    def free_blocks(self):
        return sum(self.pool.num_free_blocks_in(p) for p in self.partitions)

    def assigned_blocks(self, rid):
        return tuple(b for b in self.pool.request_blocks.get(rid, ()) if b is not None)

    def assigned_block_version(self, rid):
        blocks = self.pool.request_blocks.get(rid)
        if not blocks:
            return None
        # C1A grows by appending to a full-history table until release.
        return self.pool.request_partitions[rid], len(blocks), blocks[0].block_id, blocks[-1].block_id

    def assigned_block_ids(self, rid):
        return tuple(b.block_id for b in self.assigned_blocks(rid))

    def lookup_prefix_version(self, raw, tokens):
        counts = Counter(self.manager._group_request_partitions.values())
        pages = tuple((counts[p], self.manager.group_admission_state(p)) for p in self.partitions)
        # A decode can change the equal-hit winner without allocating a page.
        # The rotating tie break also changes when the loads themselves tie.
        rank = None
        if self.manager.enable_dplb or self.manager.tiering is not None:
            rank = (tuple(self.manager.iter_group_load()), self.manager._next_group_partition)
        return pages, rank, raw.prefix_input_tokens, raw.group_checkpoint_boundary, tokens // self.block_size

    def resident(self, raw):
        if not self.enable_caching or not raw.group_checkpoint_boundary:
            return {}, 0, None
        return self.manager.select_group_prefix_blocks(
            raw.group_block_hashes, max_cache_hit_tokens=raw.group_checkpoint_boundary,
            load_tokens=raw.prefix_input_tokens,
        )

    def lookup_prefix_block_ids(self, raw, tokens):
        tables, hit, _ = self.resident(raw)
        return tuple(b.block_id for b in tables.get("c1a", ())[:min(hit, tokens) // self.block_size])

    def best_hit(self, raw):
        tier = self.manager.tiering
        version = (self.lookup_prefix_version(raw, 0), tier.tier.revision if tier is not None else None)
        cached = self._hints.get(raw.request_id)
        if cached and cached[0] == version:
            return cached[1]
        hit = self.resident(raw)[1]
        if tier is not None and raw.group_checkpoint_boundary and hit < raw.group_checkpoint_boundary:
            host = tier.match_prefix(raw.group_block_hashes, raw.group_checkpoint_boundary,
                                     load_tokens=raw.prefix_input_tokens)
            if host[1] - hit >= self.min_gain:
                hit = max(hit, host[1])
        self._hints[raw.request_id] = version, hit
        return hit

    def invalidate(self, rid):
        self._hints.pop(rid, None)


class PolicyContext:
    def __init__(self, owner):
        self.owner = owner
        self.waiting = PolicyQueue()
        self.requests = {}
        self.cache = GroupedCacheView(owner.kv_cache_manager)
        self.block_size = self.cache.block_size
        self.pace_config = owner.pace_config
        self._pathwait_state = owner.path_state
        self.max_num_running_reqs = owner.config.max_num_running_reqs
        self.scheduler_config = owner.config
        self._aps_waiting_admission_stop_reason = None
        self._aps_root_waiting_room = SimpleNamespace(
            pending={}, records={}, batches=[], programs=set(), batch_offset=0,
            interval_s=self.pace_config.root_waiting_room_s, anchor=None, whitelist=None)

    @property
    def max_num_scheduled_tokens(self):
        return self.owner.config.max_num_scheduled_tokens

    @property
    def prefill_token_budget(self):
        return self.owner._single_prefill_dispatch_limit()

    @property
    def decoupled_decode_budget(self):
        # A3 issues prefill and decode on distinct, homogeneous turns.
        return self.owner.config.requires_homogeneous_prefill_decode

    @property
    def running(self):
        return [self.requests[request.request_id] for request in self.owner.running
                if request.request_id in self.requests]

    def pause(self, request, timestamp):
        return self.owner.pause(request.raw)

    def blocked_decoders(self, dispatched):
        if not self.decoupled_decode_budget:
            return ()
        return tuple(
            (view, view.num_preemptions) for view in self.running
            if view.request_id not in dispatched and view.request_id not in self.owner.draining
            and not view.raw.is_prefill and view.raw.num_new_tokens_needed > 0
            and not view.raw.scheduling_held and not view.raw.prefill_complete
            and not view.raw.terminal_prefill_in_flight and not self.owner._is_tail_held(view.raw)
        )

    def _pathwait_remaining_uncached_prefill(self, request):
        position = request.num_computed_tokens
        if not position:
            position = self.owner._prefill_start(request.raw, self.cache.best_hit(request.raw))
        return max(0, request.raw.num_prefill_tokens - position)
