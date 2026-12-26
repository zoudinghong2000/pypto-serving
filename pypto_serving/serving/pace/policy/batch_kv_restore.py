# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# PACE-derived policy; original source hashes are recorded in NATIVE_POLICY_IMPORT.json.
"""Gamma recovery ordering: earliest sorting group, smallest marginal KV.

Pure inspection followed by the existing single native admission probe.
"""
from collections import Counter
import time

from .batch_kv_priority import RootBatchKVPriority


class BatchKVRestore:
    POLICY = 'earliest_sorting_room_batch_then_smallest_marginal_KV_head_only'

    def __init__(self, scheduler, batches=None):
        self.diagnostics_enabled = scheduler.pace_config.diagnostics
        self.batches = batches if batches is not None else RootBatchKVPriority(scheduler)
        self.counters = Counter()
        self.last = {}
        self.events = []
        self.last_marginal = None

    def choose(self, gate, demand, first, now, *, selected_keys=None, selected_sig=None):
        """Return the sorted head; original caller retains all admission checks.

        Formal candidates are never skipped or replaced by the old head.
        Non-formal warmup retains its original path.
        """
        self.last_marginal = None
        started = time.perf_counter_ns() if self.diagnostics_enabled else 0
        try:
            room = self.batches.refresh()
            candidates = gate._isolated_pressure - gate.selected
            formal = candidates & room.programs
            if not formal:
                self.counters['warmup_fallbacks'] += 1
                return first
            if len(formal) != len(candidates):
                return first
            if formal - self.batches.program_batches.keys():
                raise RuntimeError('Recovery Program lacks released root batch')
            # Refresh once per decision, sharing the selected snapshot already
            # calculated by the gamma controller. No stale prefix ownership.
            demand.include(gate._read_demand(candidates))
            choice_key = None
            if selected_sig is not None and demand.program_sigs is not None and not self.diagnostics_enabled:
                # Late re-batching and service tickets can change independently
                # of page ownership. Include the effective order of every root.
                choice_key = (selected_sig, self.batches.processed_batches, tuple(
                    (p, demand.program_sigs.get(p), self.batches.sorting_batch(p), gate.program_order[p])
                    for p in sorted(candidates)))
                cached = gate._restore_choice_cache
                if cached is not None and cached[0] == choice_key:
                    self.last_marginal = cached[2]
                    return cached[1]
            if selected_keys is None:
                selected_keys = demand.union_keys(gate.selected)
            before = demand.blocks(gate.selected) if self.diagnostics_enabled else 0
            rows = []
            for program in candidates:
                marginal = (demand.missing_by_program.get(program, 0)
                    + len(demand.by_program.get(program, set()) - selected_keys))
                rows.append((program, self.batches.sorting_batch(program),
                    marginal, gate.program_order[program]))
            rows.sort(key=lambda row: (row[1], row[2], row[3], row[0]))
            program, batch, marginal, order = rows[0]
            if choice_key is not None:
                self.last_marginal = marginal
                gate._restore_choice_cache = choice_key, program, marginal
            if self.diagnostics_enabled:
                self.counters['head_choices'] += 1
                self.last = dict(time_s=float(now), candidate=program, batch=batch,
                    marginal_blocks=marginal, post_add_blocks=before+marginal,
                    old_head=first, candidate_count=len(rows), candidates=rows,
                    selected_demand_blocks=before,
                    outcome='ordered_head_original_checks_pending')
                self.events.append(dict(self.last))
            return program
        finally:
            if self.diagnostics_enabled:
                self.counters['decision_cpu_wall_ns'] += time.perf_counter_ns()-started
                self.counters['decisions'] += 1

    def snapshot(self):
        return dict(policy=self.POLICY, diagnostics_enabled=self.diagnostics_enabled, gamma_only=True,
            program_batch_representative='earliest_root_room_batch',
            changes_program_numbering=True, changes_native_request_order=True,
            failed_probe_changes_original_order=False, checks_capacity=False,
            checks_prefill_guard=False, skips_candidates=False,
            falls_back_to_old_formal_head=False, counters=dict(self.counters),
            last=dict(self.last), events_retained=len(self.events))

    def export(self):
        return dict(schema='aps-batch-smallkv-head-only-v1', **self.snapshot(), events=list(self.events))
