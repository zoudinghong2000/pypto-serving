# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# PACE-derived policy; original source hashes are recorded in NATIVE_POLICY_IMPORT.json.
"""Read physical block ownership without allocating, pinning or cache lookup."""
import time


class RunningKVTrace:
    SCHEMA = 'aps-running-kv-blocks-v1'
    FIELDS = ['sequence', 'monotonic_s', 'phase', 'running_requests',
              'running_unique_blocks', 'running_block_references',
              'pool_used_blocks', 'pool_free_blocks', 'other_held_blocks',
              'free_cached_blocks', 'queued_requests', 'eligible_queued_requests',
              'selected_programs', 'scheduled_tokens', 'native_admission_stop',
              'policy_action', 'selected_demand_blocks', 'restore_candidate',
              'restore_post_add_blocks', 'requests']

    def __init__(self, *, enabled=False):
        self.enabled = enabled
        self.rounds = []
        self.request_index = {}
        self.requests = []
        self.cpu_ns = self.wall_ns = 0
        self.metadata = None

    def capture(self, gate, sequence, now, phase, output=None):
        if not self.enabled:
            return
        cpu, wall = time.process_time_ns(), time.perf_counter_ns()
        scheduler = gate.scheduler
        cache = scheduler.cache
        capacity = int(cache.capacity_blocks)
        if self.metadata is None:
            self.metadata = {'capacity_blocks': capacity,
                             'block_bytes_per_rank': None,
                             'block_tokens': int(cache.block_size),
                             'null_block_excluded': getattr(cache, 'null_block_excluded', False),
                             'policy_diagnostics_scope': 'Native physical pages; bytes unavailable from scheduler metadata'}
        held = {b.block_id for b in cache.blocks if b.ref_cnt > 0}
        free = int(cache.free_blocks)
        assert len(held) + free == capacity
        free_cached = sum(b.ref_cnt == 0 and b.block_hash is not None for b in cache.blocks)
        running_blocks = set()
        references = 0
        requests = []
        for request in scheduler.running:
            rid = str(request.request_id)
            assert getattr(request.status, 'name', None) == 'RUNNING'
            if rid not in self.request_index:
                self.request_index[rid] = len(self.requests)
                self.requests.append((rid, gate.program(request)))
            blocks = [b.block_id for b in cache.assigned_blocks(rid)]
            references += len(blocks)
            running_blocks.update(blocks)
            requests.append((self.request_index[rid], len(blocks),
                             int(request.num_tokens), int(request.num_computed_tokens),
                             int(request.num_output_tokens)))
        assert running_blocks <= held
        ratio_decision = getattr(gate, '_last_ratio_decision', {})
        decision = getattr(gate, '_last_demand', {})
        # Before policy, the saved decision belongs to the previous round.
        # RC1 can also switch back to R1 without calculating a new gamma
        # snapshot. Neither case provides current gamma diagnostics.
        if (phase != 'after_schedule' or decision.get('time_s') is None
                or decision['time_s'] != ratio_decision.get('time_s')):
            decision = {}
        action = (decision.get('action', ratio_decision.get('action'))
                  if phase == 'after_schedule' else None)
        candidate = post_add = None
        if action == 'restore_veto_gamma':
            # Read the snapshot the controller already calculated. Do not call
            # its candidate picker or repeat prefix-cache lookup/heap changes.
            snapshot = gate._last_snapshot
            programs = set(snapshot.by_program) | set(getattr(snapshot, 'missing_by_program', ()))
            candidates = (programs & gate.program_order.keys()) - gate.selected
            if candidates:
                candidate = min(candidates, key=lambda p: gate.program_order[p])
                post_add = snapshot.blocks(gate.selected | {candidate})
        queued = sum(len(members) for members in gate._queue_members.values())
        visible = sum(gate._visible_counts.values())
        self.rounds.append((sequence, float(now), phase, len(scheduler.running),
            len(running_blocks), references, len(held), free, len(held - running_blocks),
            free_cached, queued, visible, len(gate.selected),
            sum(output.scheduled_tokens.values()) if output is not None else None,
            getattr(scheduler, '_aps_waiting_admission_stop_reason', None) if output is not None else None,
            action, decision.get('blocks_after'), candidate, post_add, requests))
        self.cpu_ns += time.process_time_ns() - cpu
        self.wall_ns += time.perf_counter_ns() - wall

    def status(self):
        return {'schema': self.SCHEMA, 'enabled': self.enabled,
                'last_sequence': self.rounds[-1][0] if self.rounds else 0,
                'retained_samples': len(self.rounds), 'capture_cpu_ns': self.cpu_ns,
                'capture_wall_ns': self.wall_ns, 'metadata': self.metadata,
                'latest': dict(zip(self.FIELDS, self.rounds[-1])) if self.rounds else None}

    def export(self, after_sequence=0):
        return {**self.status(), 'fields': self.FIELDS,
                'request_fields': ['request_id', 'program_id'],
                'requests': self.requests,
                'sample_request_fields': ['request_index', 'allocated_blocks',
                                         'current_tokens', 'computed_tokens', 'output_tokens'],
                'rounds': [r for r in self.rounds if r[0] > int(after_sequence)]}
