# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# PACE-derived policy; original source hashes are recorded in NATIVE_POLICY_IMPORT.json.
"""G9 sorting groups and enhanced-mode isolation priority."""
from collections import Counter, defaultdict
import math
import time


class RootBatchKVPriority:
    POLICY = 'latest_sorting_room_batch_then_largest_marginal_KV'

    def __init__(self, scheduler):
        self.diagnostics_enabled = scheduler.pace_config.diagnostics
        self.scheduler = scheduler
        self.room = None
        self.processed_batches = 0
        self.program_batches = {}
        self.batch_members = Counter()
        self.batch_start_s = {}
        self.sorting_batches = {}
        self.late_sort_s = scheduler.pace_config.late_sort_s
        if not math.isfinite(self.late_sort_s) or self.late_sort_s <= 0:
            raise ValueError('G9 sorting interval must be finite and positive')
        self.late_epoch = 1
        self.events = []
        self.wall_ns = 0
        self.warmup_fallbacks = 0

    def refresh(self):
        room = getattr(self.scheduler, '_aps_root_waiting_room', None)
        if room is None:
            raise RuntimeError('Batch KV isolation requires the root waiting room')
        if self.room is not room:
            self.room = room
            self.processed_batches = 0
            self.program_batches = {}
            self.batch_members.clear()
            self.batch_start_s.clear()
            self.sorting_batches.clear()
            self.late_epoch = 1
        offset = getattr(room, 'batch_offset', 0)
        index = self.processed_batches - offset
        if not 0 <= index <= len(room.batches):
            raise RuntimeError('Root waiting-room batch history was truncated')
        for batch in room.batches[index:]:
            number = int(batch['batch'])
            if number <= 0:
                raise RuntimeError('Invalid root waiting-room batch number')
            slot = round((batch['deadline_s'] - room.anchor) / room.interval_s) - 1
            self.batch_start_s[number] = slot * room.interval_s
            for rid in batch['requests']:
                row = room.records[rid]
                if row['batch'] != number or row['release_s'] is None:
                    raise RuntimeError('Root batch has not been released completely')
                program = row['program_id']
                if program not in self.program_batches:
                    self.program_batches[program] = number
                    self.batch_members[number] += 1
            if not self.batch_members[number]:
                self.batch_start_s.pop(number, None)
        self.processed_batches = offset + len(room.batches)
        return room

    def retire(self, program):
        self.sorting_batches.pop(program, None)
        number = self.program_batches.pop(program, None)
        if number is not None:
            self.batch_members[number] -= 1
            if not self.batch_members[number]:
                del self.batch_members[number]
                self.batch_start_s.pop(number, None)

    def sorting_batch(self, program):
        return self.sorting_batches.get(program, self.program_batches[program])

    def reassign_sorting_batches(self, gate, now):
        room = getattr(self.scheduler, '_aps_root_waiting_room', None)
        if room is None or room.anchor is None:
            return
        elapsed = max(0., now - room.anchor)
        segment_s = self.late_sort_s / 2
        late_epoch = math.floor(elapsed / segment_s)
        if late_epoch < 2 or (self.room is room and late_epoch <= self.late_epoch):
            return
        self.refresh()
        live = self.program_batches.keys() & gate.program_order.keys()

        # Rebuild the current partition from the original batches. A new window
        # boundary can split a former group, so missed epochs need no replay.
        regions = defaultdict(list)
        for program in live:
            start = self.batch_start_s[self.program_batches[program]]
            segment = math.floor(start / segment_s)
            age = late_epoch - segment
            if age >= 2:
                width = self.late_sort_s * age / 200
                window = math.floor((start - segment * segment_s) / width)
                regions[segment, window].append(program)

        assignments = {}
        for programs in regions.values():
            earliest = min(self.program_batches[program] for program in programs)
            assignments.update(dict.fromkeys(programs, earliest))
        self.sorting_batches = assignments
        self.late_epoch = late_epoch

    def choose(self, demand, selected, order, now):
        started = time.perf_counter_ns() if self.diagnostics_enabled else 0
        try:
            room = self.refresh()
            candidates = [p for p in selected if demand.has_program(p)]
            if not candidates:
                return None, 0
            formal = [p for p in candidates if p in room.programs]
            if not formal:
                # Original warmup IDs do not enter the formal root room.
                self.warmup_fallbacks += 1
                return None
            if len(formal) != len(candidates):
                # A production root cohort may run alongside ordinary Programs.
                return None
            missing = set(candidates) - self.program_batches.keys()
            if missing:
                raise RuntimeError('Formal Program lacks released root batch: '+str(sorted(missing)))
            # Ownership includes every selected Program, including earlier
            # batches: a shared block only disappears with its final owner.
            owners = Counter(key for p in selected for key in demand.by_program.get(p, ()))
            rows = []
            for program in candidates:
                gain = demand.missing_by_program.get(program, 0) + sum(
                    owners[key] == 1 for key in demand.by_program.get(program, ()))
                rows.append((program, self.sorting_batch(program), gain, order[program]))
            victim = max(rows, key=lambda row: (row[1], row[2], row[3], row[0]))
            # Zero marginal gain remains eligible, so an entirely shared group
            # can be removed and its final owner can release those blocks.
            if self.diagnostics_enabled:
                self.events.append(dict(time_s=float(now), program_id=victim[0],
                    batch=victim[1], marginal_blocks=victim[2], candidates=sorted(rows)))
            return victim[0], victim[2]
        finally:
            if self.diagnostics_enabled:
                self.wall_ns += time.perf_counter_ns()-started

    def snapshot(self):
        return dict(policy=self.POLICY, diagnostics_enabled=self.diagnostics_enabled, program_batch_representative='earliest_root_room_batch',
                    program_batches=dict(self.program_batches), isolation_decisions=len(self.events),
                    sorting_batches=dict(self.sorting_batches), late_sort_s=self.late_sort_s,
                    late_sort_epoch=self.late_epoch if self.late_epoch >= 2 else None,
                    selection_wall_ns=self.wall_ns, warmup_fallbacks=self.warmup_fallbacks,
                    request_sort_changed=True, restore_order_changed=True)

    def export(self):
        return dict(schema='aps-root-batch-marginal-KV-v1', **self.snapshot(),
                    candidate_fields=['program_id','batch','marginal_blocks','root_service_order'],
                    events=list(self.events))
