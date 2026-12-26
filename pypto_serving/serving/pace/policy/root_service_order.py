# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# PACE-derived policy; original source hashes are recorded in NATIVE_POLICY_IMPORT.json.
"""Assign root tickets from service/forced events, never from Program IDs."""
import heapq


class RootServiceOrder:
    UNASSIGNED = 10**12

    def __init__(self, gate):
        self.diagnostics_enabled = gate.scheduler.pace_config.diagnostics
        self.gate = gate
        self.tickets = {}
        self.program_tickets = {}
        self.events = []
        self.next_ticket = 0

    def register(self, request):
        g = self.gate
        program = g.program(request)
        if program not in self.program_tickets and g.program_order[program] < self.UNASSIGNED:
            g.program_order[program] = self.UNASSIGNED+g.program_order[program]
        if program not in g.selected:
            self.prepare_isolation(float(g.clock()))

    def assign(self, rid, now, reason):
        rid = str(rid)
        g = self.gate
        state = g.scheduler._pathwait_state.requests.get(rid)
        if state is None or not state.is_root or rid in self.tickets:
            return
        self.next_ticket += 1
        self.tickets[rid] = self.next_ticket
        p = state.program_id
        if p not in self.program_tickets:
            self.program_tickets[p] = self.next_ticket
            g.program_order[p] = self.next_ticket
            # Previously inserted heap entries carry obsolete native orders.
            g._probe_heap = [(g.program_order[p], p) for p in g._isolated_pressure]
            heapq.heapify(g._probe_heap)
        if self.diagnostics_enabled:
            self.events.append(dict(request_id=rid, program_id=p, ticket=self.next_ticket,
                                    time_s=float(now), reason=reason))

    def before(self, now):
        g = self.gate
        state = g.scheduler._pathwait_state
        forced = []
        for rid, request in g.scheduler.requests.items():
            path = state.requests.get(str(rid))
            if path is not None and path.is_root and str(rid) not in self.tickets and not request.is_finished():
                if state.waiting_tier(str(rid), now) == 2:
                    forced.append((path.enqueue_order, path.arrival_time, str(rid)))
        for _, _, rid in sorted(forced):
            self.assign(rid, now, 'root_forced')

    def prepare_isolation(self, now):
        g = self.gate
        state = g.scheduler._pathwait_state
        queue = []
        for rid, request in g.scheduler.requests.items():
            rid = str(rid)
            path = state.requests.get(rid)
            if path is None or not path.is_root or rid in self.tickets or request.is_finished():
                continue
            tier = state.waiting_tier(rid, now)
            left = int(g.scheduler._pathwait_remaining_uncached_prefill(request)) if tier == 3 else 0
            key = state.waiting_key(rid, now, remaining_uncached_prefill=left, known_tier=tier)
            queue.append((key, rid))
        for _, rid in sorted(queue):
            self.assign(rid, now, 'isolation_waiting_order')

    def dispatched(self, output, now):
        for rid, count in output.scheduled_tokens.items():
            if int(count) > 0:
                self.assign(rid, now, 'root_running')

    def snapshot(self):
        return dict(program_representative='earliest_root_ticket',
                    next_ticket=self.next_ticket, program_tickets=dict(self.program_tickets),
                    events=list(self.events), preset_program_numbers=False)

    def copy_for(self, gate):
        result = type(self)(gate)
        result.tickets = dict(self.tickets)
        result.program_tickets = dict(self.program_tickets)
        result.next_ticket = self.next_ticket
        return result
