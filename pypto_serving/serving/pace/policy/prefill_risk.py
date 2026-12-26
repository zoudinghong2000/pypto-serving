# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# PACE-derived policy; original source hashes are recorded in NATIVE_POLICY_IMPORT.json.
"""Persistent logical-call risk marks, independent of the current alarm."""
from collections import Counter


# Keep the upstream spellings for callers that expose the original policy ABI.
_COMPLETED = frozenset({
    'FINISHED_EOS', 'FINISHED_LENGTH', 'FINISHED_STOP',
    'FINISHED_STOPPED', 'FINISHED_LENGTH_CAPPED',
})


class PrefillRisk:
    def __init__(self, *, diagnostics=False):
        self.diagnostics_enabled = diagnostics
        self.rows = {}
        self.counts = Counter()
        self.events = []

    @staticmethod
    def key(gate, request):
        state = gate.scheduler._pathwait_state.requests.get(str(request.request_id))
        if state is None:
            raise RuntimeError('prefill risk lacks logical-call identity')
        return gate.program(request), state.func_call

    def remember_targets(self, gate, now):
        for rid, epoch in gate.speed.targets.items():
            request = gate.speed.current.get(rid)
            if request is None:
                continue
            key = self.key(gate, request)
            if key not in self.rows:
                self.rows[key] = dict(request=request, epoch=epoch, paused=False)
                self.record('mark', key, request, now)

    def record(self, action, key, request, now):
        if not self.diagnostics_enabled:
            return
        self.counts[action] += 1
        self.events.append(dict(action=action, time_s=now, program=key[0],
            func_call=key[1], request_id=str(request.request_id), epoch=int(request.num_preemptions)))

    def arrival(self, gate, request):
        key = self.key(gate, request)
        if key in self.rows:
            self.rows[key].update(request=request, epoch=int(request.num_preemptions), paused=True)
            self.record('retry_rebound', key, request, float(gate.clock()))

    def paused_programs(self):
        return {key[0] for key, row in self.rows.items() if row['paused'] and row['request'] is not None}

    def pause(self, gate, request, now):
        key = self.key(gate, request)
        row = self.rows.get(key)
        if row is None or row['request'] is not request:
            return
        if not row['paused']:
            row.update(paused=True, epoch=int(request.num_preemptions))
            self.record('paused_alarm_cleared', key, request, now)
        # A previously dispatched batch may return later. Epoch matching in
        # completed() excludes that stale attempt from progress/alarm updates.
        gate.speed.terminal(str(request.request_id), now)
        gate.return_predictor.last_time = None

    def reconcile(self, gate, now):
        for key, row in list(self.rows.items()):
            request = row['request']
            if request is None:
                continue
            rid = str(request.request_id)
            known = gate.speed.confirmed.get(rid)
            if (known is not None and known[0] is request and
                    known[1] == int(request.num_preemptions) and
                    known[2] >= int(request.num_prompt_tokens)):
                self.record('prefill_complete', key, request, now)
                self.rows.pop(key)
                gate.return_predictor.last_time = None
                continue
            status = getattr(request.status, 'name', '')
            if status.startswith('FINISHED'):
                if status in _COMPLETED:
                    self.record('completed_call', key, request, now)
                    self.rows.pop(key)
                else:
                    self.pause(gate, request, now)
                    row['request'] = None
            elif status in {'WAITING', 'PREEMPTED'}:
                self.pause(gate, request, now)

    def resume_dispatched(self, gate, output, now):
        resumed = []
        for key, row in self.rows.items():
            request = row['request']
            if not row['paused'] or request is None:
                continue
            rid = str(request.request_id)
            count = int(output.scheduled_tokens.get(rid, 0))
            if count <= 0:
                continue
            row.update(paused=False, epoch=int(request.num_preemptions))
            # Arm before the model batch is dispatched, including its final
            # prefill chunk. Completed feedback will retire this target.
            gate.speed.current[rid] = request
            gate.speed.targets[rid] = int(request.num_preemptions)
            gate.speed.active = True
            gate.speed.terminal_at = None
            self.record('resumed_alarm_rearmed', key, request, now)
            resumed.append(rid)
        if resumed:
            gate.return_predictor.last_time = None
        return resumed

    def forget(self, gate, request_id, now):
        for key, row in list(self.rows.items()):
            request = row['request']
            if request is not None and str(request.request_id) == str(request_id):
                status = getattr(request.status, 'name', '')
                if status in _COMPLETED:
                    self.record('completed_call', key, request, now)
                    self.rows.pop(key)
                else:
                    row.update(request=None, paused=True)

    def terminal_program(self, program):
        for key in [key for key in self.rows if key[0] == program]:
            self.rows.pop(key)

    def snapshot(self):
        return dict(counters=dict(self.counts), marked_calls=[dict(program=k[0],
            func_call=k[1], paused=r['paused'], epoch=r['epoch'],
            request_id=None if r['request'] is None else str(r['request'].request_id))
            for k, r in self.rows.items()], events=list(self.events))
