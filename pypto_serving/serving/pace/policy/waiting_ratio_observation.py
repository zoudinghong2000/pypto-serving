# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# PACE-derived policy; original source hashes are recorded in NATIVE_POLICY_IMPORT.json.
"""Compact per-decision observations; no per-step serialization or file I/O."""
import time
from .running_kv_observation import RunningKVTrace


class RoundTrace:
    SCHEMA = 'aps-waiting-ratio-round-trace-v1'
    # Per-row flags; root/descendant identity lives in the request dictionary.
    QUEUED, PRESSURE, SELECTED, STARTED = 1, 2, 4, 8
    FORCED, RUNNING, PREEMPTED, REMOTE_KV = 16, 32, 64, 128

    def __init__(self, enabled=True, *, running_kv=False):
        self.enabled = enabled
        self.running_kv = RunningKVTrace(enabled=enabled and running_kv)
        self.rounds = []
        self.request_index = {}
        self.requests = []
        self.cpu_ns = 0
        self.wall_ns = 0
        self.max_capture_wall_ns = 0
        self.missing_path_state_count = 0
        self.pending = None

    def before(self, gate, now):
        if not self.enabled:
            return
        cpu = time.process_time_ns()
        wall = time.perf_counter_ns()
        self.running_kv.capture(gate, len(self.rounds) + 1, now, "before_policy")
        scheduler = gate.scheduler
        state = scheduler._pathwait_state
        selected = gate.selected
        rows = []
        for raw_id, request in scheduler.requests.items():
            rid = str(raw_id)
            status = getattr(request.status, 'name', str(request.status))
            if status.startswith('FINISHED'):
                continue
            path = state.requests.get(rid)
            if path is None:
                self.missing_path_state_count += 1
                continue
            index = self.request_index.get(rid)
            if index is None:
                index = len(self.requests)
                self.request_index[rid] = index
                self.requests.append((rid, path.program_id, path.func_call,
                                      path.is_root, path.arrival_time,
                                      state.program_arrival[path.program_id]))
            flags = (
                (self.QUEUED if gate._locations.get(rid) else 0)
                | (self.PRESSURE if gate._cached_pressure.get(rid, False) else 0)
                | (self.SELECTED if path.program_id in selected else 0)
                | (self.STARTED if path.ever_started else 0)
                | (self.FORCED if state.forced_kind(rid, now) is not None else 0)
                | (self.RUNNING if status == 'RUNNING' else 0)
                | (self.PREEMPTED if status == 'PREEMPTED' else 0)
                | (self.REMOTE_KV if status == 'WAITING_FOR_REMOTE_KVS' else 0)
            )
            rows.append((index, float(state.waiting_ratio(rid, now)), flags))
        self.pending = (len(self.rounds) + 1, float(now), rows)
        duration = time.perf_counter_ns() - wall
        self.cpu_ns += time.process_time_ns() - cpu
        self.wall_ns += duration
        self.max_capture_wall_ns = max(self.max_capture_wall_ns, duration)

    def after(self, gate):
        if not self.enabled:
            return
        cpu = time.process_time_ns()
        wall = time.perf_counter_ns()
        sequence, now, rows = self.pending
        decision = gate._last_ratio_decision
        if decision['time_s'] != now:
            raise RuntimeError('Observation and decision timestamps differ')
        # The policy already computed these values; copy scalar diagnostics.
        self.rounds.append((sequence, now, rows, (
            decision['visible_forced_before'], decision['visible_waiting_before'],
            decision['denominator'], decision['visible_forced_after'],
            decision['visible_waiting_after'], decision['action'])))
        self.pending = None
        duration = time.perf_counter_ns() - wall
        self.cpu_ns += time.process_time_ns() - cpu
        self.wall_ns += duration
        self.max_capture_wall_ns = max(self.max_capture_wall_ns, duration)

    def status(self):
        return {'schema': self.SCHEMA, 'enabled': self.enabled,
                'last_sequence': len(self.rounds), 'retained_rounds': len(self.rounds),
                'observed_request_count': len(self.requests),
                'overwritten_rounds': 0,
                'missing_path_state_count': self.missing_path_state_count,
                'capture_cpu_ns': self.cpu_ns, 'capture_wall_ns': self.wall_ns,
                'max_capture_section_wall_ns': self.max_capture_wall_ns,
                'timing_note': 'Capture sections only; policy execution/export excluded.'}

    def export(self, after_sequence=0):
        cursor = int(after_sequence)
        if not 0 <= cursor <= len(self.rounds):
            raise ValueError('Invalid round trace cursor')
        return {**self.status(), 'after_sequence': cursor,
                'request_fields': ['request_id', 'program_id', 'func_call', 'is_root',
                                   'request_arrival_s', 'program_arrival_s'],
                'round_fields': ['sequence', 'monotonic_s', 'rows', 'decision'],
                'row_fields': ['request_index', 'waiting_ratio', 'flags'],
                'decision_fields': ['forced_before', 'waiting_before', 'denominator',
                                    'forced_after', 'waiting_after', 'action'],
                'flags': {'queued': 1, 'pressure_waiting': 2, 'selected': 4,
                          'ever_started': 8, 'forced': 16, 'running': 32,
                          'preempted': 64},
                'requests': self.requests, 'rounds': self.rounds[cursor:]}
