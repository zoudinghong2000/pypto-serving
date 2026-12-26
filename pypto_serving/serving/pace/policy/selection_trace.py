# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# PACE-derived policy; original source hashes are recorded in NATIVE_POLICY_IMPORT.json.
"""Opt-in in-memory membership deltas, exported outside the measured replay.

No queue keys, selection decisions, protection rules or allocation are changed.
"""
from collections import deque
import time


class SelectionTraceMixin:
    def __init__(self, *args, **kwargs):
        scheduler = args[0]
        self._selection_trace_enabled = scheduler.pace_config.diagnostics and scheduler.pace_config.selection_trace
        self._selection_trace_events = deque(maxlen=262144)
        self._selection_trace_seq = 0
        self._selection_trace_cpu_ns = 0
        super().__init__(*args, **kwargs)

    def _selection_trace_record(self, added, removed, reason):
        if not added and not removed:
            return
        self._selection_trace_seq += 1
        self._selection_trace_events.append({
            'sequence': self._selection_trace_seq,
            'monotonic_s': float(self.clock()),
            'wall_time_s': time.time(),
            'reason': reason,
            'added': sorted(added), 'removed': sorted(removed),
            'selected_count': len(self.selected),
            'denominator': self._denominator(),
        })

    def _apply_selection_delta(self, added, removed, reason):
        if not self._selection_trace_enabled:
            return super()._apply_selection_delta(added, removed, reason)
        begin = time.perf_counter_ns()
        added, removed = set(added), set(removed)
        actual_added = added - self.selected
        actual_removed = removed & self.selected
        self._selection_trace_cpu_ns += time.perf_counter_ns() - begin
        result = super()._apply_selection_delta(added, removed, reason)
        begin = time.perf_counter_ns()
        self._selection_trace_record(actual_added, actual_removed, reason)
        self._selection_trace_cpu_ns += time.perf_counter_ns() - begin
        return result

    def on_lifecycle(self, event):
        # The native terminal handler removes selected membership directly;
        # capture it too, without routing it through a different policy path.
        program = str(event['program_id'])
        selected_terminal = (self._selection_trace_enabled
                             and event['operation'] == 'program_terminal'
                             and program in self.selected)
        result = super().on_lifecycle(event)
        if selected_terminal:
            begin = time.perf_counter_ns()
            self._selection_trace_record((), (program,), 'program_terminal')
            self._selection_trace_cpu_ns += time.perf_counter_ns() - begin
        return result

    def selection_trace_summary(self):
        return {'enabled': self._selection_trace_enabled,
                'last_sequence': self._selection_trace_seq,
                'retained_events': len(self._selection_trace_events),
                'capacity': self._selection_trace_events.maxlen,
                'overwritten_events': self._selection_trace_seq - len(self._selection_trace_events),
                'capture_timed_ns': self._selection_trace_cpu_ns,
                'timing_note': 'Capture sections only; excludes policy calls and export serialization.'}

    def selection_trace_export(self, after_sequence=0):
        after_sequence = int(after_sequence)
        if after_sequence < 0 or after_sequence > self._selection_trace_seq:
            raise ValueError('invalid selection trace cursor')
        first = (self._selection_trace_events[0]['sequence']
                 if self._selection_trace_events else self._selection_trace_seq+1)
        return {'schema': 'aps-selected-delta-trace-v1',
                **self.selection_trace_summary(),
                'after_sequence': after_sequence,
                'missing_requested_events': max(0, first-after_sequence-1),
                'events': [dict(e) for e in self._selection_trace_events if e['sequence'] > after_sequence],
                'selected_program_ids': sorted(self.selected)}

    def snapshot(self):
        result = super().snapshot()
        result['selection_trace'] = self.selection_trace_summary()
        return result
