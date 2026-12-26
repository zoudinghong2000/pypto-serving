# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# PACE-derived policy; original source hashes are recorded in NATIVE_POLICY_IMPORT.json.
"""Native waiting views, started-request protection and queue reconciliation.

Queue views hide never-started requests without removing/reinserting their
underlying queue entries. This preserves priority keys, order, request identity,
and cancellation handling. RUNNING is never wrapped. Local-replay requests
are protected when they live in the native policy waiting queue.
"""
from __future__ import annotations
from typing import Any, Callable

class _GateQueueView:

    def __init__(self, inner: Any, gate: 'WaitingPoolGate') -> None:
        self._gate_inner = inner
        self._gate_owner = gate

    def __getattr__(self, name: str) -> Any:
        return getattr(self._gate_inner, name)

    def __iter__(self):
        visible = [request for request in self._gate_inner if self._gate_owner.eligible(request)]
        yield from visible


    def __len__(self) -> int:
        return sum(1 for _ in self)

    def __bool__(self) -> bool:
        return next(iter(self), None) is not None


    def add_request(self, request: Any) -> None:
        self._gate_inner.add_request(request)


    def remove_request(self, request: Any) -> None:
        self._gate_inner.remove_request(request)


    def refresh_priorities(self, priorities: Any) -> None:
        self._gate_inner.refresh_priorities(priorities)

class WaitingPoolGate:
    SCHEMA = 'pace-native-waiting-view-v1'
    QUEUES = ('waiting',)

    def __init__(self, scheduler: Any, emit: Callable[..., None]) -> None:
        self.scheduler = scheduler
        self.emit = emit
        self.started: set[str] = set()
        self.epoch = 0
        self.views: dict[str, _GateQueueView] = {}
        queues = {name: getattr(scheduler, name) for name in self.QUEUES if getattr(scheduler, name, None) is not None}
        for (name, queue) in queues.items():
            view = _GateQueueView(queue, self)
            self.views[name] = view
            setattr(scheduler, name, view)
        self.before_schedule()

    def _protected(self, request: Any) -> bool:
        request_id = str(request.request_id)
        status = getattr(request, 'status', None)
        status_name = getattr(status, 'name', str(status).rsplit('.', 1)[-1])
        protected = request_id in self.started or status_name in {'RUNNING', 'PREEMPTED'} or int(getattr(request, 'num_preemptions', 0)) > 0 or (int(getattr(request, 'num_computed_tokens', 0)) > 0) or (int(getattr(request, 'num_output_tokens', 0)) > 0) or (int(getattr(request, 'num_output_placeholders', 0)) > 0)
        if protected:
            self.started.add(request_id)
        return protected


    def before_schedule(self):
        reconcile = getattr(self, '_gate_reconcile_before_schedule', None)
        if callable(reconcile) and reconcile():
            return []
        waiting = []
        for request in getattr(self.scheduler, 'running', ()):
            self.started.add(str(request.request_id))
        for view in self.views.values():
            storage_iter = getattr(view, '_gate_storage_iter', None)
            requests = storage_iter() if callable(storage_iter) else view._gate_inner
            for request in requests:
                waiting.append(request)
                self._protected(request)
        return waiting


    def forget(self, request_id: str) -> None:
        self.started.discard(request_id)

    def snapshot(self) -> dict[str, Any]:
        isolated: dict[str, str] = {}
        eligible_waiting = 0
        for view in self.views.values():
            for request in view._gate_inner:
                if self.eligible(request):
                    eligible_waiting += 1
                else:
                    request_id = str(request.request_id)
                    isolated[request_id] = str(getattr(request, 'job_id', None) or request_id)
        return dict(schema=self.SCHEMA, epoch=self.epoch, eligible_waiting_count=eligible_waiting,
            isolated_request_count=len(isolated), isolated_request_ids=sorted(isolated),
            isolated_program_ids=sorted(set(isolated.values())), running_count=len(self.scheduler.running),
            owned_request_count=len(self.scheduler.requests))
