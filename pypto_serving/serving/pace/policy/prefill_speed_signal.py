# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# PACE-derived policy; original source hashes are recorded in NATIVE_POLICY_IMPORT.json.
"""Past-only, matched-feedback detection of sustained prefill interference.

No cache lookups, worker synchronization, RPC or scanning the waiting queue.
Reservations made at schedule time are never treated as completed prefill.
"""
from collections import deque
from dataclasses import dataclass
import math
from .context_model import ContextPrefillModel


@dataclass(frozen=True)
class PrefillSpeedConfig:
    enabled: bool = False
    window_s: float = 5.
    entry_speed: float = 2.
    minimum_remaining_s: float = 30.
    post_terminal_s: float = 0.
    context_aware_eta: bool = False
    entry_confirmation_s: float = 0.

    def __post_init__(self):
        if not all(math.isfinite(v) and v > 0 for v in (
                self.window_s, self.entry_speed, self.minimum_remaining_s)) or self.post_terminal_s != 0 or not math.isfinite(self.entry_confirmation_s) or self.entry_confirmation_s < 0:
            raise ValueError('invalid prefill-speed configuration')


class PrefillSpeedSignal:
    def __init__(self, config, *, scheduler=None):
        self.config = config
        self.scheduler = scheduler
        self.reset()

    def reset(self):
        self.active = False
        self.qualified_since = None
        self.context_model = ContextPrefillModel()
        self.pending = {}
        self.partial = {}
        self.confirmed = {}
        self.current = {}
        self.targets = {}
        self.terminal_at = None
        self.points = deque()
        self.first_time = self.previous_time = None
        self.totals = [0., 0., 0., 0.]
        self.last = {}
        self.dispatches = self.completed_steps = 0

    def dispatched(self, output, requests):
        if not self.config.enabled:
            return
        work = []
        for rid, count in output.scheduled_tokens.items():
            n = int(count)
            if n <= 0:
                continue
            r = requests[rid]
            start = int(output.computed_before[rid])
            end = start + n
            prompt = int(r.num_prompt_tokens)
            outputs = int(r.num_output_tokens)
            if start < 0:
                raise ValueError('negative native dispatch position')
            if rid in output.replay:
                # A3 can rebuild its window and advance a partial prompt in
                # one dispatch. Keep the physical end for confirmation, but
                # credit only the suffix beyond the last committed position.
                start = max(start, int(r.replay_target))
                if start >= min(end, prompt):
                    continue
            # After preemption, replaying old generated context is not a
            # normal incremental decode dispatch. First-prefill output is
            # excluded too. Current profiles have no speculative decoding.
            decode = start >= max(prompt, prompt + outputs - 1)
            epoch = int(r.num_preemptions)
            self.current[str(rid)] = r
            known = self.confirmed.get(str(rid))
            if known is not None and known[0] is not r:
                self.terminal(rid, self.previous_time or 0.)
                self.confirmed.pop(str(rid), None)
            work.append((str(rid), r, epoch, start, end, prompt, decode))
        # A homogeneous prefill turn delays ready decoders even though it
        # dispatches no decode rows. Snapshot only the running set, never the
        # wait queue. Do not infer past interference from new arrivals.
        blocked = ()
        snapshot = getattr(self.scheduler, 'blocked_decoders', None)
        if snapshot and output.scheduled_tokens and not any(row[-1] for row in work):
            blocked = snapshot(output.scheduled_tokens)
        if work or blocked:
            key = id(output)
            if key in self.pending:
                raise RuntimeError('duplicate speed dispatch identity')
            self.pending[key] = (output, work, blocked)
            self.dispatches += 1

    def terminal(self, rid, now):
        rid = str(rid)
        self.partial.pop(rid, None)
        self.targets.pop(rid, None)
        if self.active and not self.targets and self.terminal_at is None:
            self.terminal_at = now

        if not self.targets:
            self.active = False

    def reconcile(self, now):
        # No wait for asynchronous feedback: epochs reject stale completions.
        for rid in set(self.targets) | set(self.partial):
            r = self.current.get(rid)
            epoch = self.targets.get(rid, self.partial.get(rid, {}).get('epoch'))
            if (r is None or int(r.num_preemptions) != epoch or
                    getattr(r.status, 'name', '') != 'RUNNING'):
                self.terminal(rid, now)

    def _window(self, now):
        boundary = now - self.config.window_s
        while self.points and self.points[0][1] <= boundary:
            _, _, values = self.points.popleft()
            for i, value in enumerate(values):
                self.totals[i] -= value
        values = list(self.totals)
        if self.points:
            begin, end, row = self.points[0]
            if begin < boundary < end:
                fraction = (boundary - begin) / (end - begin)
                values = [a - fraction*b for a, b in zip(values, row)]
        tokens, decode_exposure, full_exposure, prefill = values
        complete = self.first_time is not None and now - self.first_time >= self.config.window_s
        return dict(complete_window=complete,
            speed_decode=tokens/decode_exposure if complete and decode_exposure > 0 else None,
            speed_full=tokens/full_exposure if complete and full_exposure > 0 else None,
            decode_tokens=tokens, decode_request_seconds=decode_exposure,
            full_request_seconds=full_exposure,
            prefill_tokens_per_s=prefill/self.config.window_s if complete else None)

    def completed(self, output, engine_outputs, now, *, valid=True, restored=0):
        if not self.config.enabled:
            return dict(active=False, enabled=False)
        entry = self.pending.pop(id(output), None)
        if entry is None:
            if output.scheduled_tokens.keys() - output.replay:
                raise RuntimeError('unmatched speed completion')
            work, blocked = [], ()
        else:
            dispatched, work, blocked = entry
            if dispatched is not output:
                raise RuntimeError('reused speed dispatch identity')
            self.completed_steps += 1
        if self.previous_time is not None and now < self.previous_time:
            raise ValueError('speed clock moved backwards')
        begin = now if self.previous_time is None else self.previous_time
        if self.first_time is None:
            self.first_time = now
        self.previous_time = now
        outputs = {str(rid): len(tokens) for rid, tokens in engine_outputs.accepted_tokens.items()}
        decode_batch = decode_tokens = prefill = 0
        confirmed_work = []
        for rid, request, epoch, start, end, prompt, decode in work:
            if engine_outputs.committed is not None:
                if rid not in engine_outputs.committed:
                    continue
                end = engine_outputs.committed[rid]
            confirmed_work.append((rid, request, epoch, start, end, prompt, decode))
            current = (self.current.get(rid) is request and int(request.num_preemptions) == epoch)
            if decode:
                decode_batch += 1
                decode_tokens += outputs.get(rid, 0) if valid else 0
            if not valid or not current:
                continue
            advanced = min(end, prompt) - min(start, prompt)
            prefill += advanced
            finished = getattr(getattr(request, 'status', None), 'name', '').startswith('FINISHED')
            if finished:
                self.confirmed.pop(rid, None)
                self.terminal(rid, now)
                continue
            known = self.confirmed.get(rid)
            if known is not None and known[0] is not request:
                continue
            confirmed_end = max(end, known[2] if known is not None and known[1] == epoch else 0)
            self.confirmed[rid] = (request, epoch, confirmed_end)
            if confirmed_end >= prompt:
                self.terminal(rid, now)
            elif advanced > 0:
                self.partial[rid] = dict(epoch=epoch, remaining=prompt-confirmed_end, position=confirmed_end, prompt=prompt, last_progress_s=now)
        dt = now - begin
        if self.config.context_aware_eta:
            self.context_model.observe(confirmed_work, dt, valid=valid, restored=restored)
        # Drop cancellations, stale attempts and first-token placeholders.
        delayed = sum(1 for r, epoch in blocked if r.num_preemptions == epoch
                      and not r.is_finished() and r.num_output_tokens > 0
                      and getattr(r.status, 'name', '') == 'RUNNING')
        exposed = decode_batch + delayed
        values = [float(decode_tokens), exposed*dt,
                  (len(confirmed_work)+delayed)*dt if exposed else 0., float(prefill)]
        if valid:
            self.points.append((begin, now, values))
            for i, v in enumerate(values):
                self.totals[i] += v
        else:
            # A failed feedback interval cannot certify either slowdown or
            # health. Start a fresh measurement window without clearing alarms.
            self.points.clear()
            self.totals = [0., 0., 0., 0.]
            self.first_time = now
        self.reconcile(now)
        window = self._window(now)
        recent = {rid: p for rid, p in self.partial.items()
                  if p['last_progress_s'] > now-self.config.window_s}
        remaining = sum(p['remaining'] for p in recent.values())
        rate = window['prefill_tokens_per_s']
        eta = remaining/rate if rate is not None and rate > 0 else None
        context_prediction = None
        if self.config.context_aware_eta and self.context_model.available and recent:
            if getattr(self.scheduler, 'decoupled_decode_budget', False):
                chunk = max(1, int(self.scheduler.prefill_token_budget))
            else:
                chunk = max(1, sum(end-start for _, _, _, start, end, _, _ in work)-decode_batch)
            predictions = [self.context_model.predict(p['position'], p['remaining'],
                chunk, self.config.entry_speed) for p in recent.values()]
            context_prediction = dict(total_s=sum(p['total_s'] for p in predictions),
                slow_s=sum(p['slow_s'] for p in predictions),
                token_seconds=self.context_model.token_s,
                attention_pair_seconds=self.context_model.pair_s,
                samples=len(self.context_model.samples))
            eta = context_prediction['total_s']
        qualifies = (valid and recent and window['speed_decode'] is not None
                     and window['speed_decode'] < self.config.entry_speed
                     and eta is not None and eta >= self.config.minimum_remaining_s)
        if qualifies:
            if self.qualified_since is None:
                self.qualified_since = now
        else:
            self.qualified_since = None
        before = self.active
        if qualifies and now-self.qualified_since >= self.config.entry_confirmation_s:
            # Track actual requests/attempts, including multiple partial
            # prefills. New anomalies are evaluated before clearing an alarm.
            self.targets.update({rid: p['epoch'] for rid, p in recent.items()})
            self.active = True
            self.terminal_at = None
        if (self.active and not self.targets and self.terminal_at is not None
                and now-self.terminal_at >= self.config.post_terminal_s):
            self.active = False
            self.terminal_at = None
        self.last = dict(time_s=now, active_before=before, active=self.active,
            action='enable' if self.active and not before else 'disable' if before and not self.active else 'hold',
            remaining_prefill_tokens=remaining, predicted_remaining_s=eta,
            context_prediction=context_prediction, qualifies=bool(qualifies),
            qualified_since_s=self.qualified_since, tracked_requests=dict(self.targets), post_terminal_since_s=self.terminal_at,
            **window)
        return dict(self.last)
