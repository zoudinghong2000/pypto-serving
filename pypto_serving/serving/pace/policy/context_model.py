# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# PACE-derived policy; original source hashes are recorded in NATIVE_POLICY_IMPORT.json.
"""Bounded, past-only prefill cost model, with constant-time tail integration."""
from collections import deque
import math


class ContextPrefillModel:
    def __init__(self, capacity=128, minimum=4):
        self.samples = deque(maxlen=capacity)
        self.minimum = minimum
        self.token_s = self.pair_s = None

    def observe(self, work, dt, *, valid=True, restored=0):
        if not valid or restored or dt is None or not math.isfinite(dt) or dt <= 0:
            return
        tokens = pairs = total = 0
        for _, request, epoch, start, end, prompt, _ in work:
            if int(request.num_preemptions) != epoch:
                return
            total += end-start
            n = max(0, min(end, prompt)-min(start, prompt))
            tokens += n
            pairs += n*(start+(n+1)/2.)
        if tokens < 256 or tokens < total/2 or pairs <= 0:
            return
        self.samples.append((pairs/tokens, dt/tokens))
        # Nonnegative two-parameter least squares: seconds = a*tokens+b*pairs.
        # Avoid a wall-clock estimator which assumes later contexts cost the same.
        if len(self.samples) < self.minimum:
            return
        n = len(self.samples)
        sx = sum(x for x, _ in self.samples)
        sy = sum(y for _, y in self.samples)
        sxx = sum(x*x for x, _ in self.samples)
        sxy = sum(x*y for x, y in self.samples)
        det = n*sxx-sx*sx
        b = max(0., (n*sxy-sx*sy)/det) if det > 1e-9*sxx else 0.
        a = (sy-b*sx)/n
        if a < 0:
            a, b = 0., sxy/sxx
        self.token_s, self.pair_s = a, b

    @property
    def available(self):
        return self.token_s is not None

    def predict(self, start, remaining, chunk, entry_speed=2.):
        if not self.available:
            return None
        start, remaining, chunk = int(start), max(0, int(remaining)), max(1, int(chunk))
        a, b = self.token_s, self.pair_s
        full, tail = divmod(remaining, chunk)
        end = start+full*chunk
        def cost(c, n):
            return a*n+b*n*(c+(n+1)/2.)
        total = a*remaining+b*remaining*(start+(remaining+1)/2.)
        cutoff = 1./entry_speed
        # Full chunk j is slow iff its predicted wall time exceeds cutoff.
        if b > 0:
            boundary = (cutoff/chunk-a)/b-(chunk+1)/2.
            first = max(0, min(full, math.floor((boundary-start)/chunk)+1))
        else:
            first = 0 if a*chunk > cutoff else full
        slow_n = (full-first)*chunk
        slow_start = start+first*chunk
        slow = a*slow_n+b*slow_n*(slow_start+(slow_n+1)/2.)
        if tail and cost(end, tail) > cutoff:
            slow += cost(end, tail)
        return dict(total_s=total, slow_s=slow, token_seconds=a,
                    attention_pair_seconds=b, samples=len(self.samples))
