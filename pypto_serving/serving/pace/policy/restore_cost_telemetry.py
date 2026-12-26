# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Credit synchronous CPU coverage only when its owning TP4 dispatch returns."""


class RestoreCostTelemetry:
    def __init__(self):
        self.pending = {}
        self.uncertain_steps = 0

    def dispatched(self, dispatch):
        key = id(dispatch)
        if key in self.pending:
            raise RuntimeError('scheduler output dispatched twice')
        self.pending[key] = dispatch

    def completed(self, dispatch, completion):
        key = id(dispatch)
        if key not in self.pending:
            raise RuntimeError('completion without dispatched scheduler output')
        if self.pending.pop(key) is not dispatch:
            raise RuntimeError('scheduler completion identity mismatch')
        self.uncertain_steps += int(not completion.valid)
        generated = sum(len(tokens) for tokens in completion.accepted_tokens.values())
        return dispatch.restored_tokens, generated + dispatch.cached_outputs, completion.valid

    def drained(self):
        return not self.pending
