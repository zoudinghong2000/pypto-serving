# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Immutable native dispatch facts and confirmed completion facts for policy feedback."""
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping


@dataclass(frozen=True, eq=False)
class Dispatch:
    scheduled_tokens: Mapping[str, int]
    computed_before: Mapping[str, int]
    replay: frozenset[str] = field(default_factory=frozenset)
    epochs: Mapping[str, int] = field(default_factory=dict)
    restored_tokens: int = 0
    cached_outputs: int = 0

    def __post_init__(self):
        object.__setattr__(self, 'scheduled_tokens', MappingProxyType(dict(self.scheduled_tokens)))
        object.__setattr__(self, 'computed_before', MappingProxyType(dict(self.computed_before)))
        object.__setattr__(self, 'replay', frozenset(self.replay))
        object.__setattr__(self, 'epochs', MappingProxyType(dict(self.epochs)))


@dataclass(frozen=True)
class Completion:
    accepted_tokens: Mapping[str, tuple[int, ...]] = field(default_factory=dict)
    finished: frozenset[str] = field(default_factory=frozenset)
    valid: bool = True
    committed: Mapping[str, int] | None = None

    def __post_init__(self):
        object.__setattr__(self, 'accepted_tokens', MappingProxyType(
            {rid: tuple(tokens) for rid, tokens in self.accepted_tokens.items()}))
        object.__setattr__(self, 'finished', frozenset(self.finished))
        if self.committed is not None:
            object.__setattr__(self, 'committed', MappingProxyType(dict(self.committed)))

    @classmethod
    def from_outputs(cls, outputs):
        accepted, finished = {}, set()
        for row in outputs:
            tokens = accepted.setdefault(row.request_id, [])
            if row.new_token_id is not None:
                tokens.append(row.new_token_id)
            if row.finished:
                finished.add(row.request_id)
        return cls(accepted, frozenset(finished))
