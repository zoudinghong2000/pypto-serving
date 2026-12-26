# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Expose the PACE benchmark controls on the single scheduler event loop."""

import hmac
import os

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from ..engine.async_engine import OutputParserError, SchedulingTimeout
from .adapter import PaceQueueFull
from .bridge import ProgramCall


class RootRoom(BaseModel):
    programs: list[str]
    interval_s: float


class Run(BaseModel):
    run_id: str = Field(max_length=1024, pattern=r"^[^:]*$")


class Program(Run):
    program_id: str = Field(min_length=1, max_length=1024)


def authorize(request: Request):
    token = os.environ.get("BENCH_ENGINE_TOKEN")
    supplied = request.headers.get("Authorization", "")
    if not token or not hmac.compare_digest(supplied.encode(), f"Bearer {token}".encode()):
        raise HTTPException(401, "Invalid experiment credentials")


def generation_error(exc):
    """Share error categories between HTTP responses and open event streams."""
    if isinstance(exc, PaceQueueFull):
        code, kind = 429, "rate_limit_error"
    elif isinstance(exc, SchedulingTimeout):
        code, kind = 504, "timeout_error"
    elif isinstance(exc, OutputParserError):
        code, kind = 400, "invalid_model_output"
    else:
        code, kind = 400, "invalid_request_error"
    return {"error": {"message": str(exc), "type": kind, "code": code}}


def register(app, engine):
    @app.exception_handler(PaceQueueFull)
    @app.exception_handler(SchedulingTimeout)
    async def rejected(request, exc):
        from fastapi.responses import JSONResponse
        body = generation_error(exc)
        return JSONResponse(body, status_code=body["error"]["code"])

    router = APIRouter(prefix="/internal/benchmark", dependencies=[Depends(authorize)])

    @router.get("/pace")
    async def diagnostics():
        return engine.scheduler.diagnostics()

    @router.post("/root-room")
    async def configure(body: RootRoom):
        engine.scheduler.configure_root_room(body.programs, body.interval_s)
        return {"configured": True, **body.model_dump()}

    @router.post("/program-terminal")
    async def terminal(body: Program):
        try:
            engine.scheduler.program_terminal(body.run_id, body.program_id)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        # There is no program-private host snapshot. Shared DDR pages follow native LRU.
        return {"released": True, "cpu_pages": 0, "stored": 0, "loaded": 0}

    @router.post("/abort-run")
    async def abort(body: Run):
        cancelled = await engine.scheduler.abort_run(body.run_id, engine.abort_request)
        return {"released": True, "aborted": cancelled}

    app.include_router(router)


def parse_call(engine, rid, body, http_request):
    namespace = http_request.headers.get("x-pypto-cache-namespace", "default") if http_request else "default"
    if body is None or not any(value is not None for value in (
            body.job_id, body.this_func_call, body.parent_func_calls, body.last_func_call,
            body.is_last_step, body.cache_salt)):
        call = ProgramCall.ordinary(rid, namespace)
        engine.scheduler.validate_call(call)
        return call
    call = ProgramCall.parse(body.job_id, body.this_func_call, body.parent_func_calls, body.cache_salt,
                             last_call=body.last_func_call, is_last_step=body.is_last_step,
                             namespace=namespace)
    # Repeat in add_request after asynchronous tokenization to close the admission race.
    engine.scheduler.validate_call(call)
    return call


def render_metrics(snapshot):
    lines = []
    for name, value in snapshot.items():
        if isinstance(value, (float, int)):
            lines.append(f"pypto_pace_{name} {int(value) if isinstance(value, bool) else value}")
    for name, value in sorted(snapshot.get("counters", {}).items()):
        metric = name.replace(":", "_")
        if metric.isascii() and metric.replace("_", "").isalnum():
            lines.append(f"pypto_pace_{metric}_total {value}")
    for name, value in snapshot.get("ddr", {}).items():
        lines.append(f"pypto_pace_ddr_{name}_total {value}")
    for dp, free in enumerate(snapshot.get("free_by_partition", [])):
        for group, count in free.items():
            lines.append(f'pypto_pace_free_pages{{partition="{dp}",group="{group}"}} {count}')
    return "\n".join(lines) + "\n"
