import asyncio
from dataclasses import dataclass
from heapq import heapify, heappop, heappush
import json

import httpx
from httpx_sse import aconnect_sse

from .trace import Step


@dataclass
class Runner:
    id: str
    steps: list[Step]
    index: int = 0

    @property
    def step(self):
        return self.steps[self.index]


async def emit(client, url, step, clock):
    started = clock()
    first = final = None
    done = False
    async with aconnect_sse(client, "POST", url, content=step.body,
                            headers={"Content-Type": "application/json"}) as source:
        source.response.raise_for_status()
        async for event in source.aiter_sse():
            if event.data == "[DONE]":
                done = True
                break
            if first is None:
                first = clock()
            final = event.data
    finished = clock()
    if not done or final is None:
        raise ValueError("服务端未返回完整 SSE 回复")
    result = json.loads(final)
    usage = result["usage"]
    if result["choices"][0]["finish_reason"] != "length" or usage["completion_tokens"] != step.output_tokens:
        raise ValueError(f"回放输出长度不匹配，预期 {step.output_tokens}，收到 {result}")
    return started, first, finished, result["id"], usage


async def replay_traces(traces, base_url, concurrency, duration_s=None):
    runners = {key: Runner(key, steps) for key, steps in traces.items()}
    clock = asyncio.get_running_loop().time
    url = base_url.rstrip("/") + "/v1/completions"
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(timeout=None, limits=limits) as client:
        start = clock()
        deadline = start + duration_s if duration_s is not None else float("inf")
        ready = [(start, key) for key in runners]
        heapify(ready)
        pending, running, measurements = [], {}, []
        completed, started, peak = 0, 0, 0
        try:
            while (ready or pending or running) and clock() < deadline:
                now = clock()
                while pending and pending[0][0] <= now:
                    when, key = heappop(pending)
                    runner = runners[key]
                    if runner.index == len(runner.steps):
                        completed += 1
                        del runners[key]
                    else:
                        heappush(ready, (when, key))
                while ready and len(running) < concurrency and clock() < deadline:
                    ready_at, key = heappop(ready)
                    runner = runners[key]
                    task = asyncio.create_task(emit(client, url, runner.step, clock))
                    running[task] = runner, ready_at
                    started += 1
                peak = max(peak, len(running))
                wake = min(pending[0][0], deadline) if pending else deadline
                timeout = None if wake == float("inf") else max(0, wake - clock())
                if not running:
                    if pending:
                        await asyncio.sleep(timeout)
                    continue
                done, _ = await asyncio.wait(running, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    runner, ready_at = running.pop(task)
                    sent, first, finish, uid, usage = task.result()
                    if finish > deadline:
                        continue
                    measurements.append({"trace_id": runner.id, "step": runner.index, "request_id": uid,
                                         "ready_s": ready_at - start, "sent_s": sent - start,
                                         "finished_s": finish - start, "ttft_s": first - sent, **usage})
                    wait = runner.step.tool_wait_s
                    runner.index += 1
                    if wait:
                        heappush(pending, (finish + wait, runner.id))
                    elif runner.index == len(runner.steps):
                        completed += 1
                        del runners[runner.id]
                    else:
                        heappush(ready, (finish, runner.id))
        finally:
            for task in running:
                task.cancel()
            await asyncio.gather(*running, return_exceptions=True)
        elapsed = clock() - start
    measurements.sort(key=lambda item: (item["sent_s"], item["trace_id"]))
    tokens = sum(item["completion_tokens"] for item in measurements)
    return {"traces": len(traces), "completed_traces": completed,
            "started_requests": started, "requests": len(measurements),
            "elapsed_s": elapsed, "peak_running": peak, "output_tokens": tokens,
            "output_tokens_per_second": tokens / elapsed, "measurements": measurements}
