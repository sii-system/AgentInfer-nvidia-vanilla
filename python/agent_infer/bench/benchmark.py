import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import random
import statistics
import time

import httpx
from httpx_sse import aconnect_sse
import yaml
from tokenizers import Tokenizer

from agent_infer.runtime.engine.trace_replay import TRACE_HEADER, load_trace


def percentile(values, q):
    ordered = sorted(values)
    if not ordered:
        return None
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q / 100
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def metric_summary(values):
    return {"mean": statistics.mean(values) if values else None,
            "median": statistics.median(values) if values else None,
            "p90": percentile(values, 90),
            "p99": percentile(values, 99),
            "min": min(values) if values else None,
            "max": max(values) if values else None}


def make_prompts(config):
    # 精确长度模式校验分词往返；共享前缀与随机尾分别按 token 预算生成。
    if "input_tokens" not in config:
        return [config["prompt"]] * config["requests"], {}
    tokenizer = Tokenizer.from_file(config["tokenizer"])
    count = config["input_tokens"]
    prefix_count = config.get("shared_prefix_tokens", 0)
    if not 0 <= prefix_count <= count:
        raise ValueError("shared_prefix_tokens 必须在 [0, input_tokens] 内")
    seed = config.get("seed", 0)
    unit = config["prompt"]
    unit_tokens = len(tokenizer.encode(unit, add_special_tokens=False).ids)
    prefix_text, prefix_ids = "", []
    if prefix_count:
        repeats = count // unit_tokens + 2
        source = unit * repeats
        ids = tokenizer.encode(source, add_special_tokens=False).ids
        while len(ids) < prefix_count:
            repeats *= 2
            source = unit * repeats
            ids = tokenizer.encode(source, add_special_tokens=False).ids
        prefix_ids = ids[:prefix_count]
        prefix_text = tokenizer.decode(prefix_ids, skip_special_tokens=False)
        assert tokenizer.encode(prefix_text, add_special_tokens=False).ids == prefix_ids
    prompts, heads, tails = [], set(), set()
    separators = ["\n\n", "\n\n\n", "\n", " "]
    for i in range(config["requests"]):
        rng = random.Random(seed * 1000003 + i)
        tag = f"Request {i:04d} sample {rng.randrange(1 << 32):08x} seed {seed}: "
        repeats = max(1, (count - prefix_count) // unit_tokens + 2)
        body = tag + (unit + " ") * repeats
        for separator in separators:
            text = prefix_text + separator + body if prefix_count else body
            ids = tokenizer.encode(text, add_special_tokens=False).ids
            if len(ids) >= count and (not prefix_count or ids[:prefix_count] == prefix_ids):
                break
        else:
            raise ValueError("无法生成保持共享前缀的定长 prompt")
        ids = ids[:count]
        prompt = tokenizer.decode(ids, skip_special_tokens=False)
        assert tokenizer.encode(prompt, add_special_tokens=False).ids == ids
        if prefix_count:
            assert ids[:prefix_count] == prefix_ids
            tail = tuple(ids[prefix_count:prefix_count + 16])
            assert tail not in tails, "随机尾出现重复"
            tails.add(tail)
        else:
            head = tuple(ids[:16])
            assert head not in heads, "prompt 前 16 token 出现重复"
            heads.add(head)
        prompts.append(prompt)
    digest = hashlib.sha256()
    for prompt in prompts:
        digest.update(prompt.encode())
        digest.update(b"\0")
    workload = {"seed": seed, "input_tokens": count,
                "shared_prefix_tokens": prefix_count,
                "unique_tails": len(tails), "prompt_sha256": digest.hexdigest()}
    return prompts, workload


async def benchmark(config):
    workload = {}
    if "trace_path" in config:
        rows = load_trace(config["trace_path"])
        replay = config.get("replay", True)
        requests = [(row.prompt, len(row.output_ids), {TRACE_HEADER: key} if replay else {})
                    for key, row in rows.items()][:config["requests"]]
        if len(requests) != config["requests"]:
            raise ValueError("trace replay 记录少于 requests")
    else:
        prompts, workload = make_prompts(config)
        requests = [(prompt, config["max_tokens"], {}) for prompt in prompts]
    semaphore = asyncio.Semaphore(config["concurrency"])
    measurements = []
    limits = httpx.Limits(max_connections=config["concurrency"],
                         max_keepalive_connections=config["concurrency"])
    async with httpx.AsyncClient(timeout=config.get("timeout_s", 600), limits=limits) as client:
        async def request(index):
            async with semaphore:
                # 单请求延迟从取得并发槽位计时，不含客户端等待 semaphore 的时间。
                start = time.perf_counter()
                first = None
                first_token, last_token = None, None
                intervals, previous = [], None
                prompt, max_tokens, headers = requests[index]
                payload = {"prompt": prompt, "max_tokens": max_tokens,
                           "temperature": config.get("temperature", 0),
                           "top_p": config.get("top_p", 1), "top_k": config.get("top_k", 0),
                           "ignore_eos": True, "stream": True}
                async with aconnect_sse(client, "POST", config["base_url"] + "/v1/completions",
                                        json=payload, headers=headers) as source:
                    source.response.raise_for_status()
                    async for event in source.aiter_sse():
                        if event.data == "[DONE]":
                            assert final["choices"][0]["finish_reason"] == "length"
                            break
                        chunk = event.json()
                        now = time.perf_counter()
                        if chunk["choices"][0]["finish_reason"] is None:
                            if first_token is None:
                                first_token = now
                            last_token = now
                        if chunk["choices"][0]["text"]:
                            if first is None:
                                first = now
                            if previous is not None:
                                intervals.append(now - previous)
                            previous = now
                        if "usage" in chunk:
                            final = chunk
                            tokens = chunk["usage"]["completion_tokens"]
                assert tokens == max_tokens
                if "input_tokens" in config:
                    assert final["usage"]["prompt_tokens"] == config["input_tokens"]
                measurement = {"request": index, "id": final["id"],
                                     "latency_s": time.perf_counter() - start,
                                     "ttft_s": None if first is None else first - start,
                                     "token_ttft_s": first_token - start,
                                     "tpot_s": (last_token - first_token) / (tokens - 1) if tokens > 1 else 0,
                                     "prompt_tokens": final["usage"]["prompt_tokens"],
                                     "text_chunk_intervals_s": intervals, "tokens": tokens}
                measurements.append(measurement)
                print(f"completed {len(measurements)}/{config['requests']}: request={index}, "
                      f"input={measurement['prompt_tokens']}, output={tokens}, "
                      f"latency={measurement['latency_s']:.3f}s", flush=True)
        started = time.perf_counter()
        # 总吞吐计时包含全部请求的客户端排队、服务端 prefill/decode 和响应消费。
        await asyncio.gather(*(request(i) for i in range(config["requests"])))
        elapsed = time.perf_counter() - started
    ttfts = [m["ttft_s"] for m in measurements if m["ttft_s"] is not None]
    tpots = [m["tpot_s"] for m in measurements]
    latencies = [m["latency_s"] for m in measurements]
    return {"workload": workload, "requests": len(measurements), "elapsed_s": elapsed,
            "concurrency": config["concurrency"],
            "input_tokens": sum(m["prompt_tokens"] for m in measurements),
            "output_tokens": sum(m["tokens"] for m in measurements),
            "output_tokens_per_second": sum(m["tokens"] for m in measurements) / elapsed,
            "ttft_s": metric_summary(ttfts),
            "tpot_s": metric_summary(tpots),
            "latency_s": metric_summary(latencies),
            "mean_ttft_s": statistics.mean(ttfts) if ttfts else None,
            "mean_token_ttft_s": statistics.mean(m["token_ttft_s"] for m in measurements),
            "mean_tpot_s": statistics.mean(tpots),
            "mean_latency_s": statistics.mean(latencies),
            "p50_latency_s": statistics.median(latencies),
            "p95_latency_s": percentile(latencies, 95),
            "measurements": measurements}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/benchmark.yaml")
    parser.add_argument("--output", default="tmp/benchmark.json")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    for item in args.set:
        key, value = item.split("=", 1)
        config[key] = yaml.safe_load(value)
    if args.validate_only:
        _, workload = make_prompts(config)
        print(json.dumps({"config": config, "workload": workload}, indent=2))
        return
    report = asyncio.run(benchmark(config))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "measurements"}, indent=2))


if __name__ == "__main__":
    main()
