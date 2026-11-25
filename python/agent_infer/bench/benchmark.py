import argparse
import asyncio
from itertools import islice
import json
from pathlib import Path
import statistics
import time

import httpx
from httpx_sse import aconnect_sse
import yaml
from tokenizers import Tokenizer


def make_prompts(config):
    # 精确长度模式校验分词往返，并让前 16 token 各不相同以避免整页前缀复用。
    if "input_tokens" not in config:
        return [config["prompt"]] * config["requests"]
    tokenizer = Tokenizer.from_file(config["tokenizer"])
    count = config["input_tokens"]
    unit = config["prompt"]
    repeats = count // len(tokenizer.encode(unit, add_special_tokens=False).ids) + 2
    prompts = []
    prefixes = set()
    for i in range(config["requests"]):
        ids = tokenizer.encode(f"Request {i:04d}: " + unit * repeats, add_special_tokens=False).ids
        # BPE 会跨重复单元边界合并；先补足，再截成准确长度。
        while len(ids) < count:
            repeats *= 2
            ids = tokenizer.encode(f"Request {i:04d}: " + unit * repeats, add_special_tokens=False).ids
        ids = ids[:count]
        prompt = tokenizer.decode(ids, skip_special_tokens=False)
        assert len(ids) == count and tokenizer.encode(prompt, add_special_tokens=False).ids == ids
        prefix = tuple(ids[:16])
        assert prefix not in prefixes
        prefixes.add(prefix)
        prompts.append(prompt)
    return prompts


async def benchmark(config):
    if "trace_path" in config:
        requests = []
        replay = config.get("replay", True)
        with Path(config["trace_path"]).open(encoding="utf-8") as source:
            for raw in islice(source, config["requests"]):
                row = json.loads(raw)
                payload = {"prompt": row["prompt"], "max_tokens": len(row["output_ids"])}
                if replay:
                    payload["replay"] = {key: row[key] for key in ("output_ids", "step_offsets") if key in row}
                requests.append(payload)
        if len(requests) != config["requests"]:
            raise ValueError("trace replay 记录少于 requests")
    else:
        requests = [{"prompt": prompt, "max_tokens": config["max_tokens"]} for prompt in make_prompts(config)]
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
                payload = {"temperature": config.get("temperature", 0),
                           "top_p": config.get("top_p", 1), "top_k": config.get("top_k", 0),
                           "ignore_eos": True, "stream": True} | requests[index]
                async with aconnect_sse(client, "POST", config["base_url"] + "/v1/completions",
                                        json=payload) as source:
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
                assert tokens == payload["max_tokens"]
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
    latencies = [m["latency_s"] for m in measurements]
    return {"requests": len(measurements), "elapsed_s": elapsed,
            "concurrency": config["concurrency"],
            "input_tokens": sum(m["prompt_tokens"] for m in measurements),
            "output_tokens": sum(m["tokens"] for m in measurements),
            "output_tokens_per_second": sum(m["tokens"] for m in measurements) / elapsed,
            "mean_ttft_s": statistics.mean(ttfts) if ttfts else None,
            "mean_token_ttft_s": statistics.mean(m["token_ttft_s"] for m in measurements),
            "mean_tpot_s": statistics.mean(m["tpot_s"] for m in measurements),
            "mean_latency_s": statistics.mean(latencies),
            "p50_latency_s": statistics.median(latencies),
            "p95_latency_s": statistics.quantiles(latencies, n=100, method="inclusive")[94]
                if len(latencies) > 1 else latencies[0],
            "measurements": measurements}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/benchmark.yaml")
    parser.add_argument("--output", default="tmp/benchmark.json")
    args = parser.parse_args()
    report = asyncio.run(benchmark(yaml.safe_load(Path(args.config).read_text())))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "measurements"}, indent=2))


if __name__ == "__main__":
    main()
