import argparse
import asyncio
import json
import math
from pathlib import Path

from .replay import replay_traces
from .trace import prepare_traces


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("traces", nargs="+", help="轨迹 JSON 文件或目录")
    parser.add_argument("--tokenizer", type=Path, required=True, help="服务使用的 tokenizer 目录")
    parser.add_argument("--tools", type=Path, help="包含 tools 和可选 system_messages 的共享 JSON")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--duration-s", type=float)
    parser.add_argument("--temperature", type=float, default=1)
    parser.add_argument("--top-p", type=float, default=1)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("tmp/agentic_trace_replay.json"))
    args = parser.parse_args()
    if args.concurrency < 1:
        parser.error("--concurrency 必须为正整数")
    if args.duration_s is not None and (not math.isfinite(args.duration_s) or args.duration_s <= 0):
        parser.error("--duration-s 必须为有限正数")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    tools = json.loads(args.tools.read_text(encoding="utf-8")) if args.tools else {}
    sampling = {"temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k}
    traces = prepare_traces(args.traces, tokenizer, tools, sampling)
    print(f"已准备 {len(traces)} 条轨迹、{sum(map(len, traces.values()))} 个请求，"
          f"单轮最大输出 {max(step.output_tokens for steps in traces.values() for step in steps)} token", flush=True)
    report = asyncio.run(replay_traces(traces, args.base_url, args.concurrency, args.duration_s))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "measurements"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
