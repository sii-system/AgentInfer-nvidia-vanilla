"""真实 HTTP 服务的 MTP 并发/温度采样检查。

启动 PP2+TP4+DCP4+MTP 的服务后执行。默认4并发、temperature=1.0，
验证全部完成、终止长度、输出与请求一一对应，并打印真实 token 轨迹。
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import httpx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", default="http://127.0.0.1:8134")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--model", default="glm-5.3")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]

    def one(index):
        with httpx.Client(timeout=240) as client:
            response = client.post(args.endpoint + "/v1/completions", json={
                "model": args.model,
                "prompt": f"The capital of country number {index} in the atlas is",
                "max_tokens": args.tokens, "temperature": args.temperature,
                "top_p": 1, "top_k": 0, "stream": False,
                "user": f"mtp-http-{index}",
            })
            response.raise_for_status()
            body = response.json()
        archive = root / "tmp" / "archive" / f"{body['id']}.json"
        result = json.loads(archive.read_text())["result"]
        ids = result["runtime"]["output_ids"]
        assert ids, "complete 请求没有任何输出 token"
        assert len(ids) <= args.tokens, (len(ids), args.tokens)
        assert all(isinstance(token, int) and token >= 0 for token in ids)
        return {"uid": body["id"], "n": len(ids), "text": body["choices"][0]["text"], "ids": ids}

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        results = list(pool.map(one, range(args.concurrency)))
    for result in results:
        print(f"{result['uid']} n={result['n']} ids={result['ids']} text={result['text']}",
              flush=True)
    print(f"MTP HTTP temperature/concurrency OK: {len(results)}/{args.concurrency} complete",
          flush=True)


if __name__ == "__main__":
    main()
