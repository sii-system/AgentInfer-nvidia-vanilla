import argparse
import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import socket
import time
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
import msgpack
from transformers import AutoTokenizer
import uvicorn
import yaml
import zmq
import zmq.asyncio

from agent_infer.api.schemas import CompletionRequest, ChatRequest
from agent_infer.api.streaming import chunk, sse, usage
from agent_infer.runtime.config import load, endpoints
from agent_infer.runtime.engine.trace_replay import replay_limit, valid_step_offsets
from agent_infer.runtime.launcher import Launcher


class Runtime:
    # API 侧维护 UID、异步输出队列和归档；请求调度与 GPU 执行在子进程中完成。
    def __init__(self, config, config_path):
        self.config = config
        self.replay_limit = replay_limit(config["trace_replay"]) if "trace_replay" in config else 0
        self.ep = endpoints(config)
        self.context = zmq.asyncio.Context()
        self.tokenize = self.context.socket(zmq.PUSH)
        self.tokenize.bind(self.ep["tokenize"])
        self.control = self.context.socket(zmq.PUSH)
        self.control.connect(self.ep["router"])
        self.output = self.context.socket(zmq.PULL)
        self.output.bind(self.ep["output"])
        self.ready_context = zmq.Context()
        self.ready = self.ready_context.socket(zmq.PULL)
        self.ready.bind(self.ep["ready"])
        self.launcher = Launcher(config, config_path, self.ep)
        self.queues = {}
        self.requests = {}
        tokenizer_dir = Path(config["tokenizer"]).parent
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
        self.archive = Path(config["archive_dir"])
        self.archive.mkdir(parents=True, exist_ok=True)

    async def pump(self):
        while True:
            readable = await self.output.poll(250)
            self.launcher.check()
            if not readable:
                continue
            payload = await self.output.recv()
            message = msgpack.unpackb(payload, raw=False)
            uid = message["uid"]
            if message["finish_reason"]:
                # 客户端断开后仍保留请求元数据，等 Scheduler 退休终态到达再归档清理。
                archive = {"api": self.requests.get(uid), "result": message,
                           "api_completed_at": time.time()}
                (self.archive / f"{uid}.json").write_text(json.dumps(archive, ensure_ascii=False))
                self.requests.pop(uid, None)
            queue = self.queues.get(uid)
            if queue is not None:
                queue.put_nowait(message)

    async def submit(self, body, prompt):
        if not prompt:
            raise HTTPException(400, "prompt 不得为空")
        vocab_size = self.config["model_config"]["vocab_size"]
        if body.top_k > vocab_size:
            raise HTTPException(400, "top_k 超过词表大小")
        stop = [body.stop] if isinstance(body.stop, str) else body.stop or []
        if any(not entry for entry in stop):
            raise HTTPException(400, "stop 不得包含空字符串")
        replay = body.replay
        if replay is not None:
            if not self.replay_limit:
                raise HTTPException(400, "启动时用 --enable-trace-replay 开启回放")
            steps = len(replay.output_ids)
            if steps > self.replay_limit:
                raise HTTPException(400, "replay.output_ids 超过 trace_replay.max_output_tokens")
            if any(not 0 <= token < vocab_size for token in replay.output_ids):
                raise HTTPException(400, "replay.output_ids 包含词表范围外的 token")
            if replay.step_offsets is not None and not valid_step_offsets(replay.step_offsets, steps):
                raise HTTPException(400, "step_offsets 必须从首 token 后严格递增到输出末尾")
            if body.max_tokens != steps or stop or not body.ignore_eos:
                raise HTTPException(400, "回放要求匹配输出长度、启用 ignore_eos 且不设置 stop")
        uid = "cmpl-" + uuid.uuid4().hex
        api = {"uid": uid, "prompt": prompt, "max_tokens": body.max_tokens,
               "temperature": body.temperature, "top_p": body.top_p, "top_k": body.top_k,
               "priority": body.priority, "ignore_eos": body.ignore_eos, "profile": body.profile,
               "created_at": time.time(), "stop": stop}
        envelope = {"kind": "submit", "api": api, "tokens": [], "tokenized_at": 0.0,
                    "routed_at": 0.0, "instance": -1}
        if replay is not None:
            envelope["replay"] = {"output_ids": replay.output_ids, "step_offsets": replay.step_offsets or []}
        self.queues[uid] = asyncio.Queue()
        self.requests[uid] = body.model_dump(exclude={"replay"})
        await self.tokenize.send(msgpack.packb(envelope, use_bin_type=True))
        return uid, int(api["created_at"])

    async def cleanup(self, uid, finished):
        # close/cancel 仅表示 API 侧结束；实例额度由 detokenizer 的 complete 回收。
        self.queues.pop(uid, None)
        message = {"kind": "close" if finished else "cancel", "api": {"uid": uid}}
        await asyncio.shield(self.control.send(msgpack.packb(message, use_bin_type=True)))


def create_app(config_path):
    config = load(config_path)

    @asynccontextmanager
    async def lifespan(app):
        runtime = Runtime(config, config_path)
        app.state.runtime = runtime
        try:
            await asyncio.to_thread(runtime.launcher.start, runtime.ready)
            async with asyncio.TaskGroup() as tasks:
                pump = tasks.create_task(runtime.pump())
                yield
                pump.cancel()
        finally:
            runtime.launcher.stop()
            runtime.context.destroy(linger=0)
            runtime.ready_context.destroy(linger=0)

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    async def health():
        app.state.runtime.launcher.check()
        return {"status": "ok"}

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": config["model_config"]["name"],
                "object": "model", "owned_by": "agent-infer"}]}

    async def execute(body, request, chat):
        runtime = request.app.state.runtime
        runtime.launcher.check()
        prompt = (runtime.tokenizer.apply_chat_template(
            # 此处只渲染聊天模板；实际 prompt 分词由独立 C++ tokenizer 完成。
            [m.model_dump() for m in body.messages], tokenize=False, add_generation_prompt=True,
            **config.get("chat_template_kwargs", {}))
            if chat else body.prompt)
        uid, created = await runtime.submit(body, prompt)
        model = config["model_config"]["name"]

        async def stream():
            # SSE 与非流式响应共用同一 UID 队列；finally 确保断连也通知 Router。
            finished = False
            try:
                if chat:
                    yield sse({"id": uid, "object": "chat.completion.chunk", "created": created,
                               "model": model, "choices": [{"index": 0, "delta": {"role": "assistant"},
                                                            "finish_reason": None}]})
                while True:
                    message = await runtime.queues[uid].get()
                    finished = bool(message["finish_reason"])
                    yield sse(chunk(uid, model, created, message, chat))
                    if finished:
                        break
                yield "data: [DONE]\n\n"
            finally:
                await runtime.cleanup(uid, finished)

        if body.stream:
            return StreamingResponse(stream(), media_type="text/event-stream")
        finished, pieces = False, []
        try:
            while not finished:
                if await request.is_disconnected():
                    raise HTTPException(499, "client disconnected")
                message = await runtime.queues[uid].get()
                pieces.append(message["delta"])
                finished = bool(message["finish_reason"])
            if message["finish_reason"] == "capacity":
                raise HTTPException(503, "请求超过当前 KV 或请求容量")
            choice = {"index": 0, "finish_reason": message["finish_reason"]}
            if chat:
                choice["message"] = {"role": "assistant", "content": "".join(pieces)}
            else:
                choice.update(text="".join(pieces), logprobs=None)
            return {"id": uid, "object": "chat.completion" if chat else "text_completion",
                    "created": created, "model": model, "choices": [choice], "usage": usage(message)}
        finally:
            await runtime.cleanup(uid, finished)

    @app.post("/v1/completions")
    async def completions(body: CompletionRequest, request: Request):
        return await execute(body, request, False)

    @app.post("/v1/chat/completions")
    async def chat_completions(body: ChatRequest, request: Request):
        return await execute(body, request, True)

    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/runtime.yaml")
    parser.add_argument("--model")
    parser.add_argument("--tp-size", type=int)
    parser.add_argument("--dp-size", type=int)
    parser.add_argument("--port", type=int)
    parser.add_argument("--enable-trace-replay", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    for key in ("model", "tp_size", "dp_size", "port"):
        value = getattr(args, key)
        if value is not None:
            config[key] = value
    if args.enable_trace_replay:
        config.setdefault("trace_replay", {})
    scratch = Path("tmp").resolve()
    scratch.mkdir(exist_ok=True)
    os.environ["TMPDIR"] = str(scratch)
    config_path = scratch / f"runtime-{config['port']}.yaml"
    config_path.write_text(yaml.safe_dump(config))
    app = create_app(str(config_path))
    server = uvicorn.Server(uvicorn.Config(app, host=config["host"], port=config["port"]))
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((config["host"], config["port"]))
        server.run(sockets=[listener])


if __name__ == "__main__":
    main()
