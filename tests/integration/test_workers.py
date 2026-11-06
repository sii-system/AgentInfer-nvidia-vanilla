from pathlib import Path
import os
import subprocess
import sysconfig
import uuid

import msgpack
import pytest
from tokenizers import Tokenizer
import zmq


BIN = Path(sysconfig.get_path("platlib")) / "agent_infer/bin"


@pytest.fixture(scope="module")
def tokenizer_path():
    path = os.environ.get("TEST_TOKENIZER")
    if not path:
        pytest.skip("请设置 TEST_TOKENIZER 指向真实 tokenizer.json")
    assert Path(path).is_file()
    return path


@pytest.mark.parametrize("prompt", ["你好，世界！🙂", "def f(x):\n    return x + 1", "<|im_start|>user\n你好<|im_end|>"])
def test_cpp_tokenizer_matches_huggingface(prompt, tokenizer_path):
    context = zmq.Context()
    input = context.socket(zmq.PUSH)
    output = context.socket(zmq.PULL)
    in_ep = f"tcp://127.0.0.1:{input.bind_to_random_port('tcp://127.0.0.1')}"
    out_ep = f"tcp://127.0.0.1:{output.bind_to_random_port('tcp://127.0.0.1')}"
    output.setsockopt(zmq.RCVTIMEO, 10000)
    process = subprocess.Popen([str(BIN / "infer_tokenizer"), tokenizer_path,
                                in_ep, out_ep])
    try:
        uid = uuid.uuid4().hex
        input.send(msgpack.packb({"kind": "submit", "api": {"uid": uid, "prompt": prompt}}))
        result = msgpack.unpackb(output.recv(), raw=False)
        assert result["api"]["uid"] == uid
        assert result["tokens"] == Tokenizer.from_file(tokenizer_path).encode(prompt).ids
        assert result["tokenized_at"] > 0
    finally:
        process.terminate()
        process.wait(timeout=10)
        context.destroy(linger=0)


@pytest.mark.parametrize("stop, expected", [([], "你好🙂STOP结束"), (["STOP"], "你好🙂"),
                                          (["结束"], "你好🙂STOP")])
def test_incremental_detokenizer_unicode_and_stop(stop, expected, tokenizer_path):
    context = zmq.Context()
    input = context.socket(zmq.PUSH)
    output = context.socket(zmq.PULL)
    cancel = context.socket(zmq.PULL)
    in_ep = "ipc://@detokenizer-" + uuid.uuid4().hex
    input.connect(in_ep)
    out_ep = f"tcp://127.0.0.1:{output.bind_to_random_port('tcp://127.0.0.1')}"
    cancel_ep = f"tcp://127.0.0.1:{cancel.bind_to_random_port('tcp://127.0.0.1')}"
    output.setsockopt(zmq.RCVTIMEO, 10000)
    cancel.setsockopt(zmq.RCVTIMEO, 10000)
    process = subprocess.Popen([str(BIN / "infer_detokenizer"), tokenizer_path,
                                in_ep, out_ep, cancel_ep])
    try:
        ids = Tokenizer.from_file(tokenizer_path).encode("你好🙂STOP结束", add_special_tokens=False).ids
        for token in ids:
            input.send(msgpack.packb({"uid": "unicode", "token_ids": [token],
                                     "runtime": {"request": {"api": {"stop": stop}}}}))
        input.send(msgpack.packb({"uid": "unicode", "finish_reason": "length",
                                 "runtime": {"state": "length", "request": {"api": {"stop": stop}}}}))
        pieces = []
        while True:
            message = msgpack.unpackb(output.recv(), raw=False)
            pieces.append(message["delta"])
            if message["finish_reason"]:
                assert message["finish_reason"] == ("stop" if stop else "length")
                assert message["runtime"]["state"] == message["finish_reason"]
                break
        assert "".join(pieces) == expected
        if stop:
            assert msgpack.unpackb(cancel.recv(), raw=False)["kind"] == "stop"
    finally:
        process.terminate()
        process.wait(timeout=10)
        context.destroy(linger=0)
