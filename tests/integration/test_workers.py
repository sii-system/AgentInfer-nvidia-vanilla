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
        replay = {"output_ids": [7, 11, 42], "step_offsets": [1, 3]}
        input.send(msgpack.packb({"kind": "submit", "api": {"uid": uid, "prompt": prompt}, "replay": replay}))
        result = msgpack.unpackb(output.recv(), raw=False)
        assert result["api"]["uid"] == uid
        assert result["tokens"] == Tokenizer.from_file(tokenizer_path).encode(prompt).ids
        assert result["replay"] == replay
        assert result["tokenized_at"] > 0
    finally:
        process.terminate()
        process.wait(timeout=10)
        context.destroy(linger=0)


@pytest.fixture
def detokenizer(tokenizer_path):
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
        yield input, output, cancel
    finally:
        process.terminate()
        process.wait(timeout=10)
        context.destroy(linger=0)


@pytest.mark.parametrize("text, stop, expected, batch, reason", [
    ("你好🙂STOP结束", [], "你好🙂STOP结束", 1, "length"),
    ("你好🙂STOP结束", ["STOP结束"], "你好🙂", 1, "length"),
    ("你好🙂STOP结束", ["结束"], "你好🙂STOP", 4, "length"),
    ("你好🙂STOP结束", ["TOP", "STOP"], "你好🙂", 4, "length"),
    ("你好🙂ST", ["STOP"], "你好🙂ST", 1, "cancelled"),
    ("replacement � inside �", [], "replacement � inside �", 1, "length"),
    (" leading  spaces\n\tend ", [], " leading  spaces\n\tend ", 4, "length"),
    ("<|im_start|>assistant\n你好<|im_end|>", [], "assistant\n你好", 4, "length"),
])
def test_incremental_detokenizer_unicode_and_stop(text, stop, expected, batch, reason,
                                                tokenizer_path, detokenizer):
    input, output, cancel = detokenizer
    stop_hit = bool(stop and expected != text)
    ids = Tokenizer.from_file(tokenizer_path).encode(text, add_special_tokens=False).ids
    for start in range(0, len(ids), batch):
        input.send(msgpack.packb({"uid": "unicode", "token_ids": ids[start:start + batch],
                                 "runtime": {"request": {"api": {"stop": stop}}}}))
    input.send(msgpack.packb({"uid": "unicode", "finish_reason": reason,
                             "runtime": {"state": reason, "request": {"api": {"stop": stop}}}}))
    pieces = []
    while True:
        message = msgpack.unpackb(output.recv(), raw=False)
        pieces.append(message["delta"])
        if message["finish_reason"]:
            assert message["finish_reason"] == ("stop" if stop_hit else reason)
            assert message["runtime"]["state"] == message["finish_reason"]
            break
    assert "".join(pieces) == expected
    if stop_hit:
        assert msgpack.unpackb(cancel.recv(), raw=False)["kind"] == "stop"
    complete = msgpack.unpackb(cancel.recv(), raw=False)
    assert complete["kind"] == "complete"
    assert complete["api"]["uid"] == "unicode"


def test_detokenizer_interleaving_and_retirement(tokenizer_path, detokenizer):
    input, output, cancel = detokenizer
    tokenizer = Tokenizer.from_file(tokenizer_path)
    ids = tokenizer.encode("你好🙂STOP后续", add_special_tokens=False).ids
    pieces = {"stopped": [], "other": []}
    for token in ids:
        for uid, stop in [("stopped", ["STOP"]), ("other", [])]:
            input.send(msgpack.packb({"uid": uid, "token_ids": [token],
                                     "runtime": {"request": {"api": {"stop": stop}}}}))
    envelope = msgpack.unpackb(cancel.recv(), raw=False)
    assert envelope["kind"] == "stop" and envelope["api"]["uid"] == "stopped"
    # 另一 UID 的末条输出确认前面的输入已处理完，stop 后仍未发送 complete。
    while len(pieces["other"]) < len(ids):
        message = msgpack.unpackb(output.recv(), raw=False)
        assert not message["finish_reason"]
        pieces[message["uid"]].append(message["delta"])
    assert not cancel.poll(0)
    for uid in pieces:
        input.send(msgpack.packb({"uid": uid, "finish_reason": "cancelled"}))
    finished = {}
    while len(finished) < 2:
        message = msgpack.unpackb(output.recv(), raw=False)
        pieces[message["uid"]].append(message["delta"])
        finished[message["uid"]] = message["finish_reason"]
    assert finished == {"stopped": "stop", "other": "cancelled"}
    assert "".join(pieces["stopped"]) == "你好🙂"
    assert "".join(pieces["other"]) == "你好🙂STOP后续"
    for uid in pieces:
        envelope = msgpack.unpackb(cancel.recv(), raw=False)
        assert envelope["kind"] == "complete" and envelope["api"]["uid"] == uid
    # 退休后复用 UID，必须创建独立的新解码状态。
    input.send(msgpack.packb({"uid": "stopped", "token_ids": ids, "finish_reason": "length"}))
    message = msgpack.unpackb(output.recv(), raw=False)
    assert message["delta"] == "你好🙂STOP后续" and message["finish_reason"] == "length"
    assert msgpack.unpackb(cancel.recv(), raw=False)["kind"] == "complete"
