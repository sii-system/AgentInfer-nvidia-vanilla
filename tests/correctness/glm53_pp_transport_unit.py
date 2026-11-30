import pickle
import socket
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from agent_infer.runtime import pp_transport


class CountingSocket:
    def __init__(self, sock):
        self.sock = sock
        self.sendmsg_calls = 0
        self.sendall_calls = 0
        self.recv_into_calls = 0

    def sendmsg(self, buffers):
        self.sendmsg_calls += 1
        return self.sock.sendmsg(buffers)

    def sendall(self, data):
        self.sendall_calls += 1
        return self.sock.sendall(data)

    def recv_into(self, buffer, nbytes=0):
        self.recv_into_calls += 1
        return self.sock.recv_into(buffer, nbytes)

    def settimeout(self, value):
        return self.sock.settimeout(value)

    def close(self):
        return self.sock.close()


def make_plan(qo=(0, 2, 5, 7), slots=(10, 20, 30), sample_slots=(10, 30),
              widths=(2, 2), sample_rows=(0, 1, 5, 6)):
    rows = qo[-1]
    if len(qo) != len(slots) + 1:
        raise ValueError("qo 与 slots 数量不一致")
    sources = []
    for index, slot in enumerate(slots):
        sources.extend([slot] * (qo[index + 1] - qo[index]))
    return {
        "id": 7,
        "tokens": [-1] * rows,
        "sources": sources,
        "positions": list(range(rows)),
        "qo_indptr": list(qo),
        "slots": list(slots),
        "sample_rows": list(sample_rows),
        "sample_slots": list(sample_slots),
        "temperature": [1.0] * len(sample_slots),
        "top_p": [1.0] * len(sample_slots),
        "top_k": [0] * len(sample_slots),
        "speculative_widths": list(widths),
        "sample_max_reached": [0] * len(sample_slots),
        "writes": [100 + index for index in range(rows)],
        "indices": list(range(1, len(slots) + 1)),
        "indptr": list(range(len(slots) + 1)),
    }


def make_forward_arrays(rows, hidden_size=4, topk=3):
    hidden = np.arange(rows * hidden_size, dtype=np.uint16).reshape(rows, hidden_size)
    slots = np.arange(rows * topk, dtype=np.int32).reshape(rows, topk)
    lens = np.arange(rows, dtype=np.int32)
    return hidden, slots, lens


def forward_arrays(hidden, slots, lens):
    return [
        ("hidden", "bf16", hidden.shape, hidden),
        ("slots", "int32", slots.shape, slots),
        ("lens", "int32", lens.shape, lens),
    ]


class PPTransportTest(unittest.TestCase):
    def test_forward_multi_request_noncontiguous_roundtrip(self):
        plan = make_plan()
        hidden, slots, lens = make_forward_arrays(7)
        pp_transport.validate_forward(plan, hidden.shape, "bf16", slots.shape, "int32",
                                      lens.shape, "int32", 4, 3)
        left, right = socket.socketpair()
        sender, receiver = CountingSocket(left), CountingSocket(right)
        try:
            pp_transport.send_message(
                sender, "forward",
                {"batch": 7, "plan": plan, "ordinal": 3, "sample": True},
                forward_arrays(hidden, slots, lens))
            self.assertEqual(sender.sendmsg_calls, 1)
            frame = pp_transport.recv_message(receiver)
        finally:
            left.close()
            right.close()
        self.assertEqual(frame.kind, "forward")
        self.assertEqual(frame.metadata["plan"], plan)
        self.assertEqual(frame.metadata["ordinal"], 3)
        self.assertEqual(frame.arrays["hidden"].shape, (7, 4))
        self.assertEqual(frame.arrays["slots"].shape, (7, 3))
        self.assertEqual(frame.arrays["lens"].shape, (7,))
        self.assertEqual(frame.arrays["hidden"].data, hidden.tobytes())
        self.assertEqual(frame.arrays["slots"].data, slots.tobytes())
        self.assertEqual(frame.arrays["lens"].data, lens.tobytes())

    def test_empty_batch_roundtrip(self):
        plan = make_plan(qo=(0,), slots=(), sample_slots=(), widths=(),
                         sample_rows=())
        hidden, slots, lens = make_forward_arrays(0)
        pp_transport.validate_forward(plan, hidden.shape, "bf16", slots.shape, "int32",
                                      lens.shape, "int32", 4, 3)
        left, right = socket.socketpair()
        sender = CountingSocket(left)
        try:
            pp_transport.send_message(
                sender, "forward", {"batch": 8, "plan": plan, "ordinal": 0, "sample": False},
                forward_arrays(hidden, slots, lens))
            self.assertEqual(sender.sendmsg_calls, 1)
            frame = pp_transport.recv_message(right)
        finally:
            left.close()
            right.close()
        self.assertEqual(frame.metadata["plan"], plan)
        self.assertEqual(frame.arrays["hidden"].shape, (0, 4))
        self.assertEqual(frame.arrays["slots"].shape, (0, 3))
        self.assertEqual(frame.arrays["lens"].shape, (0,))
        self.assertEqual(frame.arrays["hidden"].data, b"")

    def test_sample_reply_eos_and_padding(self):
        plan = make_plan()
        tokens = [42, -1, 99, 100]
        next_drafts = [[7], [8]]
        pp_transport.validate_sample_reply(plan, tokens, next_drafts)
        token_array = np.array(tokens, dtype=np.int64)
        draft_array = np.array(next_drafts, dtype=np.int64)
        left, right = socket.socketpair()
        sender = CountingSocket(left)
        try:
            pp_transport.send_message(
                sender, "sample", {"batch": 7, "sample_count": 2, "draft_width": 1},
                [("tokens", "int64", token_array.shape, token_array),
                 ("next_drafts", "int64", draft_array.shape, draft_array)])
            self.assertEqual(sender.sendmsg_calls, 1)
            frame = pp_transport.recv_message(right)
        finally:
            left.close()
            right.close()
        self.assertEqual(frame.arrays["tokens"].data, token_array.tobytes())
        self.assertEqual(frame.arrays["next_drafts"].shape, (2, 1))
        self.assertEqual(frame.arrays["next_drafts"].data, draft_array.tobytes())

    def test_batch_path_matches_sequential(self):
        plan = make_plan()
        hidden, slots, lens = make_forward_arrays(7)
        tokens = np.array([42, -1, 99, 100], dtype=np.int64)
        drafts = np.array([[7], [8]], dtype=np.int64)
        messages = [
            ("forward", {"batch": 7, "plan": plan, "ordinal": 3, "sample": True},
             forward_arrays(hidden, slots, lens)),
            ("sample", {"batch": 7, "sample_count": 2, "draft_width": 1},
             [("tokens", "int64", tokens.shape, tokens),
              ("next_drafts", "int64", drafts.shape, drafts)]),
        ]
        left, right = socket.socketpair()
        sender = CountingSocket(left)
        try:
            pp_transport.send_batch(sender, messages)
            self.assertEqual(sender.sendmsg_calls, 1)
            batched = pp_transport.recv_batch(right, len(messages))
        finally:
            left.close()
            right.close()

        left, right = socket.socketpair()
        try:
            for kind, metadata, arrays in messages:
                pp_transport.send_message(left, kind, metadata, arrays)
                frame = pp_transport.recv_message(right)
                expected = batched.pop(0)
                self.assertEqual(frame.kind, expected.kind)
                self.assertEqual(frame.metadata, expected.metadata)
                self.assertEqual(set(frame.arrays), set(expected.arrays))
                for name in frame.arrays:
                    self.assertEqual(frame.arrays[name].dtype, expected.arrays[name].dtype)
                    self.assertEqual(frame.arrays[name].shape, expected.arrays[name].shape)
                    self.assertEqual(frame.arrays[name].data, expected.arrays[name].data)
        finally:
            left.close()
            right.close()

    def test_legacy_frame_compatibility(self):
        obj = {"kind": "hello", "n": 3, "blob": b"abc"}
        payload = pickle.dumps(obj)
        left, right = socket.socketpair()
        sender = CountingSocket(left)
        try:
            pp_transport.send_legacy(sender, payload)
            self.assertEqual(sender.sendmsg_calls, 1)
            frame = pp_transport.recv_message(right, legacy_decoder=pickle.loads)
        finally:
            left.close()
            right.close()
        self.assertTrue(frame.legacy)
        self.assertEqual(frame.obj, obj)

    def test_legacy_plan_without_slots(self):
        plan = make_plan()
        del plan["slots"]
        pp_transport.validate_plan(plan, 7)
        pp_transport.validate_sample_reply(plan, [42, -1, 99, 100], [[7], [8]])

    def test_timeout_and_truncated_frame(self):
        left, right = socket.socketpair()
        receiver = CountingSocket(right)
        try:
            receiver.settimeout(0.05)
            with self.assertRaises(TimeoutError):
                pp_transport.recv_message(receiver)
        finally:
            left.close()
            right.close()

        left, right = socket.socketpair()
        header = pp_transport.HEADER.pack(pp_transport.MAGIC, pp_transport.VERSION,
                                          pp_transport.KIND_CODES["forward"], 0, 0, 10, 0)
        left.sendmsg([header])
        left.close()
        try:
            with self.assertRaises(RuntimeError):
                pp_transport.recv_message(right)
        finally:
            right.close()

    def test_schema_rejects_bad_shape_and_accept_position(self):
        plan = make_plan()
        hidden, slots, lens = make_forward_arrays(7)
        with self.assertRaises(ValueError):
            pp_transport.validate_forward(plan, hidden.shape, "bf16", slots.shape, "int32",
                                          lens.shape, "fp32", 4, 3)
        bad = dict(plan)
        bad["sample_rows"] = [0, 2, 5, 6]
        with self.assertRaises(ValueError):
            pp_transport.validate_plan(bad, 7)
        with self.assertRaises(ValueError):
            pp_transport.validate_sample_reply(plan, [42, -1, -1, 99], [[7], [8]])
        left, right = socket.socketpair()
        try:
            with self.assertRaises(ValueError):
                pp_transport.send_message(left, "forward", {},
                                          [("hidden", "int32", (2, 2), b"1234")])
        finally:
            left.close()
            right.close()


if __name__ == "__main__":
    unittest.main()
