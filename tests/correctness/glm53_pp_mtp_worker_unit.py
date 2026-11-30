"""PP worker 的草稿回传单元测试；只覆盖 CPU 协议，不模拟 GPU 数值。"""

from types import MethodType, SimpleNamespace

import torch

from agent_infer._runtime import Operation
from agent_infer.runtime import pp_bridge
from agent_infer.runtime.engine.glm53_engine import Glm53Engine


def _plan():
    return SimpleNamespace(
        sample_slots=[0], sample_rows=[0, 1], speculative_widths=[2],
        tokens=[-1, -1], positions=[5, 6],
        sample_max_reached=[False])


def _worker(rank=0):
    class Engine:
        world = 1
        speculative_width = 2
        group = None

        def __init__(self):
            self.last_draft_tokens = torch.zeros((1, 1), dtype=torch.int64)
            self.committed = None

        def next_tokens_from_spec(self, plan, sampled):
            return Glm53Engine.next_tokens_from_spec(plan, sampled)

        def commit_sampled(self, ctx, tokens):
            self.committed = tokens.tolist()

        def commit_drafts(self, ctx, drafts):
            self.last_draft_tokens[ctx.sample_slots] = drafts

    worker = pp_bridge.PPStage0Worker.__new__(pp_bridge.PPStage0Worker)
    worker.context = SimpleNamespace(rank=rank)
    worker.engine = Engine()
    worker.scheduler = SimpleNamespace(active=0, drain=lambda: [])
    worker.current = SimpleNamespace(plan=_plan(), sample_slots=torch.tensor([0]))
    worker.pending = []
    worker.sampled = {}
    # 不连真 socket，只保留 PP reply 本身的接口。
    worker.link = SimpleNamespace()
    assert not hasattr(worker, "world"), "world 只应由 Engine 提供"

    reply = {"tokens": [13, -1], "next_drafts": [[3]]}

    def recv(sock):
        assert sock is worker.link
        return reply

    old_recv = pp_bridge._recv
    pp_bridge._recv = recv
    pp_bridge._send = lambda sock, obj: None
    try:
        result = worker.execute(SimpleNamespace(operation=Operation.SAMPLE, batch_id=1))
    finally:
        pp_bridge._recv = old_recv
    assert worker.engine.last_draft_tokens.tolist() == [[3 if rank == 0 else 0]]
    assert worker.engine.committed == [13 if rank == 0 else 0]
    if rank == 0:
        assert worker.sampled[1] == [13, -1]
    assert worker.pending == [1]
    assert worker.current is None


def test_stage_zero_updates_drafts_and_next_token():
    _worker()
    # 这是之前跳过的路径：非0号 rank 也必须走到草稿提交，
    # 不能只在 rank0 创建了完整的 draft 就认为 PP 同步完成。
    _worker(rank=1)


if __name__ == "__main__":
    test_stage_zero_updates_drafts_and_next_token()
    print("PPStage0 next_drafts + sampled reconstruction: OK")
