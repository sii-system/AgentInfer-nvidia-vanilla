# GLM-5.3 优化参考与口径

## 正使用的机制

- SGLang 当前安装的 `models/deepseek_common/attention_forward_methods/forward_mla.py`：
  `_q_replicate_project` 保持 FP8 block 原始 `[128,128]`量化块，full-head Q 与 local-KV
  ownership 解耦；`is_dcp_q_replicate_phase` 覆盖 decode 与 DSA extend。本仓在
  `glm53_model.py` 中复用同一权重契约，但 extend 是否启用由独立实测开关决定。
- SGLang `layers/attention/mqa_logits_utils.py`：DSA fp32 MQA logits 的 query-row
  chunk、256-column stride 对齐和 scratch 预算。本仓固定 2 GiB chunk 上限，避免保留
  未计入主 KV memory budget 的巨大临时缓冲。
- SGLang `flash_mla_sparse_fwd`：absorbed MLA 的 value 维是 `kv_lora_rank=512`，
  head pad 到 64，top-k width 按 128 对齐；DCP 2-based LSE 转自然对数后再合并。
- HPC `fuse_moe_blockwise`：已通过显式逐专家参考和 TP8 服务 A/B；需显式
  `GLM53_MOE_HPC=1` 并在启动时检查 op，不是静默替换所有默认 MoE 路径。
- TP8×DCP8 单段：完整 78 层按 TP8 切分不再有 PP socket 边界。相对于 PP2 的 TP4，
  权重与 Cache 的 TP 切分不同，不能把旧分段 argmax/merge 结果当成单段的 bitwise 保证。

## 已查的历史与当前限制

计算机内查询路径为
`/Users/frank/.codex/skill-sources/AI-Infra-Auto-Driven-SKILLS/model-pr-optimization-history`。

- `sglang/glm5-glm51/README.en.md`：涵盖 GLM-5.x / GlmMoeDsa 的 sparse、HiSparse、
  DCP 配置历史。配置文档和 PR title 不代替当前安装版本的源码与实际 dispatch 核验。
- `vllm/glm5-glm51/README.en.md` 及 PR #49791：
  `glm52_low_latency_gemm` 只对 **SM103** 有 fast path。本目标是 H200/SM90，不能把它
  计入候选收益或作为低端点实测来源。
- 同文档 PR #55270 的 sparse-indexer/schedule 变长问题说明，选用 indexer kernel 时
  必须匹配 plan 实际使用的 mode；不能用能启动、或 E2E argmax 相同，来证明未执行的
  kernel 已验证。
- 本机 vLLM wheel `0.30.1rc1.dev698+g2537629eb` 有 `deepseek_v32` / GLM DSA、DCP、
  HPC blockwise MoE 等实现符号，但这是 private development wheel，不等同于同版本
  upstream 的兼容性保证。本仓尚不把该 wheel 的未部署性能当作对照证据。

## A/B 保持的数值和命令口径

代码对照固定真实 checkpoint、tokenizer、FP8 block scale、8×H200、prompt/token IDs、
seed 20261106、max concurrency 和 sampling。拓扑是显式 A/B：保留历史 PP2×TP4×DCP4
证据，当前单段候选为 TP8×DCP8。prefix cache、CUDA Graph、attention backend、Q replication
和 scheduler phase 也作为显式实验变量记录。

kernel 选择先核对 padding、masked 行、dtype/bit layout、global LSE 与 zero-length KV，
再验证完整 model 的真实运行分支。参考 double-gather 与 packed merge 的 out/LSE 对应
同一部分 attention；ordinary TP 与 Q-replicated DCP 只比较对应 head。微基准中的
BF16 累加顺序变化不等同于数值 bug，也不等同于 bitwise equality。

没有采用的主要方案与证据保存在 `glm53-deployment.md` §19.2：MoE static-shape P1、
masked-256、强制 extend DCP，以及未满足前置条件的 decode graph。它们不计入默认
发布数据。Docs、microbench 和完整 200-request SLA acceptance 是三个不同层级的证据。
