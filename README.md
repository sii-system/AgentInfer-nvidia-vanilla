<p align="center">
  <img src="docs/images/wordmark.svg" alt="Agent Infer Vanilla" width="100%">
</p>

<p align="center">
  <img src="docs/images/status.svg" alt="Status: In Development" width="363" height="35">
</p>

还在为使用VLLM、SGLANG等开源项目部署与调优你的业务模型时因为环境依赖复杂、门槛高、调试周期长、内容繁杂、难以二次开发而感到无心乏力吗？

准备好你的权重文件，确定你的英伟达硬件平台，准备好benchmark和一个baseline（当然也可以让Agent为你准备），在该工作目录下打开Codex、Claude、DSH、Pi等Harness，对AI说一句：

> “基于此框架在八卡H200上部署该模型并探索并行架构，在这些指标上超越baseline”

*（注：该框架仍在开发完善中，目前还缺少面向Agent的优化指南、实现建议、profile建议与skills，因此探索效率可能比较低）*

## 项目特点

这是一个**面向 Agent 特化开发的轻量 NVIDIA 推理引擎底座**。

全部非测试相关的核心代码仅有约3500余行（若不包括作为默认参考的Vanilla实现——Qwen3 0.6B将更少），但是每个组件与类都经过深思熟虑的选型与打磨。架构上以面向Agent迭代与拓展开发为理念，综合考量各大主流推理引擎在选型上的优缺点而设计。其特色包括：

1. **简单但具备强大拓展性的架构设计**。代码虽少，但所有并行方式（DP TP EP PP CP等几乎一切并行方式及组合）与分离架构都可以通过各基类派生实现良好组织，避免臃肿的架构维护。（Vanilla仅派生了简单的`VanillaDPTPInstance`、`VanillaDPTPRankWorker`、`ContinuousBatchScheduler`类作为简单的典型Qwen3式、支持DPTP的朴素实现作为参考）

2. **技术栈选型：**

   - CPU调度侧与缓存元数据的维护等使用原生C++实现，`AgentInfer-nvidia-vanilla/cpp`，实现CPU侧管理与调度的极致性能，避免早早出现Host Bound

   - Cuda运行时侧选用Torch，适合快速迭代，避免纯编译型运行时的繁杂维护，干扰Agent核心优化思路（实际上Torch CPU侧开销也基本能与纯C接近）；

3. **支持且建议使用的权重缓存组件**：在内存足够的情况下通过守护进程把模型权重缓存在DRAM中，并利用CUDA IPC技术直接从内存中加载并完成守护进程与主进程间的张量操控权转移，在面对高达几百GB的模型时，把每次权重加载从数十分钟缩短到一分钟以内，大大加速Agent迭代

## 基础功能支持考量

作为推理框架，会有各种对功能的支持

功能支持多会导致项目臃肿且难以拓展与更改；但功能支持少会导致Agent容易走多弯路；俩者都会导致探索效率低下。

**AgentinferVanilla的考量：**

### 原生拥有功能：

1. 默认使用Deepinfer式的**CPU、GPU异步重叠**，让Agent多关注在GPU侧的工程优化

2. 支持**decode cuda graph且默认开启**。为Agent提供cuda graph的实现参考，但不实现prefill及混合graph以避免项目复杂度，转而让Agent去实现

3. kvcache方面，在GPU侧同时支持vllm式的统一式block池和sglang式的分离池，受vllm启发支持cachegroup且默认使用vllm式统一池，为特殊与混合注意力的高效实现打下基础；

   在CPU侧的cache元数据维护使用SGlang式radixtree并以C++实现，适应现代agentic负载需求

### 待拓展支持的功能：

1. **投机解码**。投机解码本质是前向decode的一种且各投机解码的模型侧、控制与调度侧实现可能会差异非常大，因此是需要特化的，不作为通用能力。

2. **pd分离所必需的nixl基础组件**。当前正在开发中。

## 项目介绍

面向 Agent 特化开发的轻量 NVIDIA 推理引擎底座。提供通用前端、分组缓存，以及默认 DP/TP 异步执行链路；VanillaEngine 使用 Qwen3-0.6B 结构的 VanillaModel，默认随机权重。

本仓库所有的一切组件代码及文档，Agent都可修改。但请阅读开发建议：

开发前读 [编程说明](编程说明-必看.md)、[项目指导](项目构建指导v0_0必看.md)，按 [AGENTS.md](AGENTS.md) 进入模块。新增后端读 [扩展指南](docs/extending.md)。

### 构建

准备 Python 3.11+、CMake 3.26+、Ninja、uv 和 libzmq 开发包。tokenizers-cpp 使用 [third_party/README.md](third_party/README.md) 指定的版本及依赖。通过 CMake `TOKENIZERS_DIR` 指定头文件和源码，`TOKENIZERS_LIBRARY_DIR` 可直接复用已有静态库。构建脚本接受 scikit-build-core 的 `CMAKE_ARGS`。

```bash
mkdir -p tmp
export TMPDIR="$PWD/tmp"
bash scripts/build.sh
```

CPU 前端依赖在 `pyproject.toml`。缓存 Tensor、权重工具、通用采样和 metadata kernel 使用可选 gpu 依赖；按需执行 `uv pip install --python .venv/bin/python -e '.[gpu]'`。具体后端维护自己的算子和通信依赖。

离线环境可设置 `WHEELHOUSE` 指向已准备的 wheel 目录，构建脚本会只从该目录安装依赖。

### 启用默认Vanilla实现 （Qwen3-0.6B）

在 NVIDIA CUDA 环境完成上述构建后，从仓库根目录安装 GPU 依赖并准备 tokenizer：

```bash
uv pip install --python .venv/bin/python --no-build-isolation -e '.[gpu]'
.venv/bin/python scripts/download_assets.py
```

该基础框架在无任何Agent开发下可默认使用 Qwen3-0.6B 完整结构和随机权重，适合验证执行链路。下载脚本会准备结构与 tokenizer。单卡启动：

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run.sh --config configs/runtime.yaml
```

所有组件 ready 后，服务监听 `http://127.0.0.1:8000`。在另一个终端检查并发送短请求：

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Hello","max_tokens":8,"temperature":0,"ignore_eos":true}'
```

使用两卡 TP 时，将启动命令改为：

```bash
CUDA_VISIBLE_DEVICES=0,1 bash scripts/run.sh --config configs/runtime.yaml --tp-size 2
```

加载真实权重时，在 `configs/model.yaml` 中添加 `checkpoint_path: /absolute/path/Qwen3-0.6B`，并在 `configs/runtime.yaml` 中将 tokenizer 指向该目录的 `tokenizer.json`。组件替换与组装见 [扩展指南](docs/extending.md)。

API 提供 `/health`、`/v1/models`、`/v1/completions`、`/v1/chat/completions`，支持 SSE、取消、stop 和请求归档。`max_requests`、`max_batch_size`、`max_batch_tokens` 与缓存容量按实例计算；客户端 concurrency 是总并发。

`pending_limit` 默认 2：当前 forward 提交后退休较早结果，再提交当前 sample；设为 0 时逐轮立即退休。GPU 输入按流序读取上一轮采样值，CPU 在结果退休时等待该轮事件。`decode_cuda_graph` 默认 true，为实际 batch size 1 到 `max_batch_size` 捕获纯 decode 图；prefill、混合批次和图外采样沿用异步流，设为 false 可使用 eager 对照。

服务启动后可用 `bash scripts/bench.sh --config configs/benchmark.yaml` 进行 HTTP 压测，记录输出吞吐、TTFT、请求时延和文本 chunk 间隔。

### Trace replay

在服务配置中添加 `trace_replay: {path: /absolute/path/trace.jsonl}`。JSONL 每行包含唯一的 `replay_id`、分词前的 `prompt` 和按生成顺序排列的 `output_ids`。

```json
{"replay_id":"r1","prompt":"Hello","output_ids":[9707,0]}
```

请求通过 `X-Trace-Replay-Id` 选择轨迹，prompt 和 `max_tokens` 要与记录匹配，设置 `ignore_eos: true` 并省略 `stop`。启用 replay 的服务要求每个请求都选择轨迹。引擎每轮计算 logits 并按请求参数运行原 GPU sampler，再用轨迹 token 更新下一轮输入和响应。

轨迹文件留在主机，请求取得槽位后由采样 rank 异步上传该条 token 序列。显存和 pinned memory 各按 `4 × max_requests × (最长轨迹 token 数 + 1)` 字节预留。可用 `trace_replay.max_bytes` 设置各自上限，默认 64 MiB。

压测配置使用 `trace_path` 读取相同的 JSONL。普通服务对照组设 `replay: false`，回放组默认发送回放请求头。两组可配置相同的 `temperature`、`top_p`、`top_k`，并使用记录里的 prompt 和长度。

支持多位置验证的后端可在同一格式里使用 `step_offsets`，例如 `"output_ids":[7,11,42,77],"step_offsets":[1,3,4]`。Prefill 提交 `7`，两个验证轮次分别提交 `[11,42]`、`[77]`。固定宽度的单链每轮最后一个 token 是纠正或 bonus token，接受的候选数等于该段长度减一。Vanilla 会逐 token 消费这条轨迹。

投机后端构造 `TraceReplay(config, last_sampled, verify_width=...)`，仍用 `commit` 提交 prefill 首 token。后端在 draft 候选齐备后，为实际执行的每轮调用一次 `pack_verify`，传入连续 GPU 输入缓冲和 `SampledStep.allocate` 创建的独立暂存缓冲。可在启动时用相同 dtype 和验证宽度调用 `pack_verify(..., warmup=True)` 预编译。这个 kernel 同时打包 target 输入和暂存回放结果。真实验证采样完成后，后端把暂存结果交给原有 GPU 状态更新、D2H 和下一次起草。暂存缓冲由该轮持有，直到消费完成。

`kernels/speculative_sampling.py` 提供单链验证采样。`sample_step` 支持 greedy、target 分布独立采样，以及调用方在 GPU 上指定每轮接受候选数。`rejection_sample` 使用 FlashInfer 处理提供了实际 target 和 draft 分布的随机拒绝采样。给任一入口传入 `staged`，会实际执行采样后直接返回暂存 Tensor。

### 验证

```bash
ctest --test-dir build/native --output-on-failure
.venv/bin/python -m pytest tests/python
```

ctest 覆盖缓存与调度器。真实 tokenizer 进程测试需安装 C++ 可执行文件并指定资产：

```bash
TEST_TOKENIZER=/absolute/path/tokenizer.json .venv/bin/python -m pytest tests/integration/test_workers.py
```

轻量 GPU 对照：先以 torchrun 单卡运行 `tests/correctness/vanilla_check.py`，再以两卡运行同一脚本，比较同步/异步、Transformers 参考和固定输入历史下的 TP 数值；每条序列仅生成 6 个 token。GPU 采样验证见 `tests/correctness/test_sampling.py`。RAM 权重缓存、HBM 常驻和重载见 [权重缓存](docs/weight_cache.md)。
