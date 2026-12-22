<p align="center">
  <img src="docs/images/wordmark.svg" alt="Agent Infer Vanilla" width="100%">
</p>

<p align="center">
  <img src="docs/images/status.svg" alt="Status: In Development" width="363" height="35">
</p>

此项目为AgentInfer Team的子项目，是一个原生面向 agent 开发的轻量 NVIDIA 推理引擎，便于RSI快速迭代与扩展，支持共享权重缓存实现秒级启动。母项目[项目仓库](https://github.com/sii-system/AgentInfer-nvidia-team)


## 项目特点

这是一个**面向 Agent 特化开发的轻量 NVIDIA 推理引擎底座**，提供通用前端、分组缓存与默认 DP/TP 异步执行链路；内置默认参考实现 `VanillaEngine`（Qwen3-0.6B 结构，默认随机权重）。全部非测试核心代码仅约 3,500 余行（不含参考实现更少），每个组件与基类都围绕 Agent 快速迭代与扩展而设计：

1. **简单且可扩展的架构设计**：代码精简，但主流并行方式（DP / TP / EP / PP / CP 及组合）与 PD 分离都可通过基类派生清晰组织，避免臃肿维护（Vanilla 仅派生了 `VanillaDPTPInstance`、`VanillaDPTPRankWorker`、`ContinuousBatchScheduler` 作为朴素 DPTP 参考）。
2. **CPU/GPU 混合技术栈**：
   - CPU 调度与缓存元数据维护使用原生 C++（`cpp/`），提供极致 Host 侧性能，避免早早出现 Host Bound；
   - GPU 运行时选用 PyTorch，适合 Agent 快速迭代与验证，避免纯编译型运行时的维护负担干扰核心优化思路。
3. **支持 Host / Device 双层权重缓存**：缩短每轮迭代重启推理进程的权重加载时间。

## 基础功能支持考量

作为推理框架，功能过多会导致代码臃肿、难以修改；功能过少又会导致 Agent 走弯路——两者都会拉低探索效率。**AgentInfer Vanilla 的取舍如下：**

### 原生内置功能

1. 默认采用 **CPU/GPU 异步重叠**执行模型，让 Agent 聚焦 GPU 侧工程与算子优化。
2. 默认开启 **Decode CUDA Graph**，为 Agent 提供清晰的图捕获参考；暂不内置复杂的 Prefill / 混合 Graph，留给 Agent 按目标模型与负载演进。
3. KV Cache 在 GPU 侧同时支持 vLLM 式统一 Block 池与 SGLang 式分离池（默认 vLLM 式统一池 + `CacheGroup` 抽象，便于适配混合/线性注意力）；CPU 侧缓存元数据使用 C++ 实现的 **SGLang 式 Radix Tree**，适配现代 Agentic 负载。
4. 投机采样已内置候选采样核与 Trace Replay 支持；GPU 侧前向与 draft 起草、多 token 返回及 CPU worker 协调留给 Agent 按目标模型实现。

### 面向 Agent 自我改进的功能

1. **RAM 与显存常驻权重缓存**：Host Weight Cache 在 RAM 中复用原始权重，Device Weight Cache 在 GPU 显存中复用已加载的各 rank 权重，大幅缩短每轮改动后重启服务的等待时间。[权重缓存用法](docs/weight_cache.md)
2. **固定轨迹回放（Trace Replay）**：使用相同 prompt 与输出 token 序列进行改动前后 A/B 压测，保留真实前向与 GPU 采样，便于精确比较延迟与吞吐。[Trace Replay 用法](docs/trace_replay.md)

### 待拓展功能

1. **PD 分离所需的 NIXL 基础组件**（开发中）。

## 开发与构建

本仓库所有组件代码与文档，Agent 均可按需修改。开发前建议阅读 [编程说明](docs/coding-guide.md)、[项目架构指导](docs/architecture-guide.md)，并按 [AGENTS.md](AGENTS.md) 进入各模块；新增后端请参考 [扩展指南](docs/extending.md)。

### 构建

准备 Python 3.11+（推荐 3.12，与 AgentInfer Team 对齐）、CMake 3.26+、Ninja、uv 和 libzmq 开发包。tokenizers-cpp 使用 [third_party/README.md](third_party/README.md) 指定的版本及依赖。通过 CMake `TOKENIZERS_DIR` 指定头文件和源码，`TOKENIZERS_LIBRARY_DIR` 可直接复用已有静态库。构建脚本接受 scikit-build-core 的 `CMAKE_ARGS`。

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

用记录好的 token 序列做固定输出压测，保留真实的前向和 GPU 采样。轨迹格式、压测配置和投机后端接入见 [Trace Replay](docs/trace_replay.md)。

### 权重缓存

两种缓存都在同一台 Linux 主机上使用，需要真实 checkpoint 和 GPU 依赖。配置好上述 checkpoint 路径后，从仓库根目录执行。以下每组命令分别在两个终端运行。

**Host weight cache** 将原始权重缓存在 RAM，服务启动时按当前并行配置切片并上传到 GPU，适合频繁调整切片和并行配置。

```bash
# 终端 1
mkdir -p tmp
TMPDIR="$PWD/tmp" .venv/bin/agent-infer-host-weight-cache serve \
  --socket "$PWD/tmp/hwc.sock" --checkpoint /absolute/path/Qwen3-0.6B

# 终端 2
CUDA_VISIBLE_DEVICES=0 HOST_WEIGHT_CACHE_SOCKET="$PWD/tmp/hwc.sock" \
  bash scripts/run.sh --config configs/runtime.yaml
```

**Device weight cache** 将各 rank 加载好的权重留在 GPU 显存，服务重启时通过 CUDA IPC 直接绑定。Device daemon 和服务使用相同的模型配置、DP/TP 和 GPU 次序。

```bash
# 终端 1
mkdir -p tmp
TMPDIR="$PWD/tmp" CUDA_VISIBLE_DEVICES=0 .venv/bin/agent-infer-device-weight-cache serve \
  --socket "$PWD/tmp/dwc.sock" --config configs/runtime.yaml

# 终端 2
CUDA_VISIBLE_DEVICES=0 DEVICE_WEIGHT_CACHE_SOCKET="$PWD/tmp/dwc.sock" \
  bash scripts/run.sh --config configs/runtime.yaml
```

查询状态、停止 daemon 和 TP2 示例见 [权重缓存](docs/weight_cache.md)。

### 验证

```bash
ctest --test-dir build/native --output-on-failure
.venv/bin/python -m pytest tests/python
```

ctest 覆盖缓存与调度器。真实 tokenizer 进程测试需安装 C++ 可执行文件并指定资产：

```bash
TEST_TOKENIZER=/absolute/path/tokenizer.json .venv/bin/python -m pytest tests/integration/test_workers.py
```

轻量 GPU 对照：先以 torchrun 单卡运行 `tests/correctness/vanilla_check.py`，再以两卡运行同一脚本，比较同步/异步、Transformers 参考和固定输入历史下的 TP 数值；每条序列仅生成 6 个 token。GPU 采样验证见 `tests/correctness/test_sampling.py`。
