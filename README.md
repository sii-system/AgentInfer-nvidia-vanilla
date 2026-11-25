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

3. **支持 host 和 device 两种权重缓存**，缩短迭代时重启推理进程的权重加载时间。

## 基础功能支持考量

作为推理框架，会有各种对功能的支持

功能支持多会导致项目臃肿且难以拓展与更改；但功能支持少会导致Agent容易走多弯路；俩者都会导致探索效率低下。

**AgentinferVanilla的考量：**

### 原生拥有功能：

1. 默认使用Deepinfer式的**CPU、GPU异步重叠**，让Agent多关注在GPU侧的工程优化

2. 支持**decode cuda graph且默认开启**。为Agent提供cuda graph的实现参考，但不实现prefill及混合graph以避免项目复杂度，转而让Agent去实现

3. kvcache方面，在GPU侧同时支持vllm式的统一式block池和sglang式的分离池，受vllm启发支持cachegroup且默认使用vllm式统一池，为特殊与混合注意力的高效实现打下基础；

   在CPU侧的cache元数据维护使用SGlang式radixtree并以C++实现，适应现代agentic负载需求

4. 投机采样，已实现候选采样相关的内核与投机采样trace replay的支持；但是gpu端核心前向与draft起草、engine返回多token、cpu端的worker协调等仍需agent开发完成

### 面向Agent自我改进的功能：

1. **RAM 与显存常驻权重缓存。** Host weight cache 在 RAM 中复用原始权重，device weight cache 在 GPU 显存中复用已加载的各 rank 权重，缩短 Agent 每轮改动后重启服务的等待时间。 [权重缓存用法](docs/weight_cache.md)

2. **固定轨迹回放（Trace Replay）。** 用相同的 prompt 和输出 token 序列对改动前后做 A/B 压测，保留真实的模型前向和 GPU 采样，便于比较延迟与吞吐。 [Trace Replay 用法](docs/trace_replay.md)

### 待拓展支持的功能：

1. **pd分离所必需的nixl基础组件**。当前正在开发中。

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
