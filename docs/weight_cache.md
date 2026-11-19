# 权重缓存

Host daemon 在锁页 RAM 中保存原始 safetensors，适合迭代切片和并行配置。Device daemon 在 GPU 的 HBM 中保存模型加载好的各 rank 权重，适合固定配置下反复重启推理进程。两种工具在同一 Linux 主机上使用 CUDA IPC，需要安装 gpu 可选依赖。

## Host cache

Host daemon 将原始权重放入 memfd，注册 CUDA host memory，经 CUDA IPC 写入 rank 分配的 GPU Tensor。模型负责切片和最终布局。

```bash
mkdir -p tmp
export TMPDIR="$PWD/tmp"
export HOST_WEIGHT_CACHE_SOCKET="$PWD/tmp/hwc.sock"
.venv/bin/agent-infer-host-weight-cache serve --socket "$HOST_WEIGHT_CACHE_SOCKET" --checkpoint /absolute/path/checkpoint
```

模型通过 `open_checkpoint_loader()` 选择磁盘或 `HOST_WEIGHT_CACHE_SOCKET` 指定的 host daemon。加载器支持完整 Tensor、二维切片和连续或二维带行 stride 的目标。上传流用事件建立消费依赖，加载会话结束后 GPU Tensor 由 rank 继续持有。

Host CLI 另有 `status` 和 `stop`，使用同一 socket。停止 host daemon 前关闭全部加载会话。

## Device cache

为模型配置填写真实 checkpoint 路径。Device daemon 和推理服务使用同一份配置、DP/TP 和 GPU 次序。以下以 TP2 为例，分别在独立终端运行：

```bash
mkdir -p tmp
export TMPDIR="$PWD/tmp"
CUDA_VISIBLE_DEVICES=0,1 .venv/bin/agent-infer-device-weight-cache serve \
  --socket "$PWD/tmp/dwc.sock" --config configs/runtime.yaml --tp-size 2
```

```bash
CUDA_VISIBLE_DEVICES=0,1 DEVICE_WEIGHT_CACHE_SOCKET="$PWD/tmp/dwc.sock" \
  bash scripts/run.sh --config configs/runtime.yaml --tp-size 2
```

如果首次预加载也要使用 host cache，在启动 device daemon 的环境中设置 `HOST_WEIGHT_CACHE_SOCKET`。Device daemon 调用模型的 `load_weights(config, rank, world)`，每张 GPU 生成一块包含最终权重的 IPC allocation。预加载时需留足模型加载和打包到 IPC allocation 的临时显存。Rank 校验模型配置、布局版本、TP 分片和 GPU UUID 后打开这块 allocation，直接绑定 Tensor。配置不匹配时启动报错。

自定义模型可用 `--model-class package.module:Model` 指定入口。模型声明 `weight_layout_version`，返回由名称索引的连续 GPU Tensor，并在构造时绑定传入的 `weights`。Device cache 工具接收加载函数，模型负责切片、打包和权重别名。

权重和配置在 device daemon 存活期间按只读使用。同一路径替换 checkpoint、改变模型权重布局或调整部署后，退出 rank 并重启 device daemon。Device daemon 使用 Linux pidfd 跟踪异常退出的 rank，所有 rank 退出后仍保持 HBM 常驻。GPU 和驱动复位会使当前 CUDA IPC 映射失效。

```bash
.venv/bin/agent-infer-device-weight-cache status --socket "$PWD/tmp/dwc.sock"
.venv/bin/agent-infer-device-weight-cache stop --socket "$PWD/tmp/dwc.sock"
```

## 验证

使用真实 Qwen3-0.6B 权重，在空闲 GPU 上按 TP1 和 TP2 分别运行。脚本比较普通加载和 IPC 加载的权重与 logits，按 GPU UUID 观测显存增量和回收，检查配置校验、rank 崩溃及重连，并记录加载耗时。

```bash
export TMPDIR="$PWD/tmp"
CUDA_VISIBLE_DEVICES=0 .venv/bin/python tests/integration/device_weight_cache_smoke.py /absolute/path/Qwen3-0.6B
CUDA_VISIBLE_DEVICES=0,1 .venv/bin/python tests/integration/device_weight_cache_smoke.py /absolute/path/Qwen3-0.6B --tp-size 2
```

Host cache 验证用 `tests/integration/host_weight_cache_smoke.py`，需要两张空闲 GPU。将 `TEST_CHECKPOINT` 指向含 BF16 与 FP8 二维权重的 indexed safetensors 目录。脚本用真实权重切片验证上传、目标 stride、并发客户端和重连。
