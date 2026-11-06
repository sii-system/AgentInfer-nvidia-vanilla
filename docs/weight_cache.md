# IPC 权重缓存

utils/weight_cache 是可独立使用的 Linux/CUDA 工具。daemon 将 safetensors 保存在 memfd RAM 中，锁页并注册 CUDA host memory，经 CUDA IPC 写入客户端分配的 GPU Tensor。模型决定切片和最终布局，工具不导入模型或 runtime。

安装 gpu 可选依赖后，在工程根目录执行；checkpoint 使用真实绝对路径：

```bash
mkdir -p tmp
export TMPDIR="$PWD/tmp"
export WEIGHT_CACHE_SOCKET="$PWD/tmp/wc.sock"
.venv/bin/agent-infer-weight-cache serve --socket "$WEIGHT_CACHE_SOCKET" --checkpoint /absolute/path/checkpoint
.venv/bin/agent-infer-weight-cache status --socket "$WEIGHT_CACHE_SOCKET"
```

模型通过 models/checkpoint_loader.open_checkpoint_loader 打开加载器。未设置 WEIGHT_CACHE_SOCKET 时读取磁盘，设置后连接指定 daemon，连接失败直接报错。validate 校验形状和 safetensors dtype 名称，cuda 返回完整 Tensor 或二维行列切片，copy 写入调用方 Tensor；省略 dtype 表时按 BF16 校验。

客户端提供 allocation 句柄、offset、shape/stride 和源切片。daemon 按设备 UUID 匹配 GPU，上传后用事件建立调用方消费流依赖。关闭会话前完成相关传输，已加载权重由调用方继续持有；rank 重启可复用 daemon 原始数据和 host 注册。

当前支持默认 cudaMalloc backing 的 PyTorch allocator、连续目标及二维带行 stride 的目标；不做 dtype 转换。socket 路径需短于 Unix socket 上限。停止 daemon 前关闭全部加载会话：

```bash
.venv/bin/agent-infer-weight-cache stop --socket "$WEIGHT_CACHE_SOCKET"
```

真实 IPC 验证脚本为 tests/integration/weight_cache_smoke.py，需两张空闲 GPU，并设置 TEST_CHECKPOINT 指向含 BF16 与 FP8 二维权重的 indexed safetensors 目录。脚本从真实权重取小切片，验证上传、目标 stride、并发客户端和重连，产物放 tmp/weight-cache-utils/。
