# GLM-5.3 在 AgentInfer 上的部署结论

实测环境：8×H200（141 GiB/卡）、TP8、单节点、真实 FP8 checkpoint（703 GB / 88.3 GiB 每卡）。
本文只记录**实测过的结论**，推测另起一节标明。

## 一、推荐部署：TP8 单段

```yaml
tp_size: 8
page_size: 64          # deep_gemm 的分页 MQA logits 与 FlashMLA 都要求 64
cache_pool: token_major # DSA 需要按槽位直接索引 latent 行
cache_group_blocks: {glm53: 64}
```

理由：每卡 88.3 GiB（余量 53 GiB）、语义已逐 token 验证、前缀命中可用、热重载可降到 89 s。
其余三种并行方式在 8 卡上要么无收益要么装不下，见下。

## 二、各能力的实测结论

| 能力 | 实测数据 | 8 卡可用 |
|---|---|---|
| **TP8** | 权重 88.3 GiB/卡；真实续写 `The capital of France is → " Paris. Distance from Paris to Lyon is 392 km, while flying time"`；前缀命中 192/200 token | ✅ 唯一正向 |
| **热重载（host 缓存）** | 冷启动 900 s → 页缓存热 214 s → host 缓存 **89 s**（10.1×）；daemon 填充 563.9 s、锁页 755.6 GB | ✅ 有条件 |
| **device 权重缓存** | daemon 启动即 OOM：需 88.3 GiB 权重 + 88.3 GiB IPC 打包区 = 176.6 GiB > 141 GiB | ❌ 结构性不可行 |
| **PP2×TP4** | 两实例各 89.3 / 89.1 GiB，磁盘加载各约 78 s；首个 token 12089 与 TP8 单段一致；段边界往返 **387 ms/步** 而单段解码约 300 ms/步 | ⚠️ 串行净亏损 |
| **DCP2** | LSE 合并相对误差 6.7e-3（bf16 量级）；层内切分与整体一致 | ❌ 装不下（见下） |
| **MTP** | 长 prompt 接受率 **10/14 = 71.4%**；投机解码前向 **24→15 次**（-37.5%），墙钟 **13.4s vs 13.5s 基本持平** | ⚠️ 正确且中性 |

### 为什么 PP 与 DCP 的结论不同

这一条容易搞混，值得单独说明：

- **PP 切层**：每卡权重 = 总权重 ÷ 总卡数。TP4×PP2 = 8 卡，每卡仍 88 GiB，所以**装得下**。
- **DCP 只切 KV 与序列、不切权重**：每卡权重只由 TP 宽度决定。TP4×CP2 时每卡 175.9 GiB，**超过 141 GiB**；要 DCP 至少需要 TP8×CP2 = 16 卡。

### 为什么 PP 串行净亏损

段边界往返 387 ms/步（传输量仅约 100 KB，几乎全是序列化与握手），而单段解码本身约 300 ms/步。
即使把边界优化到近零，串行 PP 也不会有收益——它必须靠微批流水把边界藏在计算后面。
因此 **PP 的价值只在跨节点**（TP 宽度受 NVLink 域限制时，靠 PP 分摊层数），不是 8 卡单节点的优化项。

### MTP 当前是"中性"而非"负收益"

同一会话内连续测（24 token、约 60 token 的长 prompt）：

| 模式 | 主模型前向 | 墙钟 | 接受率 |
|---|---:|---:|---:|
| greedy | 24 次 | 13.5 s（562 ms/token） | — |
| spec | **15 次**（-37.5%） | **13.4 s**（557 ms/token） | **10/14 = 71.4%** |

前向次数确实少了很多，但墙钟基本持平——两行前向的额外开销 + MTP 层本身（一整层 256 专家 MoE）+ 历史 KV 预热，正好抵消了前向减少带来的节省。

早期用 12 token 短 prompt 测出的"973 vs 774 ms/token 变慢"是跨会话噪声（同一工作量三次测得 774/1272/1808 ms/token），不能作为结论。

**要让 MTP 真正变成正收益，需要先让 MoE 走分组 GEMM**：当前逐专家路径在 1~2 行时被 host 侧同步主导，恰好放大了投机解码最吃紧的小 batch 区间。这一点属于推测，尚未实测——`m_grouped_fp8_gemm_nt_contiguous` 的第一次尝试得到 rel=1.44 的错误结果后已回退。

### MTP 接受率的正确数字

| 场景 | 接受率 | 说明 |
|---|---|---|
| 5 token 短 prompt | 5/6 = 83.3% | 短 prompt 下一步候选更集中，**偏乐观** |
| 约 60 token 长 prompt | 10/14 = 71.4% | 更接近真实负载 |
| 长 prompt，不预热历史 KV | 9/14 = 64.3% | 与预热差 1 个样本，在噪声内 |

预热历史 KV 消除了"MTP 注意力读全零"这一实质缺陷，但实测收益很小（1/14 的差异不足以证明有效）。
71.4% 高于投机解码的经验门槛（约 60%），但余量不大。

## 三、已知缺陷

### 已修（第三轮审查后）

| 项 | 修法 |
|---|---|
| `weight_layout_version` 未随 `mtp.*` 新增键递增 | 升到 2。否则 device cache 会用同一 deployment_key 返回旧布局，`mtp_layer` 静默为 None |
| MTP 的 `carry` 默认 0 | 改为主层 full 层数（21）。否则 MTP 读写主层 0 的 index-K，覆盖其已写入的行 |
| `bind_cache` 漏绑 MTP 层 | MTP 的 latent 与 index-K/scale 一并绑定 |
| `merge_dcp` 缺 nan 清洗 | 与 SGLang 的 `cp_lse_ag_out_rs` 对齐，避免全 `-inf` 行产生 nan 进入残差流 |
| MTP 子加载白搬 embedding/lm_head | 加 `skip_shared`，省下约 3.5 GiB 峰值搬运 |
| `fill_visible` 对 `first_block == 0` 的隐式依赖 | 在 `cache_groups` 里显式写 `policy="full"` 并注明耦合 |
| 池里 `nbytes % shape[0] == 0` 恒真断言 | 撤销被上一行蕴含的不可达断言，注释说明该层由首维校验保证 |
| `extra_layers` 登记行被写进 raise 之后成死代码 | 移到 `mtp_layer is not None` 分支内无条件执行。**这是第四轮修复引入的回归** |
| MTP 存在性断言误伤 PP 头段 | 改为按 `owns_tail`（`end_layer >= num_hidden_layers`）判定 |
| 递归防护仅依赖 `include_mtp` 关键字 | 增加结构性守卫 `start_layer < num_hidden_layers` |
| `merge_dcp` 的 LSE 失败但 out 静默清零 | 两条有限性校验都改到 `GLM53_TRACE` 下，与同文件其它会强制同步的校验一致 |

### 未修（需要设计决策或硬件条件）

| 缺陷 | 影响 |
|---|---|
| **MTP 层的历史 KV 从未写入** | draft 的可见窗口覆盖全历史，但只有 draft 位置写过 → 历史读到全零。因此 63.6%/83.3% 只是**下界**，不能证明 MTP 层体完整工作 |
| `mla(slot_range=)` 返回元组 | 与层循环期望的张量不兼容，DCP 在生产路径**不可达**，仅测试可用 |
| 池的 `initialized` 字段无人消费 | 页复用后读到的是**有限但错误**的旧值，比 NaN 更难查 |
| `_sparse_mla` 逐行同步（已按行数自适应） | prefill 路径改为布尔掩码，等价性已验证但**提速未证实**（本机为共享环境，解码延迟噪声 774~1808 ms/token，无法做可信 A/B） |
| PP 每段各分配全量缓存 | 两实例各约 400 MB/段，真实预算下就是 2× |
| host 缓存 daemon 不抗客户端断连 | 客户端正常结束会话时 daemon 会在工作线程抛 `ConnectionResetError` 并退出（锁页 756 GB 归零）。推理侧崩一次就会连带它，89 s 收益退回 214 s |

## 四、前缀缓存的匹配粒度

`CacheManager::match` 只按**整块**匹配，且 `matched` 对齐到 `lcm(1, block_tokens) = 64`。
因此：

- prompt 必须超过 64 token 才可能命中
- 命中量永远是 64 的倍数，**不支持半块复用**（SGLang 的 radix cache 支持未对齐前缀，这是两者的实质差异）

实测 200 token 的请求第二轮首批只剩 8 token，即命中 3 个整块（192 token）。

## 五、数值正确性的证据链

| 层次 | 证据 |
|---|---|
| 单算子 | 13 项组件校验：块 scale 方向、kv_b 按头拆分、fp8 线性层、MLA 吸收、DSA 打分与 top-k、MoE、完整前向、PP 段切分、DCP 合并与层内切分、缩配加载 |
| 端到端 | 真实权重续写语义正确；两条独立路径（裸张量缓存 / Engine 池+调度器）输出**逐 token 相同** |
| 交叉验证 | PP2×TP4 与 TP8 单段首个 token 相同（12089）；MTP 投机解码输出与 greedy 逐 token 相同 |

## 六、排查过程中值得记住的两个教训

1. **先做最小实验再写实现**。PP 我连续 8 轮没解决，直到用 30 秒的最小实验发现"单作业内切 NCCL 子组在本环境不可用"，随后改双实例一轮成功。DCP 一开始就按这个顺序做，一轮拿到结果。
2. **异步设备断言会指错地方**。一次 `index out of bounds` 拖到 `flashinfer.rmsnorm` 才同步暴露，栈顶完全误导；用 `CUDA_LAUNCH_BLOCKING=1` 或在可疑点加同步才能定位。同理，"加同步就正常"往往指向**测试侧的读取竞争**，而不是模型 bug。

## 七、审查教训：修复本身需要被再审

五轮 agent team 审查里，后三轮发现的都是**前一轮修复引入的新问题**：

| 轮次 | 发现 | 来源 |
|---|---|---|
| 第三轮 | 审查 MTP/DCP/池/Engine 上下文 | 从未审过的新代码 |
| 第四轮 | 断言写进永真条件、PP 尾段静默不加载 MTP、递归导致 OOM | **第三轮修复引入** |
| 第五轮 | `extra_layers` 登记成死代码、PP 头段启动即崩 | **第四轮修复引入** |

其中"断言写在永真条件里"这一类错误出现了**两次**（第四轮修掉了第三轮的同类问题，第五轮又新引入一处）。规律是：改动越靠近装配与断言这类"元逻辑"，越容易自伤，因为它们的正确性无法被常规数值测试发现。

另一条具体教训：**第四轮我报告"MTP 权重 37 项通过"，但那只验证了 `load_mtp_weights` 本身，没有覆盖装配后的 `extra_layers`**，导致死代码回归被漏掉。验证必须覆盖到实际使用路径——最终改用"投机解码端到端跑通"才证实修好。

## 八、最终验证状态

| 验证项 | 结果 |
|---|---|
| 组件校验 13 项 | 全部通过 |
| Engine 级测试（合成权重） | 槽位分配 / 可见窗口 / 多请求隔离 / 正常结束 通过 |
| Engine 级测试（真实权重） | 长 prompt 前缀命中 200 → 8 行 |
| 真实权重生成 | `The capital of France is → " Paris. Distance from Paris to Lyon is 392 km, while flying time"` |
| MTP 投机解码 | 12 token、主模型前向 7 次、接受率 5/6、输出与 greedy 逐 token 一致 |
| PP2×TP4 | 两段构造正常、首个 token 12089 与 TP8 单段一致 |
| DCP 合并 | 两路 LSE 合并与层内切分均与整体计算一致（相对误差 6.7e-3） |

### 最终回归（一次性连跑）

| # | 项目 | 结果 |
|---|---|---|
| 1 | 组件校验（13 项） | 全部通过 |
| 2 | Engine 级（合成权重） | 长 prompt 200 → 8 行；四项不变式通过 |
| 3 | Engine 级（真实权重 + 生成） | ` Paris. Distance from Paris to Lyon is 392 km, while flying time` |
| 4 | MTP 投机解码 | 12 token、前向 7 次、接受率 5/6、与 greedy 逐 token 一致 |

提交：`feat/glm53-serving` 分支（本地，共 41 个提交）。
