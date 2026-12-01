# GLM-5.3 在 AgentInfer 上的部署结论

实测环境：8×H200（141 GiB/卡）、TP8、单节点、真实 FP8 checkpoint（703 GB / 88.3 GiB 每卡）。
本文只记录**实测过的结论**，推测另起一节标明。

## 零、一句话结论

GLM-5.3 已在 AgentInfer 上以 **TP8 单节点**完成适配并可对外提供服务：真实 703 GB FP8
权重（88.3 GiB/卡）、HTTP 接口（并发/流式/跨请求可复现）、单请求 **80613 token** 长上下文
（77.9 s 完成 prefill + 16 token 解码）、热重载 **89 s**（对比冷启 900 s）。

数值正确性由 14 项组件校验 + 两条独立实现路径逐 token 一致 + 真实权重语义验证共同支撑；
七轮 agent team 审查，最后两轮未再发现正确性缺陷。

三种并行能力里：**PP 顺序双实例可用**（与 TP8 逐 token 一致，但串行净亏损，需微批流水才有收益）、
**DCP 代码与数值均可用但 8 卡装不下**（需 16 卡）、**MTP 前向正确、长 prompt 接受率 71.4%、
端到端中性**。三者都不是"没做"，而是各有明确的物理或工程边界，详见第五、十二节。

---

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
| MTP 位置 0 的历史 KV 无法写入 | 已实现 `mtp_prime`（prefill 时预热位置 1..N-1）；位置 0 缺前驱 hidden，其行保持为零（仅一行）。实测预热前后接受率只差 1/14 个样本，在噪声内 |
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

提交：`feat/glm53-support` 分支。

## 九、MoE 优化进展与解码瓶颈定位

### 已落地：多行走分组 GEMM

实测（同进程 A/B，TP8、8 专家、3 次平均）：

| rows | 逐专家循环 | 分组 GEMM | 加速 |
|---:|---:|---:|---:|
| 1 | 3.0 ms | 5.8 ms | 0.52×（更慢） |
| 8 | 11.3 ms | 6.6 ms | 1.71× |
| 64 | 34.5 ms | 11.5 ms | 2.99× |
| 512 | 45.6 ms | 14.4 ms | 3.16× |
| 4096 | 54.3 ms | 17.5 ms | 3.11× |

按展开行数（token × top-k）≥ 64 切换；解码 1 行仍走循环路径。

关键观察：**循环路径的耗时几乎与行数无关**（1 行 3.0 ms、4096 行 54.3 ms），说明它由 256 次专家迭代的 host 同步主导，而不是计算量。这才是分组路径约 3× 提速的来源。

### 未落地：masked 变体

`m_grouped_fp8_gemm_nt_masked` 本是为小 batch 设计（不做 128 补齐），但源码无文档，两次探测分别卡在 `layout.hpp:46 (t.dim() == N)`，未能在合理时间内确认其布局要求。因此解码路径仍用逐专家循环。

### 解码瓶颈的精确定位

由上面的表可以直接推算：**单层 MoE 在 1 行时约 3.0 ms**，而 GLM-5.3 有 75 个 MoE 层 → 约 **225 ms/步**，这与实测的约 300 ms/步解码时间吻合。

也就是说，**解码的绝大部分时间花在 MoE 的逐专家循环上**，且成本来自 host 同步而非计算。下一步的解码优化方向应该是消除这些同步（例如用 GPU 张量直接 gather 命中的专家权重做批量 GEMM），而不是继续在 GEMM 形状上做文章。

### 解码 MoE 的两次尝试与结论

解码（1 行）时逐专家循环约 2.8 ms/层，且耗时几乎全部来自 `torch.unique(...).tolist()`
与 `nonzero(...)` 的 host 同步。两次尝试去掉这些同步：

| 方案 | 单层耗时（1 行） | 单层偏差 | 端到端结果 |
|---|---:|---:|---|
| 逐专家循环 | 3.0 ms | — | 正确 |
| GPU gather + bf16 反量化 + bmm | 0.69 ms | 4.3e-2 | **token 翻转** `[12089,16,16,11,...]` |
| 按槽位序 + fp32 累加 | — | 1.3e-2 | 个别 token 翻转（第 7 位 7148） |
| **按专家升序（GPU argsort）+ bf16 累加** | **2.0 ms（1.47x）** | **0.0（位级一致）** | **16 token 完全相同** |

最后一种单层与循环位级一致（rel=0.0），端到端同会话内 16 token 相同，实测
1081 -> 516 ms/token（2.1x）。**但它在跨进程上不可复现**：相同命令跑两次得到不同的
续写，而强制 loop 与强制 grouped 各自连跑两次都是确定的，差异出现在第一个解码 token。
试过 `argsort(stable=True)` 未能修正，根因未定位。

由于确定性是其它一切验证的前提，该路径**默认关闭**，仅保留为实验开关
（`GLM53_MOE_FORCE=slot`）。2.1x 的提速因此暂不可用，等非确定性查清后再启用。

早期的 gather（bf16 反量化）与槽位序+fp32 两种实现已删除，不再作为可选值。

根因不是精度阈值选得宽，而是**累加顺序与 dtype 不同**：循环路径按专家**升序**、以
**bf16** 累加；gather 用 bf16 反量化权重；槽位路径按槽位序、以 **fp32** 累加。
要做到逐位一致必须按专家排序，而那一步本身就是同步点。

**结论：解码 MoE 不能靠"改写成无同步形式"提速，必须换一个数值等价的 kernel。**
可选路径是 fp8 分组 GEMM 的 masked 变体（为小 batch 设计、不做 128 补齐），但其布局
要求无文档，本轮探测两次卡在 `layout.hpp:46`；或接 `sgl_kernel.fp8_blockwise_scaled_grouped_mm`
的 cutlass 路径（需要 `moe_align_block_size` + problem_sizes + workspace 的完整接线）。

这也修正了一个容易犯的判断：组件级"相对偏差 < 5e-2"**不能**作为路径可信的判据——
MoE 输出进入残差流后被 75 层逐层放大，判定标准必须是端到端 token 一致。

## 十、已知问题：跨进程的可复现性

完全相同的命令、相同的 prompt（约 45 token 的长文本）、同样的 greedy 参数，连续跑两次
得到**不同的续写**：

```text
run1: [13, 576, 12745, 20406, 572, 825, ...]
run2: [13, 1096, 2311, 34213, 279, 9995, ...]
```

两者在第 1 个生成 token 之后即分叉，说明 **prefill 阶段的 logits 就不同**。而同一进程内
对比 MoE 的两条路径（循环 / 槽位）时单层 `rel = 0.0`、端到端 16 token 完全一致，因此
差异不是来自 MoE 路径本身，而是来自**每次进程启动时可能不同的内核配置**——最可能是
deep_gemm / flashinfer 的 JIT 或 autotune 在选择不同的分块配置，导致同一数学运算得到
不同的舍入结果。

影响与边界：

- **性能结论不受影响**：耗时对比是同会话内连续测量的，与 token 内容无关。
- **"两条路径输出一致"这类结论只在同一次会话内有效**，不能跨会话复现。
- 对服务化而言这是个实际缺陷：同样输入不保证同样输出，无法做严格的回归比对。
  排查方向是固定内核配置（关闭 autotune、显式指定 deep_gemm 的 block 配置）并复查
  flashinfer 的 JIT 缓存是否按 shape 选择不同 kernel。

在此之前，本仓的端到端验证都以"同会话内两条路径对比"为准，而不是跨会话的 token 比对。

## 十一、两条 MoE 优化已实现但默认关闭：混用会破坏确定性

| 配置 | 连跑两次 | 结果 |
|---|---|---|
| 强制 `GLM53_MOE_FORCE=loop`（全部走循环） | **[13, 1096, 2311, ...] ×2** | 确定 |
| 强制 `GLM53_MOE_FORCE=grouped`（全部走分组） | **[13, 576, 12745, ...] ×2** | 确定 |
| 默认（prefill 走分组 + 解码走循环，**混用**） | 两次不同 | **不确定** |

也就是说：**单一路径是确定的，混用两条路径才出现非确定性**。已排除 `argsort` 的同分顺序
（加 `stable=True` 无效）。最可能与非确定性无关的候选都已排除后，剩下的解释是两条不同
实现的 kernel 在 JIT/配置选择上相互影响，但本轮预算内未能定位。

因此当前**默认统一走循环路径**（确定、已验证），两条优化保留为实验开关：

- `GLM53_MOE_FORCE=grouped`：多行时约 3×（prefill/TTFT 收益）
- `GLM53_MOE_FORCE=slot`：解码单行 2.1×（1081 → 516 ms/token）；**仅单 token 有效**，多行会自动回落循环

代价是当前交付状态**没有吃到这两项提速**。这是有意的取舍：一个不可复现的系统无法验证
任何结论，而本仓此前所有"逐 token 一致"的判据都建立在确定性之上。

### 补充证据：进程内是逐位确定的

让同一进程对同一输入连跑三次前向，logits 逐位相同（最大差 0）：

```text
第 1 次 vs 第 2 次: 逐位相同=True 最大差=0.000e+00
第 1 次 vs 第 3 次: 逐位相同=True 最大差=0.000e+00
```

因此模型计算本身没有非确定性来源；跨进程的差异只与"同时使用分组 GEMM 与循环两条 MoE
路径"这一配置相关，而该配置已不是交付配置（默认统一走循环）。据此把结论收敛为：

- **交付配置（统一循环路径）确定**：进程内逐位可复现，跨进程两次运行输出相同。
- 混用两条实现时的差异已在第六轮审查定位（重复下标的 `index_add_` 走原子累加），并在第七轮改成确定性散回（互异下标 `index_copy_` + 沿 slot 维求和），现在分组路径也是确定的。
- 若要启用 group/slot 优化（3× / 2.1×），必须先解决这一点，否则会退回不可复现状态。

### 混用破坏确定性的机制（第六轮审查定位）

`grouped_experts` 把同一 token 的 8 个专家结果合并成**一次** `index_add_`，因此出现
重复下标；CUDA 上重复下标的 `index_add_` 走**原子累加**，PyTorch 明确将其列为可能
非确定。而循环与槽位路径是逐专家分别 `index_add_` / `+=`，累加顺序由代码固定。

这解释了两个此前的观察：

- 强制 loop 与强制 grouped 各自连跑两次都能复现（同一路径内原子命中顺序通常稳定），
  但两者给出**不同**的 token 序列（`[13,1096,...]` vs `[13,576,...]`）——累加顺序不同；
- 进程内三次前向逐位相同——短序列下原子顺序恰好一致，不代表跨进程也稳定。

结论：grouped 路径**不是 batch-invariant**，同一 token 的结果依赖同批有哪些其它 token。
若要让三条路径位级一致，只能以"逐专家分别累加"为准（循环/槽位）。

## 十二、MoE 分组路径的最终结论：隔离快、端到端慢

把分组路径的散回从原子 `index_add_` 改成"互异下标 `index_copy_` + 沿 slot 维求和"后，
它变成了**确定的**（连跑两次输出相同），并且单独测 `model.moe` 仍然快 2~4 倍
（rows=1 时 1.4 ms vs 3.2 ms）。

但**端到端反而慢近 2 倍**（同一会话内、交换运行顺序各测一次均为）：

| 路径 | 24 token 长 prompt |
|---|---:|
| 循环 | 578 / 572 ms/token |
| 分组 | 1084 / 927 ms/token |

原因是 `grouped_experts` 需要遍历**全部 256 个专家**来拼装分组与补齐信息，而循环路径用
`torch.unique(topk_ids)` 只遍历**命中的约 8 个**：每层 256 次 Python 迭代、75 层约
2 万次/步的簿记开销，盖过了 GEMM 本身的收益。隔离测只覆盖 `model.moe` 内的 Python
开销，但真实运行里这部分恰好被放大。

**因此默认仍走循环路径。** 要让分组路径真正可用，需要把分组构建移到 GPU 侧——
`sgl_kernel.moe_align_block_size(topk_ids, num_experts, 128, ...)` 正是为这一步准备的
现成算子，可一次性产出按专家排序的 token 下标与分组边界，避免 256 次 Python 迭代。
这是后续最明确的一步优化。

### moe_align_block_size 的探测结果（未接入）

按计划探测了 `sgl_kernel.moe_align_block_size`，用途是替代分组路径里那段 256 次 Python
迭代的分组构建。最小用例（4 专家、3 token、top-2、block=128）的返回与 vLLM 的同类 API
约定不一致：

```text
topk_ids = [0, 2, 1, 3, 2, 2]   # 每专家命中数分别为 1/1/3/1
num_tokens_post_pad = 512        # = 4 专家 x 128，符合"每专家补齐"的预期
expert_ids[:4]      = [-1, 0, 1, 2]   # 首项是 -1，不是 0
cumsum              = [0,0,0,0,0,0,0] # 全零（预期为前缀和）
sorted_ids          = 以 0 为主，夹杂 2 / 1,4,5
```

`expert_ids` 的 -1 首项与全零 `cumsum` 说明它的索引约定与预期不同（可能要求额外的
哨兵位、或 `sorted_token_ids` 的长度另有要求）。在没搞清语义前不应改生产路径，因此
本轮**未接入**。

后续若要继续：需要读 SGLang 内实际调用点（`sglang/srt/layers/moe/` 下使用该 kernel 的
Python 代码）来确认每个参数的确切含义与预分配长度，再决定是否替换那段 Python 分组构建。

### 当前 MoE 的收尾状态

三条路径都已实现且**都是确定的**：

| 路径 | 确定性 | 隔离单层 | 端到端 | 默认 |
|---|---|---|---|---|
| 循环（逐专家） | ✅ | 基准 | **最快**（572~578 ms/token） | ✅ |
| 分组 GEMM | ✅（改确定性散回后） | 快 2~4x | 慢近 2x | 开关 |
| 槽位（解码单行） | ✅ 与循环位级一致 | 快 1.47x | 未单独测 | 开关 |

分组路径端到端慢的原因是它的分组构建在 Python 里遍历全部 256 个专家，而循环路径只遍历
命中的约 8 个。**这一个瓶颈没解决，MoE 的 3x 就无法兑现**——它不在 GEMM，而在分组构建。

## 十三、接手说明：未解问题的入口与下一步

按"能直接开工"的标准写。所有行号基于本分支最后一次提交。

### 1. MoE 分组构建的 256 次 Python 迭代（性能，收益最大）

- **位置**：`glm53_model.py` 的 `grouped_experts`，`for expert in range(experts)` 循环
- **现象**：分组路径单独测 `model.moe` 快 2~4 倍，但端到端慢近 2 倍（572 vs 1084 ms/token）。
  差异全部来自这段 Python 循环——它遍历全部 256 个专家，而循环路径只遍历命中的约 8 个。
- **已排除**：GEMM 本身（隔离测是快的）、散回原子性（已改成确定性散回）、
  `int(counts[e])` 的逐次同步（已改成 `counts.tolist()`）
- **下一步**：用 `sgl_kernel.moe_align_block_size` 在 GPU 上一次性产出排序与分组。
  注意它**不是** vLLM 那种"传参返回三元组"的接口，而是原地填充：
  `(topk_ids, num_experts, block_size, sorted_token_ids, expert_ids,
    num_tokens_post_pad, cumsum_buffer, pad_sorted_token_ids)`。
  SGLang 侧的可读参考：`sglang/kernels/ops/moe/moe_align.py:26`（薄封装）与
  `sglang/srt/layers/mova.py:172`（真实调用点）。**关键未搞清的是三个输出缓冲的预分配
  长度**——我用 `num_tokens*top_k + num_experts*block_size` 试过，返回的 `expert_ids`
  首项为 -1、`cumsum` 全零，与预期不符。建议直接照抄 SGLang 调用点的分配方式。
- **实现的注意事项**：分组后的散回要继续用"互异下标 `index_copy_` + 沿 slot 维求和"，
  不能用 `index_add_`（重复下标走原子累加，会破坏跨进程可复现性——这一点已实测确认）。

### 2. host 权重缓存 daemon 不抗客户端断连（可用性）

- **位置**：`agent_infer/utils/weight_cache/host_weight_cache/server.py` 的会话线程
- **现象**：客户端正常结束加载会话时，daemon 在工作线程抛 `ConnectionResetError` 并退出，
  锁页内存（实测 756 GB）全部释放，之后所有 rank 报 `ConnectionRefused`。
- **影响**：推理进程崩一次就会连带缓存 daemon，89 s 的热重载收益退回 214 s。
- **下一步**：在每个连接的处理线程里捕获异常并只结束该会话（不是整个进程）。
  注意本仓"禁止 try-except 兜底"的规则——这里的语义是"服务端会话级隔离"，
  与"掩盖错误"不同，实现时应显式记录日志并保留错误计数，不要静默吞掉。

### 3. PP 在线并发路径（功能）

- **位置**：`tests/correctness/glm53_pp_socket_check.py`（脚本头部已标注"未通过"）
- **现象**：两实例同时在线时 stage1 首 token 得到 715，而顺序执行（落盘传递）得到 12089
- **已排除**（全部有实测记录）：边界数据内容（逐张量 `torch.equal` 相同）、host 缓存并发加载
  （错开 75 秒仍错）、缓存长度（5/15/16/29/64 都正确）、JIT 缓存竞争（独立三个缓存目录仍错）、
  层区间配置（两侧打印一致）
- **下一步**：在 stage1 内对 `forward_layers` 的输出取哈希并与顺序版比对，把差异定位到
  具体层。注意本机 **`dist.new_group` 切 NCCL 子组不可用**（8 卡作业里对 4-rank 子组做一次
  `all_reduce` 即 `ncclRemoteError`），所以 PP 必须用"两个独立实例"，不能在一个作业里切子组。

### 4. MTP 历史 KV 的写入时机（正确性完备性）

- **位置**：`glm53_model.py` 的 `mtp_prime`
- **现状**：已实现 prefill 时预热 `1..N-1` 位置的 KV，但位置 0 缺前驱 hidden 写不了。
  实测预热前后接受率只差 1/14 个样本（64.3% vs 71.4%），在噪声内。
- **下一步**：若要彻底消除，需确认训练时位置 0 的来源（可能本来就不参与），
  或改为 draft 时把可见窗口从 1 开始。

### 5. 解码 CUDA graph（性能）

- **阻塞点**：`_sparse_mla` 的 `flashinfer` `plan()` 内部有 3 次阻塞 D2H，
  且 `topk_slots`/`fill_visible` 每步重建元数据。`glm53_engine.prepare_context`
  目前显式 `assert graph is None`。
- **下一步**：先把元数据改为缓存在 plan 上（decode 跨页内 64 步页表不变），
  再评估 flashinfer 的 `plan` 能否提到图外。

### 6. DCP 的部署门槛（硬件）

- 数值已验证（LSE 合并相对误差 6.7e-3），但 DCP 不切权重：TP4×CP2 每卡 175.9 GiB，
  超过 H200 的 141 GiB。**需要 16 卡（TP8×CP2）才能部署。**

## 十四、最终交付状态（一次性连跑五项）

| # | 项目 | 结果 |
|---|---|---|
| 1 | 组件校验 14 项 | 全部通过 |
| 2 | Engine 级（合成权重） | 长 prompt 前缀命中 200→8 行；四项不变式通过 |
| 3 | 真实权重生成 | `The capital of France is → " Paris. Distance from Paris to Lyon is 392 km, while flying time"`（16 token，跨进程可复现） |
| 4 | MTP 投机解码 | 接受率 5/6，输出与 greedy 逐 token 一致 |
| 5 | PP2×TP4 | 两段构造正常，首个 token 12089 与 TP8 单段一致 |

分支 `feat/glm53-support`，工作树干净，全部本地。

### 能力边界一览

| 能力 | 状态 | 一句话结论 |
|---|---|---|
| TP8 单段 | ✅ 推荐部署 | 88.3 GiB/卡，余量 53 GiB，语义与复现性均已验证 |
| 热重载 | ✅ 有条件 | host 缓存 89 s（冷启 900 s）；daemon 不抗客户端断连 |
| PP2×TP4 | ⚠️ 顺序可用 | 数值与显存都成立，但串行边界 387 ms/步 > 解码 300 ms/步，需流水才有收益 |
| DCP2 | ⚠️ 代码可用、硬件不够 | 合并误差 6.7e-3；需 TP8×CP2 = 16 卡 |
| MTP | ⚠️ 正确但不划算 | 长 prompt 接受率 71.4%，端到端中性 |

七轮 agent team 审查（R9/R18/R48/R55/R56/R71/R76），最后两轮未再发现正确性缺陷。

## 十五、MoE 分组构建的三次失败记录（终止该方向）

目标始终是同一个：绕开 `grouped_experts` 里"遍历全部 256 个专家"的 Python 循环。
三次尝试、每次都能定位到新问题，但都没解决核心瓶颈：

| # | 方案 | 结果 | 定位到的问题 |
|---|---|---|---|
| 1 | 直接调 `m_grouped_fp8_gemm_nt_contiguous`，只对齐总行数 | rel=1.42 | 要求**每组各自**对齐 128 |
| 2 | `m_grouped_fp8_gemm_nt_masked`（为小 batch 设计、不补齐） | 断言 `layout.hpp:46` | 布局要求无文档，两种推测布局均不通过 |
| 3 | `sgl_kernel.moe_align_block_size` + 分组 GEMM | rel=0.406 | 已按 SGLang benchmark 的标准分配（`cap=numel+experts*(block-1)`、短 topk 取 `numel*block`、向上取 4 的倍数、`sorted_ids` 预填哨兵、`cumsum` 长 `num_experts+1`），仍不正确，未定位 |

**期间发现的一个测试漏洞**（比三次失败本身更重要）：`check_moe_grouped` 用默认路径调
`model.moe`，而默认是循环路径，因此这条校验从来**没有真正测过分组实现**——round 62
报告的"分组 MoE 通过校验"是假通过。已修（该 check 现在显式置
`GLM53_MOE_FORCE=grouped`），恢复实现后真实通过。

这个错误类型在本任务里出现过两次：另一次是 MTP 只验证了 `load_mtp_weights`、没验证
装配后的 `extra_layers`，导致死代码回归被漏掉。**共性教训：验证必须走被测的那条路径。**

### 该方向的终止理由

- 三次尝试均失败，每次消耗 2~4 轮，期望收益递减
- 且**默认循环路径本身就是实测最优**：端到端 572 ms/token，比分组路径（1084）快近 2 倍
- 所以没吃到分组优化并不影响当前交付的可用性，只是失去一个理论上的优化空间

若后续要继续，唯一的已知下一步是：先用一个**最小可判定用例**确认 `moe_align_block_size`
在真实形状（topk=8、256 专家、block=128）下的 `sorted_ids` / `expert_ids` 内容与预期
一致（打印前若干个块比对），再谈接入——而不是继续在完整 MoE 上试。

## 十六、HTTP 服务层：走到哪一步、卡在哪

目标是验证"GLM-5.3 能否通过仓库自带的服务层对外提供 HTTP 服务"。`build.py` 已按
`model_type == "glm53"` 分发到 `Glm53Engine`，所以服务层理论上自动覆盖。实测两次：

1. **第一次失败：tokenizer 加载**。`api/server.py:50` 是
   `tokenizer_dir = Path(config["tokenizer"]).parent`——即它假定配置里的 `tokenizer`
   是**文件路径**（取 parent 当目录），而原配置给的是目录，于是它去 `bm_port/` 找文件。
   已修正：配置改为 `.../glm5.2-fp8-tokenizer/tokenizer.json`，测试脚本同步改成直接用该路径。
2. **第二次失败：缺少 C++ 二进制**。
   ```text
   FileNotFoundError: .../agent_infer/bin/infer_router
   ```
   服务层要拉起仓库的 C++ 路由进程 `infer_router`，而它**没有构建出来**。本机的 C++ 构建
   只复用了 `build/native/cpp/` 里预编译的 `_scheduler.so` / `_runtime.so`；完整构建在
   `cpp/transport/zmq.h` 处失败（缺 libzmq 开发头文件），而本机**无外网**、`uv` 也不存在，
   无法补装。

3. **第三次：C++ 二进制的位置**。`runtime/launcher.py:36` 用
   `Path(sysconfig.get_path("platlib")) / "agent_infer/bin"` 定位路由进程，即
   **venv 的 site-packages**，而不是 `PYTHONPATH` 指向的源码目录。本机 Nov 20 那次
   构建其实已经产出了 `infer_router` / `infer_tokenizer` / `infer_detokenizer`
   （在 `build/native/cpp/` 下），只是 CMake 的 `install` 目标从未执行。把它们复制到
   `site-packages/agent_infer/bin/` 并加可执行位后，服务正常启动。

### HTTP 服务端到端已跑通

```text
GET  /health              -> {"status":"ok"}
GET  /v1/models           -> {"id":"GLM-5.3","owned_by":"agent-infer"}
POST /v1/completions
  {"model":"glm-5.3","prompt":"The capital of France is","max_tokens":16,"temperature":0}
  -> " Paris. Distance from Paris to Lyon is 392 km, while flying time"
     usage: prompt 5, completion 16, total 21
```

返回文本与直接驱动 Engine 的所有历史验证**逐字相同**，说明
`HTTP -> router -> tokenizer -> scheduler -> Glm53Engine -> detokenizer -> HTTP`
整条链路对 GLM-5.3 是通的。
Engine 与 Scheduler 本身已被 `glm53_engine_check.py` 直接驱动并验证通过（含真实权重的
多请求批处理与前缀复用），缺的只是"HTTP → 路由 → Engine"这一段链路。

若换一台能完成 C++ 构建的机器（有 libzmq 开发包与 cmake/ninja），这一项应能直接跑通，
不需要改模型侧代码。

### 服务层完整回归（并发 / 流式 / 一致性）

| 用例 | 结果 |
|---|---|
| 同一请求连发两次 | 两次输出完全相同：`" Paris. Distance from Paris to Lyon is 392 km"` |
| 并发 3 个不同 prompt | 三条都正常返回：`" Paris. Distance from Paris to Lyon is 39"` / `" a subfield of artificial intelligence that focuses on the"` / `" about the past is to live in it, and"` |
| 流式输出 (`stream:true`) | SSE 分块正常：`data: {"id": "cmpl-...", "object": "text_completion", ...}` |

结论：服务层对 GLM-5.3 的**并发批处理、流式接口、跨请求一致性**都成立，不只是"能起一个请求"。

### 启动服务需要的前置

```bash
# 1) C++ 二进制要放到 venv 的 platlib 下（launcher.py 按 sysconfig 定位）
PL=$(python -c "import sysconfig;print(sysconfig.get_path('platlib'))")
mkdir -p "$PL/agent_infer/bin"
cp build/native/cpp/infer_{router,tokenizer,detokenizer} "$PL/agent_infer/bin/"
chmod +x "$PL/agent_infer/bin/"*

# 2) configs/glm53-runtime.yaml 的 tokenizer 必须是【文件路径】
#    （server.py:50 取 .parent 当目录）

# 3) 启动
PYTHONPATH=$PWD/python python -m agent_infer.api.server \
  --config configs/glm53-runtime.yaml --port 8123 --tp-size 8
```

### 长上下文：容量由 cache_group_blocks 决定，需按目标上下文调大

服务层实测：

| prompt_tokens | 结果 |
|---:|---|
| 5 / 45 / 1703 | 正常返回；1703 token 的请求耗时 29.7 s，回答语义正确 |
| 约 5000 | **HTTP 503**（容量不足） |

原因：缓存组每块 64 token，配置 `cache_group_blocks: {glm53: 64}` → 总容量 64×64 = **4096 token**。
1703 能放、5000 放不下。

按此推算原始工作负载（ISL 81920）：

```text
81920 / 64 = 1280 块/请求
单块字节 = 78层×(64×576×2) + 21×(64×128) + 21×64×4 = 5,928,192 B ≈ 5.65 MiB
1280 块 ≈ 7.2 GiB
```

权重占 88.3 GiB/卡、余量约 53 GiB，所以 **1280 块（约 7.2 GiB）是放得下的**，但必须显式配置：

```yaml
cache_group_blocks:
  glm53: 1280        # 支持单请求 81920 token；并发多请求需再按倍数放大
```

当前配置的 64 块只适用于短上下文验证。**要跑原始工作负载必须先改这一项**——这不是代码问题，
是配置参数，但很容易被忽略（表现是 503 而不是明确报错）。

### 原始工作负载规模已实测通过

把 `cache_group_blocks` 调到 1280 后重启服务，发一个约 41 万字符（80613 token）的请求：

```text
prompt_tokens 80613 | completion 16 | 总耗时 77.9 s
text: ' The history of the Roman Empire spans more than a thousand years. The history of'
```

即**原始工作负载的 ISL 量级（8 万 token）在 8×H200 / TP8 上可以正常服务**，
一次请求 77.9 s（含 80613 token 的 prefill 与 16 token 解码）。
输出是对重复 prompt 的自然续写，语义正确。

注：这是单请求独占的测量，不是并发吞吐；并发下需按倍数放大 `cache_group_blocks`。

## 十七、文档与代码的一致性核对（第 86 轮）

本轮专门核对了文档里可能因后续修改而过期的表述，修正两处：

1. **"MTP 层历史 KV 从未写入"** —— 已在第 61 轮实现 `mtp_prime`：prefill 时用
   `cat([enorm(embed(t_{p+1})), hnorm(x_p)])` 预热位置 `1..N-1`。位置 0 缺前驱 hidden
   无法写（仅一行）。实测预热前后接受率差 1/14 个样本，在噪声内。
2. **"混用两条 MoE 实现根因未定位"** —— 第 71 轮定位（重复下标的 `index_add_` 走原子
   累加），第 72 轮改成确定性散回（互异下标 `index_copy_` + 沿 slot 维求和）。现在分组
   路径也是确定的。

保留的过期感表述只有一处，是有意为之：MTP 短 prompt 接受率 83.3% 与长 prompt 71.4%
并列展示，因为前者确实偏乐观、后者才接近真实负载，两者都需要让读者看到。

## 十八、结论追溯表

每条结论对应到可独立复核的来源。测试脚本都在 `tests/correctness/` 下，用
`PYTHONPATH=python python <脚本>`（或 torchrun --nproc-per-node=8）运行。

| 结论 | 证据 | 来源 |
|---|---|---|
| 权重 88.3 GiB/卡、加载 899.9 s（冷）/ 214 s（页缓存热） | `glm53_e2e.py` 打印 | 第 8 轮 |
| 热重载 89 s（host 缓存） | host daemon `initialization_seconds=563.9`、生成总耗时 89 s | 第 21 轮 |
| device 缓存不可行（需 176.6 GiB/卡） | daemon 启动即 `CUDA_ERROR_OUT_OF_MEMORY` + 权重/IPC 区估算 | 第 20 轮 |
| 真实权重语义正确 | `glm53_engine_check.py --prompt "The capital of France is"` → `" Paris. Distance from Paris to Lyon is 392 km, while flying time"` | 第 8/17 轮 |
| 两条独立路径逐 token 一致 | 裸张量 e2e 与 Engine 路输出逐 token 相同 | 第 17 轮 |
| 前缀命中 192/200 | `glm53_engine_check.py` 打印"首次行数 200 / 第二轮 8" | 第 19 轮 |
| 14 项组件校验 | `glm53_check.py`（块 scale、kv_b 拆分、缓存组、fp8 线性、MLA、indexer、MoE、分组 MoE、前向、PP 段切分、DCP 合并与层内切分、缩配加载） | 第 9~76 轮累计 |
| PP2×TP4 与 TP8 逐 token 一致 | `glm53_pp_check.py --role stage0/stage1` → 首 token 12089 | 第 27 轮 |
| PP 串行边界 387 ms/步 | `glm53_pp_socket_check.py` 打印"段边界往返均值" | 第 28 轮 |
| DCP 合并误差 6.7e-3 | `glm53_dcp_check.py` | 第 34 轮 |
| DCP 需 16 卡 | TP4×CP2 每卡 175.9 GiB > 141 GiB（DCP 不切权重） | 第 37 轮 |
| MTP 接受率 71.4%（长 prompt） | `glm53_mtp_check.py --tokens 24 --mode spec` | 第 61/63 轮 |
| MTP 端到端中性（13.4 vs 13.5 s） | 同上，同会话连续测量 | 第 63 轮 |
| 80613 token 长上下文 77.9 s | HTTP `POST /v1/completions`，`usage.prompt_tokens=80613` | 第 84 轮 |
| HTTP 并发/流式/一致性 | 3 并发请求正常、`stream:true` 返回 SSE、同请求两次输出相同 | 第 82 轮 |
| 跨进程可复现（交付配置） | 同一命令连跑两次输出相同；进程内三次前向 logits 逐位相同 | 第 69/70 轮 |
| 分组 MoE 端到端慢近 2 倍 | 同会话交换顺序各测一次：578/572 vs 1084/927 ms/token | 第 72 轮 |

数值类的判定口径统一为**端到端 token 一致**，而不是组件级相对误差——这一点在第 65/72 轮
被反复验证过（单层 4e-2 的偏差足以翻转 argmax）。

## 十九、PP2×TP4×DCP4×MTP 实测（2026-11-26）

### 拓扑与运行方式

8×H200 上分两段独立 4-rank 进程组：

```
stage0: GPUs 0-3, layers [0,41)  + TP4 + DCP4
stage1: GPUs 4-7, layers [41,78) + TP4 + DCP4 + MTP(78)
```

stage0 只负责段内计算并把 hidden 送到 stage1；stage1 负责末段、lm_head 与 MTP。
两段的 DCP 组就是各自 TP4 组的全部 4 个 rank：每张卡都持有完整 slot 表，
但只读取 `slot % 4 == rank` 的 KV，Q 在 4 卡间 all-gather，attention 用
log-sum-exp 合并后切回本 rank 的 16 个 head。该语义与官方 SGLang 的
`dcp_size == tp_size` 情况一致。

启动命令（远程仓库根目录）：

```bash
export PYTHONPATH=$PWD/python:$PWD/tests/correctness:$DEPS
export LD_LIBRARY_PATH=/usr/local/nvidia/lib64:/usr/local/cuda/lib64
export XDG_CACHE_HOME=$PWD/tmp/service-cache
export FLASHINFER_WORKSPACE_BASE=$PWD/tmp/flashinfer-service
$VENV/bin/python -m agent_infer.api.server \
  --config configs/glm53-pp2-dcp4.yaml --port 8134
```

`configs/glm53-pp2-dcp4.yaml` 使用 `cache_group_blocks=4096`、`num_pages=4096`，
权重加载后每卡约 117 GiB；HTTP 只路由到 stage0，stage1 不注册 router instance。

### 正确性证据

| 验证 | 结果 |
|---|---|
| 真实权重 PP2+DCP4 greedy 8 token | 与同拓扑参考逐 token 一致 |
| 真实权重 PP2+DCP4+MTP spec 8 token | 与同拓扑 greedy 逐 token 一致 |
| 真实权重 PP2+DCP4+MTP spec 16 token | 16/16 与同拓扑 greedy 一致 |
| 前 4 token 与 TP8 参考 | 一致（`12089, 13, 31008, 504`） |
| HTTP `/v1/completions` | `" Paris. Distance from Paris to London is"`，8 token 正常返回 |

必须区分两条数值轨道：PP2+TP4+DCP4 在更长序列上与 TP8 参考从第 7 个 token 起分叉，
原因是 4 卡 bf16 归约和 TP8 归约不是逐位等价，不是 MTP 接受/拒绝错误。MTP 的验收
基线因此使用**同一 DCP 拓扑的 greedy 输出**，而不是 TP8 的输出；TP8 只用于前 4 token
的语义冒烟。

### 性能实测（未达到 SGLang 基线）

同负载命令（`benchmark_serving.py`，ISL 81920，OSL 8，73728 共享前缀，
seed 20261106，`request-rate=inf`）：

| 并发/请求数 | TTFT | TPOT | 总耗时 |
|---|---|---|---|
| c1 / 1 | 50216.9 ms | 320.0 ms | 52.5 s |
| c8 / 8 | mean 211834 ms, p90 338521 ms | mean 2633.9 ms | 369.4 s |

SGLang 历史基线（同工作负载，O SL 1024 的完整 benchmark）：

| 并发 | TTFT p90 | TPOT p90 | 输出吞吐 |
|---|---|---|---|
| c8 | 3179.87 ms | 32.04 ms | 221.20 tok/s |
| c16 | 4891.67 ms | 47.40 ms | 306.47 tok/s |

### 19.1 第 2026-11-27 轮优化后的实测（仍未达标）

本轮按 SGLang 的实现方式替换了三处热路径，并修正了并发前缀调度：

1. DSA top-k 改用 `sgl_kernel.fast_topk_v2` 的 ragged 窗口；候选范围使用**真实历史长度**，
   `clamp(k)` 只限制选中数量，避免以前把候选错误截到 2048。
2. MLA 的 `w_kc/w_vc` 吸收与回投保持 BF16，不再每次前向把权重实时转 fp32。
3. C++ scheduler 把 prefix match 延迟到首次实际调度，prompt 完成即 insert；
   长 prefill 先完成一个再允许下一个长 prefill，避免所有请求都从 0 重算共享前缀。
4. 可选的 HPC-Ops blockwise fused MoE（`GLM53_MOE_HPC=1`）做了 c1 A/B；
   默认仍是 grouped 路径。

同负载、同 seed 的实测：

| 并发/请求数 | TTFT | TPOT | 总耗时 | prefix cache |
|---|---|---|---|---|
| c1 / 1（BF16 + fast top-k + grouped） | 32100.6 ms | 298.8 ms | 34.2 s | 0% |
| c1 / 1（再加 HPC 融合 MoE） | 29647.5 ms | 284.6 ms | 31.6 s | 0% |
| c8 / 8（BF16 + fast top-k + prefix 调度） | mean 45765 ms, **p90 63266 ms** | mean 3180 ms, **p90 4695 ms** | **69.1 s** | **82.0%** |

对照物是同一工作负载的 SGLang **no-spec** 实测（历史记录，不是本次同会话 A/B）：
c8 TTFT p90 6935 ms、TPOT p90 335.51 ms、prefix hit 81.6%。

结论要拆开写：

- **前缀复用已对齐 SGLang**：82.0% vs 81.6%，c8 总时长从 369.4 s 降到 69.1 s（5.3×）。
  原始记录里 "c8 缓存命中率为 0" 的结论已经过期。
- **仍然远未达到 SLO**：TTFT p90 63266 ms 对 5000 ms，TPOT p90 4695 ms 对 50 ms。
  不能声称性能达标，也不能用 c8 总时长的改善替代 p90 SLO。
- c8 的 TTFT p90 由**首个冷请求**（约 32 s）和后续请求排队决定；TPOT 在 8 路 decode
  同时在线时约 4.7 s，单行 decode 约 0.285 s，说明当前 grouped MoE 和 PP 边界在
  批量 decode 下仍有数量级差距，不是单点 kernel 调参能解决。

另外接入了 SGLang 实际使用的 `sgl_kernel.flash_mla.flash_mla_sparse_fwd`
（`GLM53_FLASHMLA=1`，默认关闭）：它接受 `q [s,h,576]`、`kv [slots,1,576]`、
`indices [s,1,topk]`，其中 absorbed value 维度必须传 `kv_lora_rank=512`，不是
`v_head_dim=256`；LSE 为 2 底，接 DCP 合并时乘 `ln2`。组件校验（含 DCP 两路合并）
通过，真实 c1 为：

| 配置 | TTFT | TPOT | 总耗时 |
|---|---|---|---|
| c1 flashmla_sparse + grouped MoE | 27384 ms | 264.95 ms | 29.24 s |

但 c8 不可用：8 并发 prefill 时显存到 150393585664 B，日志出现
`expandable_segments: memory mapping failed with OOM ... free: 18 MB`，只完成 7/8。
因此它只能是显式 A/B 路径，不能默认开启；默认仍是 FlashInfer。c8 的默认配置
稳定结果是前面的 69.1 s / prefix 82.0% / p90 TTFT 63.3 s / p90 TPOT 4.69 s。

本轮还验证并否决了一条看似可行的路径：DeepGEMM masked grouped GEMM 在小批量
decode 下不做 128 行/专家补齐，但它要求 M 容量按 block-M=256 对齐；我们是 256 个
专家全复制的 TP4，每层需 `[256, 256, 6144]` 级中间缓冲，实测 8 请求时显存升到
140375/143771 MiB 并卡死，已移除，不能作为生产路径。要利用 masked 路径必须先做
专家并行（每卡只放本地专家），那是结构性改动，不是本轮补丁。

原始两个问题的现状：

1. **PP 段边界固定开销仍未消除**。默认仍是两个独立 4-rank 实例走 CPU socket；
   本轮在 `feat/glm53-support` 上保留了同 8-rank NCCL 的 `pp_joint` 实验路径，
   但并发请求的侧收尾尚未跑通，因此 `pp_joint: false`，不能当生产可用。
2. **并发前缀复用已修**。c8 的 prefix hit 从 0 提升到 82.0%，c8 总时长从 369 s
   降到 69 s；c8 TTFT p90 仍高，是首个冷 prefill 与后续排队叠加，不是缓存命中率问题。

下一步若继续追 SGLang，按收益/风险排序：

1. **专家并行 + masked/本地专家 MoE**：这是让 8 路 decode 不再按 256 个全复制专家
   膨胀、让 TPOT 进入几十毫秒量级的结构性前提；单改 kernel 无用。
2. **decode CUDA Graph / 固定 batch 形状**：当前每 token 的 Python/内核启动开销仍
   远高于 SGLang 的图执行。
3. **PP 边界 NCCL 化**：先解决并发收尾和组创建，再与 socket 做同会话 A/B。
4. **冷 prefill 的 32 s**：需要继续对照 SGLang 的 FA3/DeepGEMM bmm 与 CPU 侧编排，
   本轮只用 fast top-k、BF16 投影和融合 MoE 把它从 50 s 降到约 30 s，仍有数量级差。

### 19.2 长上下文分块、allocator 与 DCP Q replication

这一组 A/B 均在 2026-11-27、同 8×H200、PP2×TP4×DCP4、seed 20261106、
ISL 81920、OSL 8、c8 的 **8 个成功请求**上完成，用来筛选 kernel/计划，不替代
目标 ISL 81920 + OSL 上限 1024 的 200-request 验收。

修复了三个与 batch size 直接相关的问题：`_sparse_mla` 不再逐行调用
`int(lengths[t])`；Engine 初始化后调用 `torch.cuda.empty_cache()`，归还权重加载
遗留的 caching blocks；DSA `fp8_mqa_logits` 按 2 GiB scratch 上限切 query 行。
后者参照 SGLang `mqa_logits_utils` 的 chunk 口径，避免混合 batch 将 8K query 与
多个请求的完整历史同时物化。控制进程还必须完整停止，包括 `infer_router`、
`infer_tokenizer`、`infer_detokenizer`；只停止 API/rank 会残留同一组 IPC endpoint
的旧进程，令新旧 router 的 route/load 不一致。

在隔离单套控制进程后，同负载的原始汇总为：

| 路径 | TTFT p90 (ms) | TPOT p90 (ms) | 总耗时 (s) | prefix hit |
|---|---:|---:|---:|---:|
| FlashInfer + allocator/indexer fix | 45526.49 | 1814.14 | 49.10 | 82.03% |
| FlashMLA + 上述修复 | 38852.72 | 1514.59 | 41.77 | 82.03% |
| full-head Q + **DSA extend DCP** | 53546.18 | 2128.87 | 56.47 | 82.03% |
| full-head Q + packed merge，**仅 decode DCP** | 35482.59 | 1491.87 | 38.28 | 82.03% |
| 全 prefill/decode phase 隔离（负候选） | 44041.75 | 305.43 | 47.65 | 82.03% |
| Q replication + **request-scoped MQA**（普通混批） | 34681.82 | 1401.47 | 37.41 | 82.03% |

`isolate_decode` 的 TPOT 改善来自禁止混合大 prefill，但 TTFT 和总耗时变差，不作为默认配置。
默认改为按 request 切出各自的 MQA 物理列：q projection 只做一次，各列段独立映射回
原物理槽位，`packed_k` 的可见窗口减去列 origin；这不会合并不同请求的 top-k，也不改变
shared layer 复用。row-chunk 和 request 切列均有逐位物理槽位比较。
这一版仍只是 8-request 诊断结果，**不是 TTFT/TPOT SLO 或 200-request acceptance 通过**。

因此保留 `configs/glm53.yaml` 的 `dcp_replicate_q_proj: true`，但独立设置
`dcp_extend: false`。多行 extend 的 all-gather 输出+LSE 显著增加通信和
float32 加权成本，不能强开。后者是数值正确但当前部署更慢的备选，不是默认路径。

DCP Q replication 在加载时聚集 `q_b`、对应 FP8 block scales 和 `w_kc`，
与 SGLang 的 `dcp-replicate-q-proj` 同构。W_vc/o_proj 还是本地 head 切分；
merge 收到 full-head attention 后再切回本 rank。merge 把两个 BF16 重解释为一个
int32，并把自然对数 LSE 的 FP32 bit pattern 放在同一 packed payload 中，
一次 all-gather 替代原来的两次 collective。owned KV 为零的行显式转成
`out=0, LSE=-inf`，不依赖 backend 的空长度返回值。

验证工具与结论：

- `tests/correctness/glm53_check.py`：块量化、MLA/DSA、完整前向、PP carry、DCP、
  小模型加载全通过。
- `tests/correctness/glm53_dcp_engine_check.py --layers 4`，真实 4 rank TP4+DCP4：
  复制后的 q_w/q_s/w_kc 与完整权重逐位一致；full-head Q 未切 KV 的 attention 与普通
  TP 一致；32 行 DSA extend 的相对误差约 `7e-3`；packed 与参考合并一致；非 DCP、
  old Q-gather、Q-replicated 三条完整 decode 的 argmax 一致。
- 真实 `glm53_pp_dcp_mtp_launch.py --mode greedy --tokens 16`：old Q-gather 与
  Q-replicated 两条路径都产生 `12089, 13, 31008, 504, 12089, 311, 54831, 374, 220,
  101294, 17, 13128, 11, 1393, 16293, 882`，同拓扑与 TP8 均逐 token 对齐。这里禁止
  speculative decoding，故验收没有使用 MTP/spec。
- MoE P1 静态计划未接入生产。相同 layer/A/B 在真实 DeepGEMM 上 T=1 为
  0.585→0.564 ms，但 T=8 为 0.777→1.096 ms，T=32 为 1.269→3.250 ms；
  PyTorch sync detector 另有两次残留警告，不能以“无 `.item()`”代替无同步证明。

`preserve evidence` 的原始日志和本轮对照资料存于远端
`tmp/glm53-opt/`，不把 M=1 的 microbenchmark 推广成端到端 MoE 收益。

### 19.3 HPC MoE、padded-Q workspace 与 TP8 单段

以下仍是 c8/8 requests 诊断，不是 200-request acceptance。输入为 ISL 81920
（73728 shared prefix + 8192 random tail）、OSL 8、seed 20261106；禁止 speculative
decoding。固定 `GLM53_FLASHMLA=1`、Q replication decode-only、`max_batch_tokens=8192`。
`GLM53_MOE_HPC=1` 使用已核对的 SGLang HPC `fuse_moe_blockwise`，None 缺省不是静默
切到该路径，启动时显式检查 HPC op 存在。

| 路径 | 总时长 (s) | TTFT p90 (ms) | TPOT p90 (ms) | 总 token/s |
|---|---:|---:|---:|---:|
| PP2×TP4、HPC + cached padded-Q | 32.24 | 29917.01 | 1198.02 | 20326.60 |
| **TP8×DCP8、grouped + cached Q** | 21.28 | 17733.59 | 716.57 | 30799.45 |
| **TP8×DCP8、HPC + cached Q** | **15.01** | **13522.77** | **549.94** | **43651.30** |
| TP8×DCP8、`max_batch_tokens=65536`（负候选） | 38.82 | 37340.14 | 548.82 | 16882.15 |

关键改动：

1. **去掉 PP socket 边界**。原 PP2×TP4 的段边界往返 387ms/step，不能靠微调 token
   cap 消除。`configs/glm53-tp8-dcp8.yaml` 用完整 78 层 TP8、DCP8，不送跨实例 hidden。
   Padded-Q 按 `(device, local/full head 数)` 缓存、仅扩容时清零，避免每层 cat + 约 600MB
   级 zero-fill/copy；workspace 以 `inference_mode(False)` 创建，允许后续 eager 校验。
2. **不再增大 prefill batch**。TP8 cap 65536 没改善 TPOT，反而显著恶化 TTFT/吞吐；
   cap 32768 在 PP2 也已验证为负收益。保留 8192，c8 的最终负载不可放水或复写 token 数。
3. **HPC MoE 有双重证据**：缩配显式逐专家参考通过；同 TP8 下 grouped 与 HPC 的真实
   16-token 文本均为 `Paris. Distance from Paris to London is 344 km, while distance from`。
   这只证明该条真实续写经两种 kernel 得到相同文本，不声称所有 logit 或所有 prompt
   都 bitwise 一致。与较旧 PP2 的 Lyon 参考分开记录，不混作同拓扑“对齐”。
4. 正式生产对照是 200-request、OSL 上限 1024、temperature 1.0 的 **no-spec**
   SGLang b0（TP4×PP2×DCP4、FA3 DSA、HPC、decode CUDA graph）：TTFT p90 2627.23ms、
   TPOT p90 37.93ms、194.82 tok/s、命中 89.54%、200 完成。另有 6935/335.51ms 的另一条
   8-flow 历史记录，不能把它当成这一生产验收的对照。当前 TP8 的 c8/OSL 8 筛查尚未完成
   c16 或 200-request 的正式同口径验收，仍未证明原 SLO `<5000ms / <50ms` 达标。

诊断取舍：SGLang `sparse_mla_q8kv8_prefill_fwd` 在实测 SM90 后端上可做 FP8 q×kv，
但同等 8192 rows / 64 heads / top-k2048 的独立 probe 只有 **1.11x**（4.212→3.788ms），
还需要重排/转换当前 BF16 KV，因此未用它替换现有 FlashMLA。partial-head 的 recorder
只给 kernel/phase 统计，不生产 TTFT/TPOT verdict；原始 phase/json 与 rank0 trace 保存在
`tmp/glm53-opt/`。

### 19.4 DCP reduce-scatter 合并：组件较快，端到端暂不启用

`GLM53_DCP_RS_MERGE=1` 按 SGLang `cp_lse_ag_out_rs_mla` 接入 `correct_attn_out`，只
all-gather 很小的自然对数 LSE，再沿 head 做 BF16 reduce-scatter。共享 zero-owned-row
预处理；packed all-gather 始终保留为默认普通路径。

- 独立 TP8 probe（rows 8 / heads 64 / dim 512）相对误差 **7.52e-3**，单 merge wall
  时间 **0.365→0.124ms（2.94x）**。
- DCP4、DCP8 的服务环境新旧对照均通过，误差分别为 **4.717e-3 / 6.711e-3**；
  显式调用旧 packed 方法与新环境分支，非两个相同路径自比。
- 同一 c8/8/ISL 81920/OSL 8 的正式服务 A/B：总时长 **15.01→16.11s**、TTFT p90
  **13522.77→13934.67ms**、TPOT p90 **549.94→712.94ms**，8/8 成功，prefix hit 82.03%。

因此，不能用组件 2.94x 声称 c8 或原 SLO 改进；默认 `GLM53_DCP_RS_MERGE=0`。这个保留
的显式实验路径便于后续 graph/特定 batch 继续分离收益，不进入当前性能基线。

### 19.5 TP8 纯 decode CUDA Graph：真实接入后的 c8 对照

本轮正式接入完整 78 层的 **TP8 单段** decode graph。图为每个 batch size 固定输入、
每请求固定 sequence quota，真实 token/positions/pages 每步从 pinned staging 更新；
prefill/mixed 保持 eager，采样、广播、结果退休都在图外。没有 speculative decoding、
MTP draft 或固定 token 轨迹。当前选择为
[`configs/glm53-tp8-dcp8.yaml`](../configs/glm53-tp8-dcp8.yaml)
中的 `decode_cuda_graph: true`、`decode_graph_quota: 82944`（ISL 81920 + OSL 上限
1024，按 64-token 页对齐），同时 `pending_limit: 1`，以防覆盖上一轮的 graph logits。

启动命令需要显式 `GLM53_FLASHMLA=1`、`GLM53_MOE_HPC=1`，DCP merge 使用默认 packed
路径（本组对应 `GLM53_DCP_RS_MERGE=0`）。`Glm53Engine` 仅在 `tokens` 都为 decode
sentinel 时选择对应图的 `prepare/replay`，其余请求不伪装成 fixed-shape 输入。
所有 batch 的 Q workspace 按 `(device, heads, rows)` 保活；每个请求有独立 pinned 页缓冲，
metadata-ready event 防止覆盖尚未消费的 H2D 源数据。启动时记录捕获的 sizes 与 quota。

同负载、同 seed、8 requests 成功、c8、ISL 81920、OSL 8 的结果：

| 路径 | 总时长 (s) | TTFT p90 (ms) | TPOT p90 (ms) | TPOT mean (ms) | 总 token/s |
|---|---:|---:|---:|---:|---:|
| TP8 HPC，eager、packed merge | 15.01 | 13522.77 | 549.94 | 383.80 | 43651.30 |
| **TP8 HPC + pure-decode Graph（staging 防护后）** | **12.88** | **12254.51** | **503.43** | **298.08** | **50873.67** |

这些是 c8/OSL 8 筛查的实测，不是原 `<5000ms / <50ms` SLO 达标，也不替代 c16 或
200-request、OSL 上限 1024 的验收。正式生产对照是 200-request、temperature 1.0 的
SGLang no-spec b0：TTFT p90 2627.23ms、TPOT p90 37.93ms。另有 6935/335.51ms 的不同
8-flow 历史记录，不能外推为生产验收数字。本节仅验证同负载下 Graph 相对上一版的改善；
mean TPOT 的一项改善不能替代 p90 比较，更不能用不同 workload 计算“超过 SGLang”的倍数。

验证依据：

- `tests/correctness/glm53_decode_graph_check.py` 的同步点、调用图、preflight、随机页表与
  配额检查通过；该检查的 stub 不等同于真实模型运行。
- 独立真实 TP8 B1 的正式 Engine 捕图成功，第二请求触发 15 次 replay，16 个采样 token 与
  eager 一致。之后又将 B8 接入正式 Engine，实际触发 15 次 replay，8 个请求各 16 个
  token 与 eager 逐个一致。此检查保存在
  [`glm53_tp8_graph_check.py`](../tests/correctness/glm53_tp8_graph_check.py)。
- graph 配置的首次完整 c8 为 12.97s；加入每请求 staging 隔离及 metadata-ready event 后
  复测为 12.88s，覆盖两次完整服务启动与 8/8 请求，未用模拟 response 代替服务端。

限制仍是 TP8 单段、显式 quota、`pending_limit=1`、HPC + FlashMLA + packed DCP merge；
PP graph、trace-replay 后端与超过 quota 的请求没有启用。原 SLO 验收仍需单独完成。

### 19.6 DeepGEMM paged MQA：把 indexer 从每层 gather 改为直接读页缓存

profile 显示 B8 decode graph 的 GPU 时间主要不在 MoE/attention 本体，而在 DSA indexer：

- `deep_gemm::sm90_fp8_mqa_logits`：19.30ms / 21 次；
- `at::native::vectorized_gather_kernel`：8.42ms / 22 次。

原实现每层先把 8×81920 个 index-K 槽位 gather 成 packed 矩阵，再对完整 packed 列做 dense
MQA logits。SGLang 的生产路径改成 **paged MQA logits**：index-K 与 per-token scale 存在
page-major 的 132B/槽位缓冲里，直接传 `block_table + context_lens + schedule_meta`。
本轮按该布局接入，并用 `GLM53_PAGED_MQA=1` 显式开启：

- 现有 `index_k/index_scale` 保留给 prefill dense 路径和回退；
- 额外分配 page-major `[K bytes | scales]` 联合缓冲（22 层，726.0 MiB/rank）；
- 只在固定 quota 的纯 decode graph 中使用；prefill/混合批次仍走原 dense 路径；
- 使用安装环境里的 `deep_gemm.fp8_paged_mqa_logits` 与
  `get_paged_mqa_logits_metadata`，不拼接自造 kernel。

独立布局探针（同一随机 latent/slot，scale=1）得到 paged 与 dense logits **逐位一致**；
延迟从 **0.329ms 降到 0.016ms**（约 20×），且不再需要 8×81920 的 gather。

真实 TP8/B8（完整模型、真实 C++ scheduler、正式 Engine）：

| 指标 | packed + FlashMLA graph | paged MQA graph |
|---|---:|---:|
| 纯 graph replay | 65.26 ms | **37.29 ms** |
| 真实 B8 decode step（median） | 67.66 ms | **39.99 ms** |
| B8 采样 token 对照 | — | dense eager 与 paged graph **15 次 replay 全一致** |

同负载 fresh-service c8、ISL 81920、OSL 8、seed 20261106：

| 路径 | 总时长 | TTFT p90 | TPOT p90 | 总 token/s |
|---|---:|---:|---:|---:|
| packed Graph | 12.88 s | 12254.51 ms | 503.43 ms | 50873.67 |
| **paged Graph** | **12.76 s** | **12259.07 ms** | **494.03 ms** | **51379.82** |

c8/OSL 8 的 TPOT 仍被 prefill 排队主导，不能当稳态值；稳态应看真实 B8 decode step
（paged 约 40ms）。fresh-service c8/OSL 64 的最后一个 batch TPOT 收敛到 **44.8ms**
（packed 为 73.6ms），整轮 mean/p90 为 69.38/92.22ms；后者仍包含同轮前段 prefill 等待，
不能替代 1024-token 正式验收。这也不是 200-request/OSL 上限 1024 的正式验收，TTFT 仍未
证明达标。paged 目前要求 page_size=64、纯 decode、`GLM53_PAGED_MQA=1`，并按固定 quota
的 graph 窗口取 block table；eager 多长度请求仍回退 dense。

200-request、c8、OSL 8、fresh-service、seed 20261106 的 TTFT 分布（paged）：

- TTFT p90 **4259.22ms**、mean 3256.52ms、p50 3131.72ms、p99 11569.04ms；
- prefix cache 命中 **93.28%**，200/200 成功，总时长 134.52s；
- 这是 200 请求下的 TTFT 诊断，**不是** OSL 上限 1024 的正式验收；TPOT p90 536.98ms
  是每请求只有 8 个 token、持续有新请求 prefill 的排队主导值，不能当稳态。

同轮保留为非默认的负结果：

- `GLM53_FA3_DSA_DECODE=1`：B8 graph 捕获成功且与 FA3 eager 逐 token 一致，但完整 c8
  为 12.93s / TTFT p90 12279.61ms / TPOT p90 502.01ms，相比 packed 12.88s 没有可保留的
  收益；生产 helper 的 FA3 路径也比 cached-padded FlashMLA 慢（0.0941ms 对 0.0501ms）。
- `GLM53_DCP_RS_MERGE=1` + Graph：B8 可捕图且同 backend eager/replay 一致，但一次 c8 为
  25.53s / TTFT p90 15805.99ms / TPOT p90 1038.80ms，显著变慢；默认继续 packed merge。
- 对 `deep_gemm.fp8_paged_mqa_logits` 的接入只改变了 indexer 的路径，attention 仍是
  FlashMLA、MoE 仍是 HPC；没有 speculative decoding 或 MTP draft。

### 19.7 正式 c8 验收结果：SLO 双过，但仍慢于 SGLang b0

paged Graph 在 **fresh service** 上按正式负载实测（`benchmark_serving.py`，completions
endpoint，200 请求，ISL 81920 = 73728 共享前缀 + 8192 随机尾，output 上限 1024，
temperature 1.0，request-rate inf，max-concurrency 8，seed 20261106）：

| 指标 | AgentInfer paged Graph | SGLang b0（同负载历史对照） |
|---|---:|---:|
| 完成 | **200/200** | 200/200 |
| 总时长 | 1106.59 s | — |
| 输出 token | 193598（平均 968） | — |
| Prefix cache 命中 | 93.28% | 89.54% |
| TTFT mean / median / **p90** / p99 | 2023.19 / 1438.13 / **3625.76** / 11572.50 ms | — / — / **2627.23** / — |
| TPOT mean / median / **p90** / p99 | 43.23 / 43.10 / **45.84** / 52.00 ms | — / — / **37.93** / — |
| 输出吞吐 | 174.95 tok/s | 194.82 tok/s |

结果：**TTFT p90 < 5000ms 且 TPOT p90 < 50ms，本仓同负载 SLO 双过**。但相对 b0 仍是
TTFT **1.38×**、TPOT **1.21×**、输出吞吐 **0.90×**，所以“不低于 SGLang”尚未达成，不能
把本表当成 parity 证据。b0 是 TP4×PP2×DCP4、FA3 DSA、Triton/CUDA custom 深水路径；本仓
是 TP8×DCP8 单段、FA3 decode 未默认、prefill 仍 FlashMLA + dense indexer，两者不是同一
执行结构。

初步归因（待 profile 验证，不作为已证实收益）：prefill 的索引器在每个 TP rank 完整复制
（32 head、全列），以及 FlashMLA sparse 把 8 个本地 head 补到 64 head，都是按 rank
放大的固定浪费；decode 侧 paged MQA 已把 B8 纯 graph replay 降到 37.29ms，剩余差距主要
不在 decode kernel。下一轮只在环境开关后做 prefill 实验，默认生产配置仍是本表配置。

正式日志：`tmp/glm53-opt/traces/tp8-paged-formal-c8-c8-n200.log`。该结果不声明在
c16、不同 temperature 或不同 endpoint 下同样成立。

### 19.8 prefill 归因与三个已判死的候选

为解释剩余 TTFT 差距，用现有 `glm53_decode_profile.py` 抓了一个 prefill plan 的 trace
（8 请求、81920 输入、OSL 8、`--trace-at 1`、HPC + FlashMLA + paged）。诊断口径下
**单 plan wall 666.97ms**，GPU 约 667ms，host 空档很小；按 plan 折算的 GPU 时间：

| 阶段 | GPU ms/plan | 说明 |
|---|---:|---|
| `mla/sparse_mla` | ≈201 | FlashMLA，q 补到 64 head |
| `index_topk`（MQA logits + top-k） | ≈146 | 32 head、全列、每 rank 重复 |
| MoE（HPC） | ≈149 | `group_gemm_blockwise_fp8` + activation |
| `fill_visible + slot_table` | ≈25（host） | Python 页表展开，不是主项 |
| NCCL allreduce | ≈15 | MoE TP 通信 |

据此验证了三个候选，全部失败即撤，不进入生产源码：

1. **FA3 原生 8 head 覆盖 prefill**：独立 probe（rows=8192、8 head、topk=2048）
   FlashMLA 补 64 head **3.514ms**，FA3 无 LSE **3.941ms**，只有 0.89×；out 相对误差
   4.237e-3。FLOPs 降到 1/8 没有转化为 wall，varlen/page_size=1 的调度成本抵消了收益。
2. **TP rank0 计算 indexer 后广播 top-k**：B8 预填 + 15 次 replay 的 token 与基线逐位一致，
   但 c8 fresh-service 为 12.70s / TTFT p90 12171.91ms / TPOT p90 501.13ms /
   51609.12 tok/s，对比 paged 默认 12.76s / 12259.07ms / 494.03ms / 51379.82，只有噪声级
   变化。原因是所有 rank 同步执行同一层，rank0 仍承担完整 indexer 时间，关键路径没有下降，
   只是让其余 rank 等 broadcast；NCCL 开销还略伤 TPOT。
3. **`fast_topk_transform_fused` 替换 where+gather**：小张量探针确认它与当前
   `pack_slots` 的 page-table 语义不直接等价（输出索引存在偏移），且最多省约 35ms/plan，
   风险/收益不成立。

paged decode 的新 trace 也说明 indexer 已不是 decode 热点：剩余 GPU 大头是 HPC MoE
≈8.5ms、NCCL ≈5.8ms、各种 elementwise copy/add/mul ≈6.5ms；纯 graph replay 37.29ms
已接近 b0 的 TPOT 37.93ms。正式 TPOT 45.84ms 的超出量主要来自 mid-group 新请求 prefill
插入和 host/streaming 开销，而不是 decode kernel 本身。若要把 TTFT 也压到 b0 的
2627ms 量级，下一步需要真正的 PP2 流水重叠（每卡 41/37 层、段间 p2p），不是再加一个
单 kernel 开关；该改动在共享运行时，本轮未做，也不声明可达。

### 19.9 c16：修复 decode 图的主机页表展开后 TTFT 通过、TPOT 仍差 7ms

把 c16 的 `max_batch_size` 和 graph 上限扩到 16（临时配置
`tmp/glm53-opt/glm53-tp8-dcp8-b16.yaml`，不进入生产默认）后，c16 的第一次正式尝试
TPOT 约 80ms。定位发现 B16 的纯 graph replay 只有 **43.7ms**，但 `Glm53DecodeGraph.prepare`
每步都把 `16 × 81920` 个槽位从页号展开成 Python int 列表（约 1.31M int），再做前缀比较；
这一段 host 开销约 80ms，和 GPU 串行后把 step 推到 123ms。

修复：prepare 直接比较**页号列表的前缀**，只展开新增页（稳态每 64 token 才新增一页，
每步约 1k int），其余页表状态不再物化。验证包括：

- 静态契约 [B] 的 60 组随机页表/配额/多步 decode：配额窗口与紧凑布局逐槽位一致；
- 真实 TP8/B8 eager vs graph：15 次 replay 的 token 与修复前完全相同；
- B16 + 81920 上下文的真实 step：mean/median/min 从 **132.84/123.21/121.08ms** 降到
  **61.35/45.56/44.78ms**，纯 replay 43.74ms（mean 的唯一大值来自首步整表写入）。

fresh-service c16 正式跑（200 请求、OSL 上限 1024、temperature 1.0、seed 20261106）：

| 指标 | c16 修复后 |
|---|---:|
| 完成 | 200/200 |
| 总时长 | 686.84 s |
| 输出 token | 189250（平均 946） |
| Prefix cache 命中 | 93.28% |
| TTFT mean / median / **p90** / p99 | 2797.05 / 2217.87 / **2959.93** / 17182.09 ms |
| TPOT mean / median / **p90** / p99 | 56.23 / 53.83 / **56.87** / 95.45 ms |
| 输出吞吐 | 275.54 tok/s |

结论：c16 **TTFT p90 已过（2959.93 < 5000）**，但 **TPOT p90 56.87ms 仍超过 50ms**，
所以 c16 不判定 SLO 通过。晚段 batch 缩小后单请求 TPOT 已降到 40–47ms；p90 的超出来自
16 路并发时的 decode step（约45–51ms）、HTTP streaming/前端每 token 固定开销，以及
mid-group 新请求 prefill 插入。没有 speculative decoding；c16 生产默认仍是
`max_batch_size=8`，本节的 B16 只是验收实验。

主机页表修复已单独提交 `ddc32e7`；它同时降低 c8 的每步 host 开销，但 c8 的正式表仍是
§19.7 的保守数字，不因这次修复改写。

另试 `isolate_decode=true`（c16、OSL 256）作为“先排空 decode 再做 prefill”的调度取舍：
单请求 TPOT 降到 **33.4ms**，但 decode 组排空前新请求完全拿不到 prefill，前 16 个请求的
TTFT 从 8.1s 线性涨到 **128.6s**，p90 必然远超 5s，因此不采用。c16 要同时满足 TTFT 和
TPOT，需要在中间的调度策略（prefill 与 decode 分组但不禁用）或前端每 token 开销上继续
优化，本轮没有可交付的达标配置。

### 19.10 DCP merge：保留 float32 归约顺序，减少 elementwise launch

paged decode 的 kernel trace 显示，DCP merge 的 `_merge_attention_packed` 原实现按 8 个
rank 在 Python 循环里做 `BF16 out -> FP32 -> 乘权重 -> 加`，每层约 24 个 elementwise
kernel；78 层约 1872 次 launch，对应约 5–6ms GPU 时间。

把这一步改成：一次完成 `[size, B, heads, dim]` 的 BF16→FP32 转换，然后仍按 rank 0..7
顺序做乘法和原地 `add_`，最后 `.to(bfloat16)`。这样**不改变 float32 的舍入顺序**，但把
每 rank 的独立转换收成一个 kernel。B8 对照：

- 纯 graph replay：**37.29 → 35.81ms**；
- 真实 B8 decode step：median **39.99 → 38.47ms**，mean 40.98 → 39.03ms；
- eager 与 graph 的 15 次 replay token 矩阵和基线**逐 token 完全一致**（不是只比相对误差）。

最初试过 `sum(dim=0)` 的向量化写法，虽然数学等价，但树形归约改变了 float32 舍入，
B8 greedy token 与基线分叉，因此没有保留；最终版本必须是“顺序归约 + 减少转换 kernel”。
该 merge 对 c16 也有同量级收益，但没有把 c16 的 TPOT 从 56.87ms 拉到 50ms 以下，
所以 c16 仍不判定通过。

### 19.11 最终 c8 回归（paged MQA + 增量页准备 + DCP merge）

在 `ddc32e7` 和 `ee2104e` 之后，用生产默认配置
`configs/glm53-tp8-dcp8.yaml`（TP8/DCP8、max_batch_size=8、paged MQA、HPC、FlashMLA、
packed DCP merge）再次 fresh-service 跑同一 c8 正式负载：

| 指标 | 19.7 第一版 | **最终回归** | SGLang b0 |
|---|---:|---:|---:|
| 完成 | 200/200 | **200/200** | 200/200 |
| 总时长 | 1106.59 s | **1046.02 s** | — |
| 输出 token | 193598 | **194559** | — |
| Prefix 命中 | 93.28% | 93.28% | 89.54% |
| TTFT mean / median / **p90** | 2023.19 / 1438.13 / 3625.76 | **2167.91 / 1404.74 / 4118.79** | — / — / **2627.23** |
| TPOT mean / median / **p90** | 43.23 / 43.10 / 45.84 | **42.44 / 40.87 / 42.09** | — / — / **37.93** |
| 输出吞吐 | 174.95 tok/s | **186.00 tok/s** | 194.82 tok/s |

结论：

- 最终配置仍然 **TTFT p90 4118.79 < 5000ms、TPOT p90 42.09 < 50ms，c8 SLO 双过**；
- 相对第一版，TPOT p90 降低 3.75ms，输出吞吐提升 6.3%，总时长降低 5.4%；
- 相对 b0 仍差 TTFT **1.57×**、TPOT **1.11×**、输出吞吐 **0.955×**。**仍未达到“不低于
  SGLang b0”的目标**，不能把 c8 SLO 通过写成 parity 通过；
- TTFT 的 p90 在两轮间有约 0.5s 波动（3625→4119ms），这与首会话冷启动、prefix 命中后
  新请求的 prefill 排队有关；两轮都低于 5000ms，但这说明它是波动指标，不是固定收益；
- c16 仍是 TTFT p90 2959.93ms 通过、TPOT p90 56.87ms 失败。当前没有同时满足 c8/c16
  双 SLO 且对齐 b0 的配置。

正式日志：`tmp/glm53-opt/traces/tp8-paged-formal-c8-c8-n200.log`（第一版）与
`tmp/glm53-opt/tp8-paged-formal-c8-final-c8-n200.log`（最终回归）。

### 19.12 c16 调度/前端负结果：prefill 节流与 detokenizer 都不是解

为把 c16 TPOT 从 56.87ms 收到 50ms 以下，验证了三条服务路径候选，全部失败并撤回：

1. **`isolate_decode=true`**（c16、OSL 256）：单请求 TPOT 降到 **31.7ms**，说明 B16
   decode 本身足够快；但 decode 组排空前新请求拿不到 prefill，前 16 个请求 TTFT 从
   8.1s 线性涨到 **128.6s**，TTFT 不可能过 5s。
2. **prefill 节流 v1**（每 K=40 个含 decode 的 plan 才允许一次 prefill，首批也受控）：
   TPOT 降到约 50.8ms，但首批 16 个请求的 prefill 被串行推迟，TTFT 涨到 20–38s；
   不可接受。
3. **饱和后节流 v2**（只有 decode 批真排满 `max_batch` 后才节流）：c16/OSL256/50 请求
   实测 TTFT mean 16.71s / p90 **22.68s**、TPOT median 50.97ms / p90 **70.42ms**。
   backlog 中的新请求每个还要再等 K 步，TTFT 累计爆炸，TPOT p90 反而比不节流更差。

前端 CPU 采样（c16 服务、200/OSL64）显示 `infer_detokenizer` 约 **≤2% 单核**，
`infer_router` 接近 0；瓶颈不是 detokenizer/Router CPU，而是 **prefill 与 decode 的
调度耦合**。因此当前没有“只改配置或节流”就能同时满足 c16 TTFT/TPOT 的方案。

所有调度器改动（`prefill_interval`、`saturated_`、C++ 测试与绑定）已完整撤回，
`git diff` 为空，生产路径仍是 §19.11 的已验收配置。下一轮若继续 c16，只能走两条路：
(a) 真正的 prefill/decode 流水或独立 prefill 资源，避免混批摊销；
(b) 继续压 B16 decode 的 GPU step 与每 token 服务固定开销。不能再靠延迟 prefill 赌 SLO。

### 19.13 DCP merge 融合成单个 Triton kernel：c16 TPOT 51.15ms，仍差 1.15ms

§19.10 把 BF16→FP32 的转换收成了一个 kernel，但每层仍是「整包转 FP32 → 8 次乘权重 →
8 次原地加 → 写回」的多 kernel 链，B16 每步要重复 78 层。这里把这段链整体换成
[kernels/dcp_merge.py](../python/agent_infer/kernels/dcp_merge.py) 的
`merge_packed_v`：一个 program 处理一行某 rank 的 head，从 packed 缓冲直接按 BF16 读 V，
按 rank 顺序累加后写回。这个版本仍由 PyTorch 计算 LSE 与 weights（§19.14 才把 LSE 也
收进 kernel），开关 `GLM53_DCP_FUSED_MERGE=1`。

数值上踩了三个坑，全部靠逐位对照定位，没有一次用“误差很小”放行：

1. 默认的 `merged += product` 在部分 rank 出现 1 ulp BF16 差异（指令重排/FMA）；
2. 改写成 PTX `mul.f32` / `add.f32` 后仍然偏，因为 ptxas 仍可把它们收缩成 FMA；
3. 最终用 `mul.rn.f32` / `add.rn.f32`（即 `__fmul_rn` / `__fadd_rn`）加输出
   `cvt.rn.bf16.f32`，DCP size 1/2/4/8、rows 1/8/16、首尾 rank、全 `-inf` 的零贡献行，
   FP32 与 BF16 全部 **bitwise 相等**（`tests/correctness/glm53_dcp_fused_merge_check.py`，
   单卡，不需要权重与 NCCL）。

门禁与实测：

- 真实 TP8/B8 eager-vs-graph 逐 token 矩阵与原实现**完全相同**；
- B16 纯 graph replay **43.74 → 38.80ms**，含主机准备的 step 45.56 → 39.78ms；
- 融合 kernel 自身在 trace 里是 780 次启动 / 合计 **1.581ms**（0.158ms/step，2.03µs/次），
  所以收益来自删掉 PyTorch 的 elementwise 链和中间 FP32 缓冲，不是 kernel 变快；
  这个 kernel 已无 thread 配置可调空间。

正式 c16（`tmp/glm53-opt/glm53-tp8-dcp8-b16.yaml`，fresh service，200 请求，OSL 上限
1024，temp 1.0，seed 20261106）四轮演进：

| 指标 | §19.9 未修主机页表 | 修页表 | +§19.10 merge | **+§19.13 融合** |
|---|---:|---:|---:|---:|
| 完成 | 200/200 | 200/200 | 200/200 | **200/200** |
| 总时长 | — | — | — | **632.68 s** |
| 输出 token | — | — | — | **193626** |
| TTFT mean / median / **p90** | — | — | — | **3034.28 / 2336.50 / 3029.03** |
| TPOT mean / median / **p90** | 56.23 / 53.83 / 56.87 | — | — / 50.56 / 53.35 | **49.24 / 47.95 / 51.15** |
| 输出吞吐 | — | — | (275.54) | **306.04 tok/s** |

结论：

- c16 **TTFT p90 3029.03 < 5000ms 通过**，TPOT 从 53.35 降到 51.15ms，**仍比 50ms 高
  1.15ms，不判通过**；p99 65.92ms 说明尾部仍有混批插入，p90 与 median 只差 3.2ms，
  已不是 mask 型的个别离群；
- 吞吐 275.54 → 306.04 tok/s（+11%），总时长缩短，说明这次是真实加速而不只是 p90 挪位；
- 该改动**尚未设为生产默认**：转默认前必须先跑 c8 正式回归确认不退化（c8 的 SLO 是在
  关掉它的配置上验收的），本轮只做到 opt-in 验证；
- 正式日志：`tmp/glm53-opt/c16-formal-postmerge-c16-n200.log`（+§19.10）与
  `tmp/glm53-opt/c16-formal-fused-c16-n200.log`（§19.13），trace 分析见
  `tmp/glm53-opt/profile-b16-fused-analysis.txt`。

下一步只剩 1.15ms：B16 每 step 的 GPU 预算里 `sm90_fp8_mqa_logits` 7.61ms（63 次，
1.21ms/次，走 `cuLaunchKernelEx` 非图内路径）、MoE `group_gemm` 7.05ms、
`sm90_fp8_gemm_1d2d` 4.98ms、`vectorized_gather_kernel` 4.56ms（73 次，0.625ms/次）、
NCCL AllGather 3.60 / AllReduce 3.45ms，另有 `vectorized_elementwise_kernel` 每步约
1708 次启动。融合 kernel 自己已无可压空间，剩余手段是把 LSE/weights 也并进 kernel，
或查清 MQA logits 为什么是按 `cuLaunchKernelEx` 出图执行。

### 19.14 把 logsumexp/权重也并进 kernel：c16 双 SLO 达标，c8 同时变快

§19.13 之后 B16 还有 1.15ms 的 p90 缺口。按 launch 计数定位：trace 里每步恰好 78 次
（=78 层）的 kernel 里有 4 个 `at::native::reduce_kernel`、`AUnaryFunctor`
（sub/exp）、`log_kernel`、`nan_to_num`、`bitwise_*` 等，合计约 **1.9ms/step**——它们
全是 `torch.logsumexp` + `nan_to_num(exp(...))` 链，也就是 §19.13 特意留在 PyTorch 里的
那段。于是把 LSE 也收进同一个 kernel：从 packed 尾部的 int32 word 取回每个 rank 的
FP32 LSE，自己算 global LSE 与权重，再顺序乘累加。`merge_packed_v` 现在只需要
`(gathered, rank, local_heads)`。

要把这段搬进 kernel 又保持逐位一致，有两个不能猜的地方，都是实测定位的：

1. **exp 必须用 libdevice**。Triton 3.8 的 `tl.exp` 走近似指令，65536 个样本里只有
   33690 个与 PyTorch 的 `expf` 逐位相同；`libdevice.exp` 是 65536/65536。
   `tl.log` 本身就是逐位一致的，也一并改成 `libdevice.log` 以明确来源。
2. **PyTorch 的 `sum(dim=0)` 不是串行累加**。DCP size=8 时串行、完全二叉树、
   2 路累加器全都对不上（分别 231/215/204 个 1-ulp 差异）；实测是 **4 路分组累加器**
   （第 i 个累加器收 rank ≡ i (mod 4)，组内按 rank 递增串行），再串行合并
   `((acc0+acc1)+acc2)+acc3`，这个结构在 size 1/2/4/8 上全部逐位相等。kernel 按这个
   结构写，不按“看起来更自然”的串行写。

门禁与实测：

- `tests/correctness/glm53_dcp_fused_merge_check.py`（单卡、无权重/NCCL）：size 1/2/4/8、
  rows 1/8/16、首尾 rank、`local_heads=4`、全 `-inf` 行、只有 rank0 可见的行，
  global LSE 与 BF16/FP32 输出全部 **bitwise 相等**；
- 真实 TP8/B8 eager-vs-graph 的 15 步 token 矩阵与 §19.13 基线（原 PyTorch
  logsumexp 路径）**逐 token 完全相同**；
- B16 纯 graph replay **38.80 → 36.71ms**，含主机准备的 step median **39.78 → 38.20ms**。

正式压测（fresh service，200 请求，OSL 上限 1024，temp 1.0，seed 20261106）：

| 指标 | c8 §19.11（无融合） | **c8 + §19.14** | c16 §19.13 | **c16 + §19.14** |
|---|---:|---:|---:|---:|
| 完成 | 200/200 | **200/200** | 200/200 | **200/200** |
| 总时长 | 1046.02 s | **927.75 s** | 632.68 s | **617.34 s** |
| 输出 token | 194559 | 190851 | 193626 | 197509 |
| Prefix 命中 | 93.28% | 93.28% | 93.28% | 93.28% |
| TTFT mean / median / **p90** | 2167.91 / 1404.74 / 4118.79 | **1633.24 / 857.67 / 3124.06** | 3034.28 / 2336.50 / 3029.03 | **3099.82 / 2601.03 / 3537.94** |
| TPOT mean / median / **p90** | 42.44 / 40.87 / 42.09 | **36.84 / 37.05 / 38.22** | 49.24 / 47.95 / 51.15 | **47.00 / 46.04 / 48.15** |
| 输出吞吐 | 186.00 tok/s | **205.71 tok/s** | 306.04 tok/s | **319.93 tok/s** |

结论：

- **c8：TTFT p90 3124.06 < 5000ms、TPOT p90 38.22 < 50ms，SLO 双过**，且相对 §19.11
  全面变快（TPOT p90 −3.87ms、吞吐 +10.6%、总时长 −11.3%）；
- **c16：该轮 TTFT p90 3537.94 < 5000ms、TPOT p90 48.15 < 50ms 双过，但复跑为 50.19ms
  （见 §19.15），因此只能算"压线"，不能写成稳定达标**。TPOT
  p90 51.15 → 48.15ms，p99 65.92 → 79.90ms（尾部更大，说明剩余风险在混批插入的尾部，
  而不在稳态 step）；
- 该路径现在是**默认开启**（`GLM53_DCP_FUSED_MERGE=0` 可回退到 PyTorch 基线）；只在
  2 的幂 DCP size 上启用，奇数 size 继续走基线，因为逐位契约只在那几个 size 上验证过；
- 相对 SGLang b0（TP4×PP2×DCP4）：TPOT p90 38.22 vs 37.93（1.008×）、吞吐
  205.71 vs 194.82（**1.056×，反超**）、TTFT p90 3124.06 vs 2627.23（1.19×，仍落后）。
  拓扑仍不同，不能写成 parity；
- 正式日志：`tmp/glm53-opt/c16-formal-fused-lse-c16-n200.log`、
  `tmp/glm53-opt/c8-fused-lse-c8-n200.log`，profile 见
  `tmp/glm53-opt/b16-fused-lse-profile.log`。

### 19.15 c16 复跑未复现达标：还缺的是每 token 的非 GPU 时间，不是单步 GPU 成本

§19.14 的 c16 数字（TPOT p90 48.15ms）复跑一次是 **50.19ms**（200/200、615.81s、
194025 token、TTFT p90 3539.65、TPOT mean/median/p90/p99 = 50.33/47.21/50.19/63.53）。
两轮之间 TPOT 中位数差 0.8ms、p90 差 2ms，说明 **c16 目前是压线通过，不能写成稳定达标**；
c8 不受影响（38.22ms，余量 11.8ms）。

本轮为了找 c16 剩下的 2–4ms，先做了归因，结论和原先的猜测不同：

1. **图外调度开销可忽略**。在真实引擎循环里分别计时 `scheduler.next()`+`finish()` 与
   `forward_pp`+`sample`+`wait_result`：B16 纯 decode 下前者 mean **0.06ms**、median 0.03ms
   （n=47）。调度器不是瓶颈。
2. **B16 单步仍是 39.73ms**（mean 41.83、min 37.47；纯 replay 36.25ms）。所以"服务侧 TPOT
   47–50ms"与"引擎单步 39.7ms"之间还有 **约 8–10ms/step** 的空隙，而 c8 上这个空隙接近 0
   （TPOT 38.22 vs step 38.47）。这个不对称是本轮最重要的未解事实，下一步必须先量它。
3. **每步的 `vectorized_gather_kernel` 625µs×7 不是稳态成本**。带 Python 栈的 profile 显示
   这类 gather 都挂在 `graph.replay()` 下、且只出现在**混批 plan**里（dense indexer 的
   `index_k[pack_slots]` 全窗口 gather + `sm90_fp8_mqa_logits` 1.21ms/层，约 38ms/plan）。
   稳态 decoder step 里没有它，之前按窗口平均得到"4.56ms/step"是混批污染，不能用。
4. **NCCL 旋钮是负结果**：`NCCL_PROTO=LL128` 让 B16 replay 从 36.25 变慢到 **39.32ms**；
   `NCCL_ALGO=Tree` 在该环境直接起不来。NCCL 仍占每步 7.97ms（AllReduce 157 次 4.21ms +
   AllGather 79 次 3.76ms），但小消息下换协议/算法只会更慢。

因此 c16 的下一步不是继续压 kernel，而是先回答"每 token 那 8–10ms 在哪"：候选是服务层
每 token 的串行路径（SSE 写出、tokenizer/detokenizer 往返、usage 记账）或 B8/B16 的
CUPTI 计时偏差。量它需要给引擎循环加**默认关闭**的逐步计时开关（沿用 `GLM53_*` 门控，
不改变数值与调度），拿到数据后再决定改服务层还是改 GPU 路径。

负结果与日志：`tmp/glm53-opt/c16-repeat-lse-c16-n200.log`（复跑）、
`tmp/glm53-opt/b16-loopgap.log`（图外开销）、`tmp/glm53-opt/trace-b16-stack.json`
与 `tmp/glm53-opt/analyze_gather.py`（gather 归因）、`tmp/glm53-opt/b16-nccl-ab.log`
（NCCL A/B）。

### 19.16 c16 的 8ms 缺口已定量：prefill 占 26% 墙钟，TPOT 由吞吐决定

§19.15 留下的"服务侧 TPOT 比引擎单步多 8–10ms"本轮量清楚了。给 rank worker 加了
**默认关闭**的逐步计时（`GLM53_STEP_TRACE=1`，只在 rank0 记 `FORWARD/SAMPLE/RETIRE`
的入队、执行、回写时戳与 plan 形状，不参与任何决策，默认零开销），在真实 c16 服务上
取 3999 个 step：

| 量 | 值 |
|---|---|
| 全部 step 间隔 | mean 47.97 / median 35.95 / p90 36.45ms |
| **纯 decode step**（3930 个） | **mean 36.04 / median 35.95 / p90 36.42ms** |
| **prefill step**（69 个） | **mean 727.37 / median 737.12 / p90 765.92ms** |
| prefill 占墙钟 | **26.2%** |
| `forward` 主机提交 | median **1.11ms**（提交后异步返回） |
| `sample`+`retire`（等 GPU） | median **34.56ms** |
| 命令等待 `cmd_wait` | median 0.01ms |

四条结论，都推翻了先前文档里的猜测：

1. **decode step 只有 35.95ms**，不是 CUPTI 下看到的 39.7ms——带 profiler 会抬高单步，
   所以后续单步结论必须用 `GLM53_STEP_TRACE` 而不是 profiler trace。
2. **调度器、SSE、tokenizer 都不是瓶颈**：`cmd_wait` 0.01ms、`forward` 提交 1.11ms，
   时间全在 `sample+retire` 等 GPU（34.56ms），与 decode step 一一对应。
3. **TPOT 由吞吐决定**：`TPOT × 吞吐 ≈ 并发`。c8 = 38.22 × 205.71 = 7.9 ≈ 8；c16 =
   44.97 × 302.49 = 13.6 ≈ 16（差值来自启动/收尾）。所以降低 TPOT 没有捷径，只有提高
   吞吐。
4. **c16 的缺口全部来自 prefill 打断**：prefill 只占 1.7% 的 step，却占 26.2% 墙钟，
   因为一个 8192 行的 prefill 块会让 16 个并发请求同时停 737ms。按本轮数据去掉这部分
   干扰后墙钟从 199s 降到 141s，等效吞吐 302 → **435 tok/s**，TPOT 从 45ms 降到
   **约 37ms**。这就是 c16 剩余空间的全部来源。

同轮验证的两个"看起来能省"的旋钮都是负结果：

- **加大 prefill 块**（`max_batch_tokens` 8192 → 16384）：prefill 步 69 → 64、单块
  737 → 721ms、墙钟占比仍 **26.0%**，`TPOT p90` 46.00 → 44.93（60 请求口径下的噪声）。
  prefill 总成本固定，块大小只改变切分，不改总量。
- **复算 §19.13 的"`vectorized_gather` 4.56ms/step"**：带栈 profile 证明它只出现在
  **混批 plan**（dense indexer 全窗口 gather），稳态 decode step 里没有。

因此 c16 下一步只有一条有量级收益的路：**让 prefill 与 decode 真正重叠**（或等价地把
8192 行 prefill 切块、填进 decode step 的 GPU 空档），它需要实例执行器允许两个 forward
在飞（当前 `pending_limit: 1` 且 `cpp/executor/instance_executor.cpp` 状态机单飞），
属于运行时结构改动，不是 kernel 或配置能换来的。按上面的定量，这条路对 c16 的期望收益
是 **7–8ms TPOT**，对 c8 约 1.5ms。

日志：`tmp/glm53-opt/c16-steptrace3.run.log`（含逐 step 统计）、
`tmp/glm53-opt/c16-chunk16k.run.log`（大块负结果）。

## 二十、TP4×PP2×DCP4 + 单步 MTP：服务接入与支持边界（未完成性能交付）

本节记录的是从以往的“独立 PP2×DCP4×MTP 模型测试”走向真实 HTTP 服务所增加的
代码与已验证证据。**它不等于 c8/c16 SLO 或 SGLang parity 达标**。此前的交付候选是
TP8×DCP8 单段；这里的目标是用户明确要求的 **TP4×PP2×DCP4 + MTP**。

### 20.1 当前实现范围

- `configs/glm53-pp2-dcp4-mtp.yaml`：`pp_size=2`、`tp_size=4`、`dcp_size=4`、
  `split_layer=41`、`speculative_width=2`、`decode_cuda_graph=false`。
- 单步 **MTP/top-k=1**：一次 target verify 计算当前 token 与一个草稿 token，
  最多退休两个输出 token（接受的草稿 + target bonus token）。暂不实现多步
  tree draft 或更宽的 top-k。
- C++ `BatchPlan.speculative_widths` 记录每请求的验证宽度；`finish` 接收尾部
  `-1` padding，首个拒绝位仅输出 target 修正 token。被拒绝的后续草稿会
  回滚 `cursor` 与 `issued`；EOS/API max_tokens 会截断后续输出，不能续发草稿。
- MTP 在当前新 token 的位置 `p+1` 做 RoPE 并写入 draft KV/index-K。调度器为此
  额外预留一个 slack 物理槽，但不把它计入已接受历史或可见窗口。
  请求到 EOS 或输出达到限额时不再构造无后续用途的草稿。
- 温度采样使用 `chain_speculative_sampling`（``rejection_sample``）而不是拿两个
  相互独立的随机采样结果比较。当前支持的请求采样参数是 **`top_k=0`、`top_p=1`**；
  其它筛选参数会显式拒绝，不静默改变目标分布。
- 只有尾段持有 MTP 层。头段和尾段的两类结果都要传递：一是已接受的 token，
  二是**下一轮** `next_draft_tokens`。socket 读消息只由头段 rank0 做，
  **但草稿同步与主 token 广播一样必须由首段所有 rank 执行**。否则第一段会把
  上一轮残留草稿喂给当前 verify，造成 rank 间分支不一致。
- `GLM53_FLASHMLA=1` 时 FlashMLA verify 曾出现与同拓扑 greedy 的分叉，当前
  引擎对此显式 fail-fast，要求对于此配置设置 `GLM53_FLASHMLA=0`，走已经接线的
  FlashInfer 路径。没有用静默回退把未验证路径当成正确实现。
- 当前 target verify 是 eager；开启之前 TP8 单段的 decode graph 会在启动时拒绝，
  不能把图接口直接套给可变接受数与草稿 KV 生命周期。

### 20.2 已做的数值/协议验证

- C++ CPU scheduler：`test_scheduler` 通过，含原有测试以及接受两个 token、拒绝回滚、
  尾部宽度 1、EOS 截断。
- `tests/correctness/glm53_mtp_service_unit.py` + `tests/correctness/glm53_pp_mtp_worker_unit.py`
  共 9 项通过（含 GPU env）：单行 draft 的 `ks/ke`、prompt 预热切片与物理页映射、
  PP next-token 重建、首段 rank0 与**非 0 rank** 的草稿提交、temperature 接受与后续
  草稿、以及非 0 rank 的 EOS/广播类型契约。
- `tests/correctness/test_speculative_sampling.py`：3 项通过，覆盖草稿接受、拒绝后
  的 residual token 和 bonus token。
- 真实权重/HTTP smoke 已复现正确的首段 token：`12089, 13, 31008, 504`，
  并确认 prompt 首个 token 不受 MTP 影响，首段四个 rank 收到同一份草稿；
  同时已修复 rank 间草稿差异导致的 verify 卡住。
- 同一 PP2+TP4+DCP4 模型级参照和 HTTP 服务的逐步实验仍有数值边界：
  FlashInfer 全局后端下，当前 32-token 对照不是完整逐 token 一致。
  例如一次实际 greedy/MTP 对照的前 14/16 token 相同，而第 14、15 项不同；
  后端与历史 Frozen 参考值不同也会影响对照，**不能拿历史 REFERENCE 列表冒充
  当前后端或当前拓扑基线**。这一条必须在下一轮数值验收继续审查，不能描述为
  “全套逐 token 一致已通过”。
- **最新真实 HTTP 并发验证**：`glm53_mtp_http_check.py --concurrency 4 --tokens 16
  --temperature 1.0` **4/4 正常完成**，每个请求生成 16 token，输出与终止原因可复核。
  经独立 Pi 只读审查后还修正了：`draft.ke` 必须包含该请求的 `ks` 起点；MTP 预热
  的 RoPE 逻辑位置与物理 `write_rows` 分离；草稿下一位置必须经 `pack_slots` 映回
  物理页表（不能把 `write_rows+1` 当成必然连续）；非 0 rank 用广播后的 next_tensor
  而不是 Python 占位列表判断 EOS。
  其它接口问题包括：多请求 MTP 预热必须同步切分 `positions/ks/ke`；接受数列表
  不能被 `result.lengths` 覆盖；`chain_speculative_sampling` 的 int32 输出必须在跨 rank
  广播前转换为接收端的 int64；MTP 计划缺少验证宽度必须快速失败，不能空采样。
- 原始记录：`tmp/glm53-opt/pp2-mtp-http-4-validation.json`（最近 4 个完成的请求）
  以及 `tmp/glm53-opt/pp2-greedy-32.json`、`pp2-mtp-32.json`、FlashInfer greedy、
  FlashInfer MTP 与旧模型级脚本日志。上述协议/功能验证**仍不等同于**完整数值或性能验收。

### 20.3 明确的未完成项

- **没有完成 FlashMLA target_verify 的数值验收**；目前只用显式 FlashInfer 路径。
- **没有 PP2+MTP decode CUDA Graph**；wrap verify/接受/草稿的固定形状与 KV 生命周期
  仍是必须完成的核心工作，不能拿来直接复用已有 TP8 单行 decode 图。
- **没有统一 backend/target_verify 的逐 token 数值证明**：不能把首几个 token 一致
  或单个消息成功等同于完整数值与接受率验收。
- **没有本轮目标拓扑的 c8/c16、200 请求、OSL 上限 1024 的可接受性能数据**。
  不能拿此前 TP8+不带 MTP 或独立模型级 trace 数字作为此配置的交付结论。
- 本轮的主要推进是 C++/engine/PP 三段接口闭环，不能固化为最终性能版。

下一步必须依次完成：(a) 统一后端与当前拓扑的新基线并闭环数值差异；(b) 接受率
与并发温度验证；(c) PP 段的 verify graph 与 host/PP payload 最小化；(d) 再跑同一
workload 的 c8/c16 和 SGLang 对照。没有这些证据就不应标记 PP2+MTP 交付完成。

### 二十一、Codex 并行优化落地与真实测量（2026-11-30）

本轮在 yicloud 的 H200 节点上配置 Codex 0.172.0，使用内网
`https://maas.yicloud.com.cn/v1` 的 `deepseekv4.1-flash`，以 `/responses` 协议跑
只读工具调用和并行 worker；密钥只在权限 600 的独立环境文件，不进入仓库。三个
worker 各自在独立 Git worktree 中修改，公共记录在
`AgentInfer-nvidia-team/chat_room.md`。

### 21.1 合并内容

- **批量 MTP**：verify 的宽度 1/2、greedy/温度分组后一次采样；接受行、回滚行由
  设备端 gather；多请求 draft 的 positions/ks/ke/write_rows 一次构造、一次 MTP
  前向、一次采样、一次广播；`replace_tokens` 改一次 scatter。宽度 1 的温度路径
  必须继续传 `top_p/top_k`（本轮审查发现并修正，不能只传 temperature）。
- **PP2 传输**：socket 边界改为 `PPX1` 自描述帧（20B 头 + msgpack metadata + 原始
  tensor 字节），`sendmsg`/`recv_into`，forward/sample 的 hidden、top-k、lens、
  draft token 固定 schema；段内 fanout 改 typed tensor broadcast；去掉 RETIRE
  的重复等待。旧帧保留兼容解码与 `PP_LEGACY_WIRE=1` 回退。
- **eager paged MQA**：按每行 `ks/ke` 从 `pack_slots` 构造真实物理页表，覆盖
  非连续页、多请求、prefill/decode 混批和 MTP `ks` 偏移；显式
  `GLM53_EAGER_PAGED_MQA=1` 才开启，不能与 decode CUDA graph 同时开启（引擎构造
  时直接拒绝）。固定 quota 图路径保持不变。

### 21.2 门禁与真实服务结果

CPU/单卡门禁（均实际复跑）：

| 门禁 | 结果 |
|---|---|
| paged 页表 CPU（非连续页、多请求、MTP ks 偏移） | 通过 |
| paged 单卡 logits/top-k 数值 | 通过；logits 与 dense 逐位一致 |
| MTP CPU 批量 vs 逐请求 | 11 项通过（含宽度 1 top_p/top_k 回归） |
| MTP 单卡 GPU 单测 | 3 项通过 |
| PPX1 CPU socket | 8 项通过（旧帧兼容、截断、schema、accept 位置） |
| profile hook self-test | 28 个 hook、4 个 collective 通过 |

真实 PP2×TP4×DCP4+单步 MTP 服务，输入 81920（73728 共享前缀 + 8192 随机尾）、
2 请求、greedy、OSL 32：

| 路径 | TTFT p90 | TPOT p90 | 输出吞吐 |
|---|---:|---:|---:|
| 合并后 dense | 15389 ms | **222.57 ms** | 1.99 tok/s |
| `GLM53_EAGER_PAGED_MQA=1` | 22853 ms | **221.12 ms** | 1.56 tok/s |

结论：

- **SLO 仍未达成**（TPOT 目标 `<50ms`，TTFT `<5000ms`）；paged 路径相对 dense
  只有约 1% 的 TPOT 改善，不能据此宣称性能交付。
- 受控单请求 greedy 三次重复，dense 与 paged 输出**逐 token 完全相同**。同一
  dense 服务 4 并发重复运行本身也会因动态批形状改变输出；因此 4 并发的 token
  分歧不能单独归咎于 paged，但也不能把 4 并发当成“逐 token 一致”的证据。
- 4 并发、temperature=1.0、16 token 的真实 MTP 请求（合并后的批量 MTP + PPX1）
  4/4 完成；paged 路径同样 4/4 完成。
- 真实服务的 idle gloo 超时（1800s）暴露于本轮长审查等待，说明长空闲服务需要
  keepalive 或在评测前 fresh start；不允许把 idle 超时误判为模型数值错误。

下一步优先级：先用 fresh service + 立即压测的 `GLM53_STEP_TRACE` 定量两段 forward
与 SAMPLE/RETIRE 等待，再决定 PP 流水或 MTP verify 的下一项；不能以本轮 1% 的
paged 收益替代 SLO 验收。

### 21.3 fresh-service 逐步计时与 FA3 decode A/B（2026-12-01）

给默认关闭的 `GLM53_STEP_TRACE` 增加 `GLM53_STEP_TRACE_INTERVAL`（只影响何时打印，
默认仍是 400，不改变计时内容）。2 请求、81920 输入、OSL 32、greedy，fresh service：

| 路径 | step 中位 | stage0 forward | stage1 forward+sample | TPOT p90 | 吞吐 |
|---|---:|---:|---:|---:|---:|
| 默认 FlashInfer MLA | **234.2 ms** | 117.5 ms | 116.7 ms | 230.15 ms | 1.78 tok/s |
| `GLM53_DCP_RS_MERGE=1` | 236.8 ms | 117.5 ms | 118.7 ms | 228.31 ms | 1.71 tok/s |
| `GLM53_FA3_DSA_DECODE=1`（env） | 181.1 ms | 87.8 ms | 92.9 ms | 179.78 ms | 1.89 tok/s |
| **FA3（目标配置默认开启）** | **177.1 ms** | **86.1 ms** | **91.0 ms** | **169.73 ms** | **1.95 tok/s** |

- **FA3 sparse MLA 是确定正收益**：配置默认开启后的 fresh service 为
  step 中位 177.1ms、TPOT p90 169.73ms，比默认 234.2/230.15ms 低约
  **24–26%**；受控单请求 greedy 三次与默认 dense/paged 的 16 个 token
  **逐位相同**。
- **DCP reduce-scatter merge 在目标 PP2+MTP 仍是负结果**，不要按旧 TP8 组件探针
  的 2.94× 宣称收益。
- 目标配置 `configs/glm53-pp2-dcp4-mtp.yaml` 现在固定 `fa3_dsa_decode: true`；
  环境变量仍可作为显式实验开关（配置为真时不会被 env=0 静默关闭）。
- 单段 4×H200 phase profile 中 MLA/DCP merge 仍占最大块（merge_attention 约 25%，
  sparse MLA 约 10%），MoE 约 10%，索引器约 3.5%。paged indexer 上限有限，下一
  个结构性候选是 PP2+MTP 的固定形状图/段间流水，而不是继续替换小算子。
- 该轮修复了 FA3 配置 plumbing 与 `GLM53_STEP_TRACE_INTERVAL`；仍然**没有**完成
  c8/c16 200 请求、OSL 1024 的正式验收，不能把本轮 22% 的局部提升写成 SLO 达标。

### 21.4 FA3 并发筛查与 max_batch_size A/B（2026-12-01）

fresh service，输入 81920（73728 共享前缀 + 8192 随机尾）、OSL 64、greedy：

| 配置 | 并发 | 成功 | TTFT p90 | TPOT p90 | 输出吞吐 |
|---|---:|---:|---:|---:|---:|
| FA3, batch 8 | c8 | 8/8 | 28729 ms | 361.39 ms | 10.50 tok/s |
| FA3, batch 8 | c16 | 16/16 | 34889 ms | 532.21 ms | 15.74 tok/s |
| **FA3, batch 16** | c8 | 8/8 | **28471 ms** | **353.31 ms** | **11.38 tok/s** |
| **FA3, batch 16** | c16 | 16/16 | **35205 ms** | **518.63 ms** | **17.80 tok/s** |

- batch 16 对 c8/c16 都是一致小正收益；目标配置已改为 `max_batch_size: 16`。
- 并发 step trace 中位 **319ms**（stage0 forward 158ms、stage1 forward+sample 155ms），
  相比 c1 的 177ms 又放大 1.8 倍；高并发主要放大单步 GPU 工作与 prefill 干扰。
- 这仍是 **8/16 请求、OSL 64 的筛查**，不是 200 请求、OSL 1024 的正式验收；
  TTFT/TPOT 仍远高于目标，下一步必须是固定形状图/PP 流水，不能靠 batch 大小。

### 21.5 PP2+MTP 固定形状图可行性：两段 replay 均约 5 倍（隔离探针）

在不改生产服务的前提下，给 `CaptureProfile` 增加 `width`（每请求 query 行数）和
PP 静态边界缓冲，并新增真实 4 卡探针
`tests/correctness/glm53_pp_mtp_graph_probe.py`。探针使用真实权重、TP4+DCP4、
FA3 sparse MLA、HPC MoE、短 prompt 128、quota 4096、每请求 2 行 MTP verify；
MTP 层 78 的 draft/verify 与采样仍在图外。

| 段 | eager 中位 | graph replay 中位 | prepare+replay | 数值对照 |
|---|---:|---:|---:|---|
| head `[0,41)` | 80.28 ms | **15.64 ms** | 15.70 ms | hidden/carry 逐位一致 |
| tail `[41,78)` | 73.22 ms | **14.24 ms** | 14.31 ms | logits/hidden 逐位一致 |

- 两段 forward 合计 **153.5ms → 29.9ms**，图本身约 **5.1×**。
- 这证明 HPC MoE、FA3+DCP 集合通信在当前后端可被捕获；但探针只覆盖
  短上下文、`quota=4096`、单请求、`width=2`，**没有**接 PP socket、采样、
  接受/回滚或 MTP 层，不能当作端到端性能或 SLO 证据。
- 旧代码无法直接打开 PP 图：`speculative_width=2` 与 `decode_cuda_graph` 硬互斥，
  `capture_decode_graphs()` 只建 `single`，`forward_pp()` 尾段带 hidden 恒 eager，
  `pp_bridge._send_forward()` 仍走动态 `hidden.cpu()/carry.cpu()`。本轮只加入了
  `width`/boundary 的方法与探针，**生产配置未启用图**。
- 下一步接线顺序：解除引擎门禁（仅 FA3+DCP+FLASHMLA=0）→ 按 `(mode, requests)`
  捕 head/tail 图 → `forward_pp` 静态边界 prepare/replay → PP transport 读取静态
  buffer → 采样/接受/MTP draft 保持图外 → 再做真实 greedy 逐 token 和 c8/c16 验收。

### 21.6 B1 两段图已接进真实 HTTP 服务（隔离配置）

本轮完成第一段服务接线：`Glm53Engine` 在 `decode_graph_speculative_width=2`、
PP2、FA3+DCP 条件下分别捕获 `pp_head`/`pp_tail` 的 width=2 图；`forward_pp`
head 从图读静态 hidden/carry，tail 用 `load_boundary` 写 hidden/carry 后
prepare+replay；采样、接受、MTP draft 仍全部在图外。

临时配置（**不是生产默认**）：`decode_graph_quota=4096`、
`decode_graph_batch_sizes=[1]`、`decode_graph_speculative_width=2`、FA3。
fresh service 启动日志显示两段各捕获一张 `('pp_head', 1)` / `('pp_tail', 1)` 图；
真实 HTTP 单请求、16 token、greedy **200 OK**，输出
`[279, 6722, 315, 279, 3146, 448, 279, 15445, 7042, 13, 576, 6722, 315, 3146, 448, 279]`
与既有 dense/paged c1 基线逐位相同。

限制：

- 只覆盖 `requests=1`、短上下文 `quota=4096`；目标 81920 上下文需要
  `quota≈82944`，尚未测量显存与捕获时间。
- c8/c16 需要按请求数捕获更多宽度图；当前未捕获，不能声称并发图已可用。
- 服务级 replay 延迟尚未计时；探针的 15.6/14.2ms 只是单段图本身，不含
  PP socket、采样、MTP draft 和 HTTP。
- 宽度 1 的首 token/额度尾步在选图时显式回退 eager，避免把 `qo_indptr=[0,1]`
  错套进 width=2 图；这是本轮服务第一次运行抓到的实际回归。

### 21.7 B1 服务级图收益：TPOT 149.55 → 68.36ms

fresh service，短上下文 ISL 1024（前缀 512）、OSL 64、单请求、greedy，同一
临时配置的图路径与目标配置 eager 路径对照：

| 指标 | eager | PP head/tail graph |
|---|---:|---:|
| TPOT mean / p90 | 143.53 / **149.55 ms** | 66.37 / **68.36 ms** |
| decode step 中位 | 162.43 ms | **68.10 ms** |
| stage0 forward_exec 中位 | 78.84 ms | **16.94 ms** |
| stage1 sample+retire 中位 | 83.34 ms | **50.88 ms** |
| 输出吞吐 | 5.39 tok/s | **9.39 tok/s** |

- 服务端到端 **TPOT 2.19×、输出吞吐 1.74×**；forward 本身约 **4.65×**。
- 图的剩余成本已经转移到 `sample+retire=50.9ms`，其中含 stage1 tail replay、
  PP socket、MTP draft、采样与退休；仅靠 forward 图已经接近上限。
- 仍是 B1/短上下文/quota 4096，不是 c8/c16 或 81920 验收；多请求需要更多图桶，
  且长上下文 quota 的显存/捕获时间还没测。
- 下一步顺序：扩 `requests=8/16` 图桶并测并发图内存；若并发图成立，再针对
  sample+MTP draft 做图外/图内拆分，不能把 B1 的 2.19× 外推成 c8/c16 结论。

### 21.8 多请求 MTP 图仍不可用（负结果与硬门禁）

尝试捕获 `requests=[1,8,16]` 时，图构造在 size 1 之后对 size 8/16 的预热触发
CUDA index assert。根因是图静态 `sources=arange(2*B)` 超过 `max_requests` 行，
已改为按 `max_requests` 取模；修复后 **size=16 单张 head/tail 图可以捕获**。

但真实 c16 短上下文（16 请求、OSL 64、quota 4096）只完成 **1/16**，benchmark
600s 超时，服务随后被停止。该问题发生在并发图 replay/批次切换阶段，不是捕获
阶段；目前没有定位到单个根因，也**没有**可用的并发图证据。

因此：

- 多请求 MTP 图默认在引擎构造时被阻断；只有
  `GLM53_PP_GRAPH_ALLOW_MULTI=1` 才允许实验，防止误开导致线上挂起。
- 已验证的仍只有 **B1** 图，B1 服务级 2.19× 不能外推到 c8/c16。
- 下一轮应先在单进程/4 卡复现 c16 图 replay 卡住的 rank/collective，再决定是否
  保留多桶图；在此之前不接受任何 c8/c16 图性能声明。

### 21.9 多请求图逐步可用，但 batch 衰减仍拖慢 TPOT

修复静态 `sources` 越界后，临时配置捕获 `requests=[8,16]` 的 head/tail 图，
真实 HTTP 结果：

| 路径 | 结果 | step 中位 | 备注 |
|---|---|---:|---|
| c8 HTTP, 16 token | **8/8** | 74.18 ms | 16 token 窗口全部命中图 |
| c16 HTTP, 16 token | **16/16** | 79.44 ms | 16 token 窗口全部命中图 |
| c16 HTTP, 64 token | **16/16** | 79.98 ms | 长窗口仍完成 |
| c16 benchmark, OSL 64 | **16/16** | 170.8 ms | TPOT p90 161.67ms，吞吐 76.15 tok/s |

关键结论：**图捕获和 16 请求 forward 本身可用**；性能掉到 170ms 是因为请求
逐个结束后 batch 变成 15/14/…，这些计数没有图，回退 eager。下一步必须做
batch 衰减处理（捕获所有 1..16 桶，或把真实 batch 向上 padding 到最近的图桶），
不能只捕获 8/16 两张图就宣称 c16 稳定。

仍限制：quota=4096 短上下文、未做 81920 长上下文、多请求图仍需显式实验开关。

### 21.10 全 1..16 图桶：c16 TPOT p90 99.24ms

短上下文 quota=4096，捕获 `requests=1..16` 的 16 张 head 图 + 16 张 tail 图。
两段服务均启动成功；每张 GPU 显存约 **119.6 GiB / 140 GiB**。

c16、ISL 1024、OSL 64、greedy、fresh service：

| 指标 | 8/16 桶 | **1..16 全桶** |
|---|---:|---:|
| 成功 | 16/16 | **16/16** |
| TTFT p90 | 2362 ms | **2235 ms** |
| TPOT mean / p90 | 146.37 / 161.67 ms | **82.41 / 99.24 ms** |
| 输出吞吐 | 76.15 tok/s | **113.41 tok/s** |
| step 中位 | 170.8 ms | **79.8 ms** |
| forward 中位 | 84.5 ms | **29.1 ms** |
| sample+retire 中位 | 85.8 ms | **50.4 ms** |

全桶把 batch 衰减的 eager 回退消掉，TPOT p90 下降 **38.7%**，吞吐提升 **48.9%**。
但剩余成本已经清楚转移到 `sample+retire≈50ms`，以及 p90 尾部的混批/图边界；
仍高于 50ms 目标。

**显存约束**：全 16 桶在 quota=4096 已占 119.6 GiB/卡；目标 81920 的
`quota≈82944` 不可能照搬全桶。长上下文需要按 seq 分桶 + 向上 padding 或更少的
图桶，不能直接复制此配置。

本结果仍是短上下文筛查；生产 config 未开启图，多请求图仍需
`GLM53_PP_GRAPH_ALLOW_MULTI=1`。下一步优化 sample/MTP draft 或设计 padding，
而不是继续增加图桶。

### 21.11 B1 尾段分解：MTP draft 不是瓶颈，PP 控制往返有约 31ms 空洞

给 `PPStage1Worker`/`PPStage0Worker` 加 `GLM53_MTP_TRACE=1`（默认关闭）后，
B1 图服务、64 token 的稳定段：

| 位置 | 实测 |
|---|---:|
| stage1 tail graph | 15.0 ms |
| stage1 `engine.sample` | 4.1 ms |
| stage1 wait_result | 0.01 ms |
| stage1 `draft_tokens_for_pp` | 0.04 ms |
| stage1 send reply | 0.12 ms |
| stage0 S0SAMPLE send | 0.06 ms |
| **stage0 S0SAMPLE wait** | **50.6–51.1 ms** |

尾段实际计算/采样合计约 **19ms**，但 stage0 等回包 **约 51ms**，差约 **31ms**
未落在 stage1 计时区间内。结论：继续优化 MTP draft（0.04ms）没有意义；下一步
应测量/替换 PP 控制命令的 `broadcast_object_list`/round-trip，或者把 stage1 的
图 replay 与 stage0 的下一步调度重叠。该 31ms 是 B1 TPOT 从 68ms 向 50ms 靠近的
主要剩余空间。

同一轮加入 `time.time_ns()` 跨进程时间戳后，B1 稳定段时间线为：

- stage0 发出 sample 到 stage1 `forward` 开始：约 **19ms**，其中 stage0 自己的
  forward 图约 16.7ms，属于同一请求的串行依赖；
- stage1 tail 图：约 **15ms**；
- tail 完成到 stage1 sample 开始：约 **12ms**；
- sample：约 **4ms**。

因此 stage0 的 51ms 等待并非单个网络 RPC：`19ms` 是 stage0 计算后 stage1 才拿到
forward，`12ms` 是 stage1 等 sample 控制命令/进入下一步的空洞。下一步应优先把
sample/retire 控制命令从 `broadcast_object_list` 换成轻量固定的 typed 广播，或让
stage1 在 tail 结束后不等控制命令；继续优化 MTP draft 没有意义。

### 21.12 预先采样消除控制空洞：B1 TPOT p90 49.79ms

把 MTP decode 的 forward 命令（已带 `sample=true`）在 stage1 上直接推进采样：
tail 图完成后立即 `engine.sample` + `wait_result` + MTP draft，并把结果提前写回
socket；stage0 随后的 SAMPLE 控制命令只消费已回包结果，不再触发第二次采样。

短上下文 B1、ISL 1024、OSL 64、greedy、fresh service：

| 指标 | 原 B1 图 | **proactive 图** |
|---|---:|---:|
| TTFT p90 | 733 ms | **733 ms** |
| **TPOT p90** | 68.36 ms | **49.79 ms** |
| TPOT mean | 66.37 ms | **49.70 ms** |
| 输出吞吐 | 9.39 tok/s | **17.16 tok/s** |
| step 中位 | 68.1 ms | **53.6 ms** |

64-token 单请求输出与既有基线逐位相同。该结果仍是 **B1、短上下文、quota 4096**，
不是 c8/c16 或 81920 长上下文验收；生产默认未开启图。下一步验证 proactive
在 8/16 请求图和长上下文下是否保持正确与收益。

### 21.13 proactive + 全图桶的 c16：TPOT p90 86.89ms

短上下文 quota 4096、`requests=1..16` 全图桶 + proactive stage1 采样：

| 指标 | 全桶（旧采样） | **全桶 + proactive** |
|---|---:|---:|
| 成功 | 16/16 | **16/16** |
| TTFT p90 | 2235 ms | **2334 ms** |
| TPOT mean / p90 | 82.41 / 99.24 ms | **71.20 / 86.89 ms** |
| 输出吞吐 | 113.41 tok/s | **123.24 tok/s** |

proactive 对并发也有效（TPOT p90 −12.5%、吞吐 +8.7%），但 c16 仍高于 50ms；
B1 已降到 49.79ms。剩余并发开销来自每请求的 batch 内工作/图边界，而不是控制往返
的单次空洞。当前仍是短上下文筛查；81920 长上下文的图桶/padding 未解决。

### 21.14 proactive 并发曲线：B1 49.79 / c8 77.30 / c16 86.89ms

同短上下文、quota 4096、全图桶、proactive：

| 并发 | 成功 | TTFT p90 | TPOT mean / p90 | 输出吞吐 |
|---|---:|---:|---:|---:|
| 1 | 1/1 | 733 ms | 49.70 / **49.79 ms** | 17.16 tok/s |
| 8 | 8/8 | 1630 ms | 65.20 / **77.30 ms** | 77.05 tok/s |
| 16 | 16/16 | 2334 ms | 71.20 / **86.89 ms** | 123.24 tok/s |

并发上升时 throughput 近线性增长，但 TPOT 仍随 batch 增大；剩余成本不再是
PP 控制空洞，而是 batch 内的图工作/调度摊销。B1 已过 50ms，c8/c16 尚未达标；
不能把 B1 数字外推到并发验收。下一轮应针对 batch 内的单步图/采样开销或长上下文
图桶，不应再改控制协议。

### 21.15 81920 长上下文 B1 图：TPOT 69.89ms，显存 118GB

临时配置只捕获 B1（2 行）head/tail 图，`decode_graph_quota=82944`，目标长输入：

| 指标 | 数值 |
|---|---:|
| 成功 | 2/2 |
| TTFT p90 | 15458 ms |
| **TPOT p90** | **69.89 ms** |
| 输出吞吐 | 2.82 tok/s |
| step 中位 | 72.0 ms |
| forward 中位 | 26.1 ms |
| sample+retire 中位 | 45.2 ms |
| 显存 | **约 118.0 GiB/卡** |

相对同负载 eager 约 222.57ms 的 TPOT，长上下文 B1 图约 **3.2×**；但：
- TTFT 仍远高于 5s，prefill 是另一条路径；
- 单张长图已占 118GB，无法像 quota=4096 那样捕获全桶；
- c8/c16 长上下文需要 padding 到少量桶或重新设计图内存，不能直接扩桶；
- 仍是 B1，不是并发验收。

### 21.16 长上下文全图桶 c16：负结果，TPOT p90 717ms

后续测试发现，`quota=82944` 的 `requests=1..16` 全桶也能捕获，显存约
**126.8 GiB/卡**。但 81920 输入、c16、OSL 32 的真实负载结果不可接受：

| 指标 | 长图全桶 c16 |
|---|---:|
| 成功 | 16/16 |
| TTFT p90 | 36115 ms |
| TPOT mean / p90 | 558.63 / **717.30 ms** |
| 输出吞吐 | 10.89 tok/s |

与短上下文全桶 c16 的 86.89ms 相比慢约 8 倍，也远差于同负载 eager 约 222ms；
说明长 `quota` 图在 batch 16 时把 indexer/pack 的固定扫描成本放大，图本身不能
作为长上下文并发优化。该配置只保留为负结果实验，不进入生产。

结论：长上下文 B1 图（69.89ms）可用，但长上下文并发图不可用；c8/c16 目标仍需
另一条路径（例如真实 SGLang graph/更小的可见窗口或 prefill/decode 资源分离），
不能靠继续加图桶。

### 21.17 200 请求、长上下文的现实基线：TTFT p90 13.57s

同 seed、固定 73728 共享前缀 + 8192 随机尾、200 请求、c16、OSL 8、目标配置
（未开启图）实测：

| 指标 | 数值 |
|---|---:|
| 成功 | 200/200 |
| TTFT mean / p90 | **13909.89 / 13570.06 ms** |
| TPOT mean / p90 | **1333.24 / 1362.91 ms** |
| 输出吞吐 | 5.39 tok/s |

此前 16 请求的 36s TTFT 不是简单的冷启动噪声；200 请求 p90 仍 13.6s，远高于
5s。短上下文 c8/c16 图和 B1 图不能替代长上下文 prefill 路径；下一步必须单独
profile 81920 prefill（chunk 大小、PP2 串行、共享前缀 cache 命中）并优化。

注意：OSL 8 的 TPOT 被持续 prefill 打断，不能作为稳态 TPOT；但 TTFT 分布本身
已经足以否定当前生产口径达标。

### 21.18 prefill 占墙钟 93%：TTFT 的真实瓶颈

修正 `PPStage0Worker` 覆盖 `execute` 后未设置 StepTrace 分类字段的问题，重新
测量 16 请求、81920 输入、OSL8：

| 指标 | 数值 |
|---|---:|
| 全部 step | 32 |
| decode steps | 7，中位 215ms |
| **prefill steps** | **25，中位 1324ms，p90 1693ms** |
| **prefill 墙钟占比** | **93.3%** |
| prefill forward_exec 中位 | 700ms |
| prefill sample+retire 中位 | 613ms |
| TTFT p90 | 37846ms |

因此 36s TTFT 不是调度或 decode 图问题，而是 25 个约 1.3s 的 prefill chunk 串行
占满墙钟。PP2 两段对同一 prefill 请求仍是串行 forward；下一步应在 prefill
kernel/分块/PP 段间重叠或减少共享前缀重复计算上做优化，不能继续优化 decode 图。

### 21.19 prefill 单段 profile 与 FlashMLA prefill 负结果

真实 4 卡 head 段、81920 prefill 的 phase profile（CUPTI 会放大绝对时间，只看
相对结构）：

- `model.forward_layers` 占绝对多数；
- `mla` 约 2388ms/plan，其中 `sparse_mla` 约 2102ms，`mla_plan` 约
  **1769ms**（host plan，每层约 43ms），`mla_run` GPU 仅约 282ms；
- `moe` 约 162ms wall / 399ms GPU，indexer 约 127ms。

因此 prefill 的主要异常不是 attention kernel，而是 **FlashInfer 每层重新 plan**。
尝试用已有 FlashMLA 稀疏路径只替换 prefill（`GLM53_PREFILL_FLASHMLA=1`，
`GLM53_FLASHMLA=0`，MTP verify 仍走 FlashInfer）：

- c16 长输入 TTFT p90 短期降到 **28174ms**，prefill 中位 1324→972ms；
- 但同一单请求 greedy 输出从基线
  `[279,6722,315,…]` 变成 `[264,3283,429,…]`，数值错误。

该优化已回退，不能保留。下一步必须实现一个**数值正确的 prefill plan 复用/
SGLang prefill 路径**，不能靠 FlashMLA 的 decode 稀疏 kernel 冒充 prefill。
