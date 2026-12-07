# NVL72 L2 sharing：GB300 4 节点 EGM 与 Mooncake RDMA 对照

同一 GB300 NVL72 域内，4 个 SGLang TP4 Engine（GLM-5.2-NVFP4）共享二级 KV 缓存（L2）。**E** 是 `egm`，由 GPU 经 NVLink / C2C 读写独立 store 进程的 Grace 内存；**R** 是 Mooncake Store，由网卡经 RDMA（RoCE VF + dma-buf）读写 Engine 提供的显存与主机段。本文以 **4 节点 SGLang 1.0（v2，默认开启全部已验证 EGM 优化）+ 上游 `sgl-router`** 为主线给出 E / R 对比与路由选型结论；优化明细、排队归因及 2 节点 / 旧路由器补充对照置于 §4 参考。

## 1. 核心结论与 4 节点 v2 最优 E / R 对比

在 4 节点 C=128 多轮会话回放（每臂 900 秒，全域 1,600 GiB L2）下，启用上游 `sgl-router`（ZMQ 实时推送 `LoadStat`）与 v2 默认优化后：

- **高迁移均衡（`sgl_p2c`，约 72% 迁移，两独立 NVL72 域共 3E vs 3R）E 全面不重叠领先 R**：输出吞吐 **+2.1%**、完成请求 **+2.2%**、TTFT p90 **−14.6%**、TTFT p99 **−15.5%**、prefill 均值 **−7.9%**，上述指标均实现 3 臂对 3 臂范围完全分离。
- **混合亲和路由（`sgl_ca_tok`，约 16% 过载迁移，2E vs 2R）创全场最佳性能**：平时约 84% 轮次粘住 HBM（E / R 留原机 prefill 均值均为 0.28 s），仅将最重过载轮次（平均 prompt 约 100K token）溢出至闲机并由 L2 接住。两边整体吞吐接近（E **+0.7%**，完成请求 **+1.3%** 不重叠），而 E 在过载迁移轮 prefill 均值低 **16.7%**、TTFT p99 低 **16.0%**、ITL p50 低 **2.6%**、E2E p50 低 **4.9%**。
- **稳定性、正确性与部署边界**：v2 上全部 4 节点与 2 节点实测均**零 Engine 崩溃、零新增 GPU Xid、零 L2 读失败**，E / R 尾部 logprob 偏差均与重算同量级。部署形态上，E 限于单 NVL72 域但 store 独立于 Engine 进程（Engine 重启后仍可读回已有 KV）；R 的 segment 随 Engine 进程释放，但不受 NVLink 域限制。在 L2 写满淘汰场景下（2 节点 160 GiB 专项，见 §4.3），E 同样凭借双 NUMA 轮换与淘汰门控前缀刷新稳定反超 R（总命中 85.1–85.8% vs 82.9–83.4%，吞吐 +3.2%）。

![4 节点 v2 EGM 与 Mooncake RDMA 核心性能对比](assets/n4-er-summary.png)

**表 1：4 节点 v2（C=128，上游 `sgl-router`）E vs R 汇总均值（括号内为 E 相对 R 变化）**

| 路由策略与样本量 | 输出吞吐 E / R（tok/s） | 完成请求 E / R | TTFT p50 E / R（ms） | TTFT p90 E / R（s） | TTFT p99 E / R（s） | prefill 均 E / R（s） | ITL p50 E / R（ms） | E2E p50 E / R（s） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`sgl_p2c`**（72% 迁移，两域 3E / 3R） | **3,672** / 3,596（**+2.1%**） | **4,505** / 4,406（**+2.2%**） | **441** / 470（−6.3%） | **4.22** / 4.94（**−14.6%**） | **10.74** / 12.71（**−15.5%**） | **0.39** / 0.42（**−7.9%**） | **24.8** / 25.3（−2.0%） | **10.67** / 11.12（−4.1%） |
| **`sgl_ca_tok`**（16% 迁移，2E / 2R） | **3,697** / 3,672（+0.7%） | **4,541** / 4,483（**+1.3%**） | **367** / 381（−3.6%） | **2.92** / 3.21（−8.9%） | **8.62** / 10.26（**−16.0%**） | 迁移 **0.40** / 0.48（**−16.7%**）* | **24.2** / 24.8（**−2.6%**） | **10.06** / 10.58（**−4.9%**） |

\* `sgl_ca_tok` 留原机（84%）两边 prefill 均值均为 0.28 s；表中迁移轮 prefill 均值取自同机对照作业（1E vs 2R），全请求 prefill 均值为 E 0.35–0.36 s vs R 0.38 s。

## 2. 路由策略与 4 节点去惊群效果

### 2.1 文中路由策略说明

多机推理中，**P2C（Power of Two Choices）** 指每次路由随机抽取 2 台候选 Engine 比较负载并选较轻的一台：无需全局扫描即可分散流量，放弃前缀亲和后迁移率趋近 `(N−1)/N`（4 节点约 71–75%）。本报告涉及的新旧两代路由器策略如下：

| 策略简称 | 路由器与实现 | 核心机制 | 特点与适用场景 |
|---|---|---|---|
| `sgl_p2c` | 上游 `sgl-router`（`reorg power_of_two`） | 抽 2 台通过准入的 Engine，按 ZMQ 实时推送的 `LoadStat`（优先比预估 prefill 排队时长，其次比等待未命中 token、等待/运行请求数，平局看在途数）选较轻者 | 无 5 s 轮询滞后且具备 token 感知；适合高迁移均衡、扩缩容或故障切换 |
| `sgl_ca_tok` | 上游 `sgl-router`（`reorg cache_aware --affinity-mode balanced --affinity-balanced-by prefill-tokens`） | 订阅 Engine KV 事件维护前缀树，先找最长前缀命中机，同时用 P2C 挑一台备选闲机；仅当亲和机接下本请求后的待算 prefill token（`pending_prefill_tokens + uncached_tokens`）显著高于备选机（同时超绝对差与倍数阈值）时改派，否则粘住原机 HBM | 兼顾 HBM 亲和与过载溢出（约 15–17% 重请求迁移由 L2 接住），实测吞吐与尾延迟最优 |
| `sgl_load` | 上游 `sgl-router`（`load_based`） | 基于实时 `LoadStat` 与近期派发记录对全部 Engine 做相对负载打分，直接选当前最轻的 Engine（不抽样、无前缀亲和） | 全局选最轻，但无 P2C 随机打散时在突发到达下易向单台闲机轻微集中 |
| `p2c_tokens` | 旧 `sglang_router` 0.3.2（`power_of_two` + `tokens`） | 抽 2 台比较 router 每 5 秒 HTTP 轮询拉取的 Engine 总 token 占用（已用 KV + 排队 token），选较轻者 | 有 token 感知，但 5 秒旧快照不更新，高压下引发严重惊群震荡（stale-load herding） |
| `least_requests` | 旧 `sglang_router` 0.3.2（`power_of_two` + `least_requests`） | 按 router 侧实时统计的在途请求数选最少的 Engine | 无 5 s 轮询滞后，但对请求长度与 KV 占用盲视，多机长短请求混杂时易失衡 |
| `cache_aware` | 旧 `sglang_router` 0.3.2 | 前缀树最长匹配粘住原机；仅在在途请求数差超默认阈值（`abs=64, rel=1.5`）时改派 | 稳态多轮几乎不迁移（0–1%），基本不用 L2 |
| `random` | 旧 `sglang_router` 0.3.2 | 完全随机选机，无亲和与负载反馈 | 仅用于 2 节点写满专项制造稳定约 50% 迁移率 |

### 2.2 实测演进与选型建议

在多轮闭环稳态下，**路由策略对吞吐与尾延迟的影响大于后端差异**，消除路由器负载滞后是释放多节点 L2 共享收益的前提：

- **实时推送 + token 感知缺一不可**：旧 0.3.2 `least_requests` 无 5 s 轮询但缺 token 感知，4 节点吞吐跌至 2,845 tok/s（−17%）、TTFT p90 达 36.3 s；旧 0.3.2 `p2c_tokens` 有 token 感知但 5 s 轮询导致 99.3% 重拥塞时刻存在空闲 Engine，在途请求在 10–87 间剧烈反相震荡。
- **上游 `sgl-router` 彻底压平惊群并放大 E 的优势**：启用 ZMQ 实时推送 `LoadStat` 后，同为约 72% 高迁移的 `sgl_p2c` 相对旧 0.3.2 `p2c_tokens` 吞吐 **+6.6% 至 +7.3%**、排队均值 **−68%**、TTFT p90 **−61% 至 −70%**，空闲 peer 惊群比例从 **99.3% 降至 11–24%**；混合策略 `sgl_ca_tok` 将 TTFT p90 进一步压至 **2.92 s**（较旧 0.3.2 降约 **79%**），且同路由下 EGM 在 Pareto 前沿持续优于 Mooncake RDMA。

![4 节点 C=128 路由演进与 E vs R 前沿对比](assets/n4-routing-pareto.png)

![新旧路由器 4 节点在途请求去惊群时序对比](assets/n4-deherding-inflight.png)

> 注：对比中、下面板可见，**`sgl_p2c`** 将四机在途请求数拉得最紧（300–900 s 极差均值 5.8、峰值 19）；**`sgl_ca_tok`** 刻意允许小幅在途偏差（极差均值 10.8、峰值 37）以优先粘住约 84% 原机 HBM、仅按 `prefill tokens` 溢出重请求，结果四机真实排队时间反而更低且更均匀（0.76–0.87 s，max/min 1.15× vs `sgl_p2c` 的 0.58–1.67 s，2.88×），整体等待请求数均值亦从 9.6 降至 6.7。

**表 2：4 节点 C=128（900 s）各路由器与策略实测汇总**

| 路由器与策略 | 迁移率 | 完成请求 | 输出吞吐（tok/s） | TTFT p50 / p90（s） | 排队均值（s） | 重拥塞含空闲 peer 占比 |
|---|---:|---:|---:|---:|---:|---:|
| 旧 0.3.2 `least_requests`（E） | 71% | 3,407 | 2,845 | 5.79 / 36.34 | 11.7 | —（缺 token 感知） |
| 旧 0.3.2 `p2c_tokens`（E 复测均） | 75% | 4,097 | 3,421 | 1.02 / 14.08 | 3.87 | 99.3%（5 s 轮询惊群） |
| 旧 0.3.2 `cache_aware`（E） | 1% | 4,546 | 3,705 | 0.30 / 4.24 | — | —（几乎不用 L2） |
| 新 `sgl-router` `sgl_load`（E 基线） | 71% | 4,491 | 3,681 | 0.36 / 5.41 | 1.20 | 39% |
| 新 `sgl-router` `sgl_p2c`（R，3 臂均） | 71% | 4,406 | 3,596 | 0.47 / 4.94 | 1.20 | 11%（基线作业） |
| 新 `sgl-router` `sgl_p2c`（**E 最优，3 臂均**） | 72% | 4,505 | **3,672** | 0.44 / 4.22 | 1.02 | 24%（基线作业） |
| 新 `sgl-router` `sgl_ca_tok`（R，2 臂均） | 16% | 4,483 | 3,672 | 0.38 / 3.21 | 0.63 | — |
| 新 `sgl-router` `sgl_ca_tok`（**E 最优，2 臂均**） | **16%** | **4,541** | **3,697** | **0.37 / 2.92** | **0.54** | 22%（基线作业） |

## 3. 实验配置、统计口径与适用范围

| 项目 | 配置 |
|---|---|
| 硬件与拓扑 | 同一个 GB300 NVL72 域内 4 节点（§4.3 补充对照为同域 2 节点）；每节点 1 个 TP4 Engine（4 卡，每 Engine 约 3.15M token GPU KV 池） |
| 模型与 KV | GLM-5.2-NVFP4（HF revision `53e0691e`），FP8 KV、64 token/页、262,144 上下文、16,384 分块 prefill；DSA KV 各 TP rank 相同，均由 rank 0 写一份、读回后逐层广播 |
| 软件栈 | SGLang 1.0（分支 `nvl72-l2-sharing-v2`），容器镜像 `nightly-dev-cu13-20261130-f28309ee`，上游 `sgl-router`（`80dc25fd`；旧对照为 `sglang_router` 0.3.2），Mooncake `66fb940e`（RoCE VF + dma-buf，默认 8 层一组、4 线程） |
| L2 容量 | 4 节点全域 1,600 GiB（每节点 400 GiB：E 双 NUMA 各 200 GiB 且 `write_stores: [0, 1]`；R 每 rank 100 GiB）；2 节点写满专项为全域 160 GiB |
| 负载与口径 | agentx-harness 1.0.13 回放 `semianalysis_cc_traces_weka_062126_256k` 多轮会话（保留思考时间）；全局 C=128，各臂清空 L2 后预热、正式测量 900 秒。迁移率以可配对续轮为分母；迁移轮 prefill 含 L2 读回；吞吐取客户端全段导出 |

**适用范围**：结论适用于同一 GB300 NVL72 域内、GLM-5.2-NVFP4（MLA 每 token KV 较小）、写透 L2 的聚合服务。E 限于单 NVL72 域；四节点以上、跨域、PD 分离、MTP 与每 token KV 更大的模型尚未测量。两节点 Qwen2 演示用法见 [README-GB200.md](README-GB200.md)（该演示也在 GB300 v2 上通过），EGM master 协议参考见 [egm-l2-master-reference.md](egm-l2-master-reference.md)。

## 4. 参考与补充验证

### 4.1 EGM 已默认开启的优化项与收益

| 类别 | 优化项（v2 默认开启） | 核心机制 | 实测收益 |
|---|---|---|---|
| 写满轮换与租约保护 | `write_stores` 轮换 + `pin_on_lookup` + 按批 LRU（`--lru-order batch`） | 本节点多 NUMA store 轮流写入淘汰（避免溢写区停止轮换），lookup 即加租约防读竞态，按批从尾到头淘汰 | 写满场景稳态与 R 持平且读失败与客户端错误清零 |
| 淘汰门控前缀刷新（P1） | `touch_prefix=True` + `touch_gate="evict"` + `parallel_touch=True` | 仅对已触发淘汰的 store 并行刷新前缀头，保活复用前缀头同时消除未写满开销 | 2N 160G 写满总命中升至 **85.1–85.8%**（反超 R +3.2% 吞吐）；未写满 **100% 跳过（0 / 6,427）** |
| 租约控制面（P1） | `parallel_acquire=True` + `reuse_lookup_lease=True` | 并发多 store 加锁，按请求缓存并零 RPC 复用 lookup 租约，load 结束或取消即刻释放 | 100% 租约复用，消除 10 s 僵尸锁；4N `lease_ms` p50 3.64 → **0.76–0.84 ms（−77%）** |
| 多源数据面（P2） | `num_read_streams=6` + `num_blocks=16` | 按源 region 分流并行读多个远端 EGM slab，总 CTA ≤ 96 避开 SM 争用（单源自动回落单流） | 4N 微基准 2048 页空载 **679 GB/s（3.4×）**、并发 GEMM 拖慢 **−63%**；4N 实测 `copy_ms` p50 22.74 → **8.7–9.5 ms（−58% 至 −62%）** |
| Master 协议（P2） | `master_protocol="msgpack"` + `--compact-keys` | 同端口自动兼容 JSON 与长度前缀 `msgspec` 二进制协议，目录键压缩为 16B blake2b 摘要 | 18M key 微基准查询快 **3.1–3.4×**、内存降 **2.9×**（5.2 → 1.8 GiB）；4N 实测 `lookup_ms` p50 5.51 → **4.07 ms（−26%）** |

**已验证排除 / 默认关闭项**：按页二次机会频次淘汰（CLOCK/S3-FIFO）在离线模拟中会打断前缀链、死页暴涨 3–5×、未命中反升 4–5 个百分点，已排除；`write_copy_engine`、`overlap_load_prep`、`freeze_gc` 与 `lease_renewals` 实测无可见吞吐或尾延迟收益，维持默认关闭。

### 4.2 排队归因与已排除嫌疑

对 4 节点与 2 节点共 19 个完整臂的逐请求拆解表明，**服务端排队 100% 属调度器常规等待（`other_queue`），与 L2 后端无关**：

- **零 L2 等待与零抢占**：全部 19 臂中 `storage_prefetch_wait` = 0、`storage_staging_wait` = 0、`retractions` = 0；GB300 每 Engine 3.15M token 大 KV 池下迁移轮未出现额外准入排队惩罚。
- **已逐项排除全部 L2 嫌疑**：异步 offload 持锁（两边 `linker_offload_duration_seconds` 一致，E 实际拷贝仅 p50 1.2 ms）、未及时写回导致重算（未写满迁移轮命中稳定 96–97%）、同步 lookup 阻塞（900 s 累计仅 1.4–2.2 s）、forward 等 L2 读回（计入 prefill 且 E 均值 1.25–2.4 ms 比 R 的 6.79–32.6 ms 低 **5–15×**）、Python GC（预热后框架自动冻结）及大块 prefill 速率差异均已排除。
- **时序阶跃说明**：图 3 中 `t ≈ 300 s` 的在途并发跃升（~35 → ~140）来自回放负载在启动初期有 58 条 gated/rootless lane 延后释放，E 与 R 完全一致。

### 4.3 补充对照（2 节点专项与旧路由器 4 节点基线）

| 补充场景（均基于 v2） | 吞吐 E / R（tok/s） | 关键延迟或命中指标 | 核心结论 |
|---|---:|---|---|
| 2N 160G 写满 `random` C=32（ABCCBA，2E / 2R） | **847.5** / 821.5（**+3.2%**） | 总命中 **85.1–85.8%** vs 82.9–83.4%；TTFT p50 209–224 vs 224–229 ms | 淘汰门控 `touch_prefix` 让 E 命中率与吞吐不重叠反超 R；读失败 0 |
| 2N 未写满 `least_requests` C=64（3E / 3R） | 1,388 / 1,374（+1.1%） | 迁移轮 prefill p50 **212** / 244 ms（−13%）；ITL p50 **22.1** / 23.0 ms（−4%） | prefill 与 ITL 三臂范围分开；零崩溃 |
| 2N 未写满 `least_requests` C=32（3E / 3R + 定时刻） | 990 / 999（−1.0%） | 闭环 TTFT p90 +12–18%；固定时刻回放 **0.98×**（1,359–1,392 vs 1,251–1,601 ms） | 同到达过程下尾延迟落入臂间波动，不构成后端差异 |
| 单节点定向恢复（`paths`） | — | 单请求恢复开销 R ÷ E = **1.24–2.15×**（端到端 TTFT 差 1–2%） | E 优势随高并发与高迁移放大 |
| 4N 旧 0.3.2 `p2c_tokens` C=128（两批 4E / 3R） | 3,421–3,446 / 3,362–3,449 | 迁移 prefill p50 −8.5% 至 −14%（300–600 s 高峰段 −14% 至 −16%）；ITL −2.4% 至 −4.7% | 5 s 轮询惊群掩盖了吞吐与 TTFT 差异；82–84% E load 跨 ≥2 远端节点 |

（旧路由器其余离线模拟：`round_robin` 固定轮询迁移 73.9%、请求 max/min 1.00×；`bucket` 按输入长度分桶峰值 token max/min 达 6.7–9.7×，不适合做主对比。）
