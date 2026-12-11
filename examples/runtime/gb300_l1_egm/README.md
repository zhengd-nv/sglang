# GB300 NVL72 L1 NVLink Sharing + EGM Store 性能与优化总结

> 状态：4 节点（4N，16× GB300）与 8 节点（8N，32× GB300）横向对比、预取数据面消融与规模扩展已完成；按 HiCache 驱逐触发语义重做的 `write_back` 与 8N `prefetch_fanout` 启动期预初始化均已完成代码实现与 CPU 单测，待 4N / 8N GPU 复测（2026-12-11）。

本文面向 GB300 NVL72 超节点，总结 **L1 NVLink Sharing（跨节点 Peer HBM）+ 独立 EGM Store（Grace Host DRAM，NVLink-C2C）** 的核心性能优势、关键系统优化，以及相对 **纯 L1**、**`L1 + Mooncake RDMA`** 与 **纯 EGM（`layer_wise`）** 的横向对比。测试统一基于 `GLM-5.2-NVFP4`（`FP8 KV`，`page_size = 64`）与 `sgl-router`（`cache_aware` + `SupernodeBalance` + Prefix-Home）；主体对比基于 4 节点 16× GB300（`4 × TP4`，同 NVLink Fabric 域），规模扩展基于 8 节点 32× GB300（`8 × TP4`）。

---

## 1. 核心优势速览（一问一证）

| 读者关注问题 | 最佳实证场景 | 关键实测数字 | 核心结论 |
|---|---|---|---|
| **为什么不能只靠纯 L1（HBM）？** | 长思考高迁移（并发数 `C=256`，2× HBM 工作集）<br>紧池写满高压（`C=120`，512 GiB） | 吞吐 **`2.48×`**（`2.17×` vs `L1 Sharing`），稳态命中 **`33.6% → 91.3%`**，端到端延迟（E2E）均值 **`102.5 → 37.0 s`（`-64%`）**，Token 间延迟（ITL）**`134 → 37 ms`（`-72%`）**；写满吞吐 **`2.50×`** | 工作集溢出 HBM 后，接入共享 L2 EGM 可将吞吐放大 **2.2×–2.5×**、端到端响应快近 **3 倍** |
| **为什么选 L1 + EGM 而不是 L1 + Mooncake RDMA？** | 紧池写满高压（512 GiB）+ 大池常规 | 紧池同代吞吐 **`+14.0%`**（`845 vs 741 req`，存活率 `83.5% vs 73.4%`）；大池吞吐打平（`±1%`）且 **0 RDMA NIC 带宽占用** | 常规工况打平且省出 RDMA 带宽，紧池高压下直接领先 **+14%** |
| **为什么做 L1 + EGM 而不是纯 EGM（`layer_wise`）？** | 长思考 + 写满 + 自然生产 | 两大高压工况达到 `layer_wise` 参照的 **`95.0%–97.6%`**；稳态 P50 更优（`9.37 vs 9.85 s`）；全程 **`0 OOM`**；热命中 P50 **`0.60 s`** | 几乎零吞吐损失，同时保留热前缀 L1 NVLink 直读与零读 OOM 稳定性 |
| **更大规模（8N 32× GB300）能否近线性扩展？** | 长思考高迁移（`C=512`，3,200 GiB L2/L3，900 s） | 4N → 8N **`2.00×`** 近线性扩展（`4,432 → 8,858 req`），**`2.54×`** vs `L1 Only`、**`97.9%`** `layer_wise` 参照、8 节点负载均衡变异系数 **`CV = 1.4%`**；16 个 EGM Store **`7,190 / 7,190`** 零失败、`queue p99 = 0.20 ms`，E2E / ITL 零退化 | 规模翻倍后吞吐保持近线性扩展，跨节点 EGM 控制面与 C2C 数据面均未成为瓶颈 |
| **专项优化带来了多大工程收益？** | 引擎协同 + EGM 预取数据面 | 满载 P95 **`-64%`**（`73.9 → 26.6 s`），写满吞吐 **`+26.7%`**（`845 → 1,071 req`）；TP Fanout 降 C2C 拷贝 **`-45% / -59%`**、全周期 P99 **`-26%`**（`59.2 → 43.9 s`） | 系统消除预取抖动、排队与 C2C 读放大，将 `L1 + EGM` 拉近至 `layer_wise` 参照水平 |

---

## 2. 横向性能对比（4 节点 16× GB300）

![4N 16× GB300 三工况吞吐与 KV 命中率横向对比](assets/fig1-4n-workload-overview.png)

下表按优势强度从高到低排列三种典型工况，仅保留 **KV 命中率**、**首字延迟（TTFT）** 与 **固定时长吞吐** 三项核心指标（`steady` 表示剔除冷启动后的稳态窗口；全臂 `0 errors`，除外置 `EGM Only` 在工况 1 出现 1 次瞬态读 OOM）。

| 工况（4N 16× GB300） | 对比方案 | KV 命中率 | TTFT P50 / P95 (s) | 固定时长完成量（相对 `L1 Only`） |
|---|---|---|---|---|
| **1. 长思考高迁移**（主战场）<br>`C=256`，活跃工作集约 2× HBM，1,600 GiB 池，900 s | `L1 Only` | `33.6%`（steady） | `3.88 / 27.53`（E2E `90.1`） | `1,786 req`（`1.00×`） |
| | `L1 Sharing` | `46.6%`（steady） | `2.88 / 49.08`（E2E `70.4`） | `2,044 req`（`1.14×`） |
| | `L1 + Mooncake RDMA` | `91.6%`（steady） | `8.87 / 25.51`（E2E `34.6`） | `4,477 req`（`2.51×`，`98.6%` `layer_wise` 参照） |
| | **`L1 + EGM Store`** | **`91.3%`**（steady） | **`9.37 / 26.59`**（E2E **`35.4`**） | **`4,432 req`（`2.48×`，`97.6%` `layer_wise` 参照）** |
| **2. 紧池高压淘汰**（差异化战场）<br>`C=120` burst，512 GiB 写满翻滚，480 s | `L1 Only` / `L1 Sharing` | `11.3%` / `12.7%` | `28.95` / `26.90`（P50） | `429` / `448 req`（`1.00×` / `1.04×`） |
| | `L1 + Mooncake RDMA`（同代） | `53.4%` | `14.06 / 41.83` | `741 req`（`1.73×`） |
| | `L1 + EGM Store`（同代） | `57.0%` | `12.51 / 41.35` | `845 req`（`1.97×`，**`+14.0%` vs RDMA**） |
| | **`L1 + EGM Store`（最新）** | **`69.4%`**（steady `71.7%`） | **`8.98 / 36.35`**（Fanout P99 **`43.85`**） | **`1,071 req`（`2.50×`，`95.0%` `layer_wise` 参照）** |
| **3. 自然生产常态**（证明常态无退化）<br>`C=160`，1,600 GiB 池，900 s | `L1 Only` → **`L1 + EGM Store`** | `54.0%` → **`67.7%`**（全场最高） | `1.27` → **`0.60`**（全场最低 P50） | `1,723` → **`1,998 req`（`+16.0%`，与 RDMA 打平）** |

> **口径与 TTFT P50 倒挂说明**：
> - **为何工况 1 的 `L1 + EGM` steady TTFT P50 高于 `L1 Only`（`9.37 vs 3.88 s`）？** 这是闭环多轮压测的**进度偏差**：`L1 + EGM` 900 s 内推进轮次为 `L1 Only` 的 `2.48×`，平均输入长度达 **`89.7k`**（`L1 Only` 仅 `61.0k`）；同深度窗口（`300–420 s`）下 `L1 + EGM` TTFT P50 为 **`1.02 s`** vs `L1 Only` `3.17 s`（**快 `3.1×`**），全周期均值 TTFT 亦更低（`10.43 vs 11.93 s`，其中纯执行仅 **`0.64 vs 2.04 s`**）。`420 s` 后 `L1 + EGM` 进入 `110k–135k` 深轮次，在途 KV 需求超过单节点 `3.10M` HBM 引发等槽位排队（占均值 TTFT 的 `93.9%`）；而 `L1 Only` 因大量冷重算拖垮 decode（均值 ITL `134.1 vs 37.4 ms`、均值 E2E `102.5 vs 37.0 s`），请求堵在 decode 而非 prefill 队列。
> - **工况 2 版本口径**：`L1 + Mooncake RDMA`（`741 req`）与 `L1 + EGM`（`845 req`）为同代码版本直接对照（**`+14.0%`**）；最新 `L1 + EGM`（`1,071 req`）叠加了防自杀式驱逐与准入前瞻窗口等 §3.2 引擎协同优化，距 `EGM Only`（`layer_wise`，`1,127 req`）差距收窄至 **5.0%**。开启 NVLink TP Fanout 后，全周期 P99 进一步由 `59.20 s` 压降至 **`43.85 s`**（稳态命中 **`72.2%`**，480 s 完成 `1,005 req`）。

![长思考工况 TTFT P50 倒挂根因：上下文深度跃升、HBM 槽位排队分解与 E2E/ITL 对比](assets/fig2-longthink-ttft-analysis.png)

### 横向对比要点

- **对比纯 L1（`L1 Only` / `L1 Sharing`）**：一旦并发与思考间隔将工作集推过 4 节点 HBM（约 550 GiB），纯 L1 命中跌至 `11%–47%`；即便开启跨节点 L1 Peer 共享，工况 1 吞吐也仅增 `+14%` 且热点排队推高 P95 至 `49.1 s`。联合共享 EGM 后命中跃升至 **`70%–91%`**，吞吐放大 **2.2×–2.5×**，P95 同步回落至基线以下。
- **对比 `L1 + Mooncake RDMA`**：大池常态（工况 1、3）下两者吞吐基本打平（差值 `≤ 1%`），`L1 + EGM` 在工况 3 拿到最高命中与最低中位 TTFT，且全部数据流量走机柜内 NVLink-C2C / NVLink，**零 RDMA NIC 带宽占用**；在紧池高淘汰（工况 2）下，`L1 + EGM` 同代即领先 **`+14.0%`**（输出 tokens `+18.6%`）。
- **对比纯 EGM（`layer_wise`）**：两大高压工况均达到 `layer_wise` 参照的 **`95.0%–97.6%`**，稳态 P50 更优，同时保有热前缀 L1 设备间（D2D）直读能力与全程 `0` 读 OOM 稳定性。

---

## 3. 已落地的关键系统优化

本节仅记录针对原有框架与存储栈已有瓶颈的系统性优化（L1 + EGM 集成开发期间引入并已修复的实现缺陷不计入本节）。

### 3.1 紧凑 DSA 索引层 FABRIC 池与独立 EGM Store 接入

- **紧凑 DSA 索引层 FABRIC 池**：原有固定 FABRIC 池不支持稀疏索引层跳过，而 `GLM-5.2-NVFP4` 仅 21/78 层持有独立索引键；补齐按活跃索引层紧凑分配后，单卡节省约 **20 GB HBM**，单页 EGM 对象体积缩至 **2.91 MiB**。
- **独立进程 EGM Store 接入 `SupernodeLinker`**：原有进程内 Mooncake EGM 存在单请求恢复慢 **29%–42%** 及权重页缓存挤占易 OOM 的问题，而原有纯 EGM 仅支持 `layer_wise` 无法与 L1 Peer 联合；改为接入先于推理引擎建池的独立 EGM Store，补齐无副作用 `lookup_coverage()`、异步 `prefetch` 与驱逐门控 `touch_prefix()`（未写满时零额外 touch RPC），实现单请求内「L1 Peer 前缀 + EGM 后缀」拼接恢复。

### 3.2 原有 `SupernodeLinker` 与 `prefetch` 引擎路径优化（收益最大）

针对原有跨节点 `SupernodeLinker` 与 `load_mode="prefetch"` 链路中存在的三大既有瓶颈进行治理（同时惠及 `L1 + Mooncake RDMA`），将 `L1 + EGM` 拉近至 `layer_wise` 参照水平：

1. **跨节点 Peer 租约墙钟偏移拒收与单级失败回算**：原有 Peer pin 依赖调用方绝对墙钟校验，跨节点时钟偏差超出 `(-13 s, +2 s]` 即 100% 拒收，且远端 L1 读取失败直接退回冷重算。改为相对租约有效期（TTL）+ 源端单调时钟校验，并补齐 Peer 失败级联回落至 L2 EGM 后，跨节点 Peer 拒收下降 **95%–99.6%**。
2. **驱逐路径主线程同步 GPU→CPU 阻塞**：原有 `SlotGuard` 在每次 `evict()` 主线程同步将 GPU 槽位列表回传 CPU，导致单次驱逐高达 `61–67 ms`。改为 CPU 侧按 key 卸载与设备侧过滤后，驱逐耗时提速 **32×–81×**（降至 `0.8–2.0 ms`）。
3. **`prefetch` 过早加载被驱逐与 HBM 不足时的自杀式驱逐**：原有 `prefetch` 在请求刚入队时即加载至未加锁 HBM，高排队下 42%–52% 预取 KV 在开算前被驱逐；且 HBM 即使全部驱逐仍放不下时，原有加载路径仍先盲目驱逐在住 KV 再宣告分配失败。引入调度准入前瞻窗口与分配前可行性预检后，长思考工况下 `L1 + EGM` / `L1 + RDMA` 预取存活率分别由 `56.0% / 52.2%` 升至 **`88.1% / 91.5%`**，长思考稳态 P95 下降 **64%**（`73.9 → 26.6 s`），写满工况吞吐再增 **+26.7%**（`845 → 1,071 req`）。

### 3.3 原有 EGM 预取数据面优化消融与写出策略状态（4N 512 GiB 实测）

![系统优化收益阶梯与 EGM 预取数据面消融](assets/fig3-optimization-ablation.png)

针对原有 EGM 单线程预取排队（`p99 = 141–406 ms`）与 TP×4 独立 C2C 读放大，落地了 **4-worker 并行预取 + 单 region 多流分散** 与 **节点内 NVLink TP Fanout**（TP0 单次读 EGM 后经 CUDA FABRIC 池由同机 NVLink 扇出至 TP1–3，C2C 读量降为 **1/4**）。下表及后续配置缩写含义如下：

- `pw`：EGM 并行预取 worker 线程数（`EGMDirectLinker` 参数 `prefetch_workers`，代码默认 `4`；单线程对照设为 `1`）；
- `f0` / `f1`：节点内 NVLink TP Fanout 关 / 开（`EGMDirectLinker` 参数 `prefetch_fanout`，默认 `False`；开启后由 TP0 单次读 EGM 再经同机 NVLink 扇出至 TP1–3）；
- `wt`：写透策略（环境变量 `SGLANG_LINKER_WRITE_POLICY=write_through`，默认 `SGLANG_LINKER_WRITE_THROUGH_THRESHOLD=1`）。

| 配置（4N 512 GiB 写满，480 s，全臂 `0 errors`） | 预取排队 `p99` | TP0 拷贝 `p50 / p99` | 稳态命中率 | 全周期 TTFT P50 / P95 / P99 (s) | 480 s 完成量 | 结论 |
|---|---|---|---|---|---|---|
| 上代基线（防自杀驱逐前，`pw=1, f0, wt`） | `164.9 ms` | — | `60.2%` | `12.51 / 41.35 / 51.26` | `845 req` | 历史基线 |
| **同版基线（`pw=1, f0, wt`）** | `141.3 ms` | `34.8 / 172.4 ms` | `71.7%` | **`8.98`** `/ 36.35 / 59.20` | **`1,071 req`** | 证明主吞吐跃升来自 §3.2 引擎协同 |
| **+ 多线程预取**（`pw=4, f0, wt`） | **`0.2 ms`** | `41.7 / 153.5 ms` | `70.3%` | `10.64 / 35.67 / 60.62` | `1,009 req` | 排队清零，但 4× C2C 读放大与 P99 仍在 |
| **`+ 多线程 & TP Fanout`（`pw=4, f1, wt`）** | **`0.2 ms`** | **`19.1 / 70.0 ms`**（`-45%/-59%`） | **`72.2%`** | `10.72 /` **`34.74 / 43.85`**（P99 `-26%`） | `1,005 req` | 队列清零、C2C 读量减 4×、**P99 显著收口** |

- **数据面策略结论**：收益需拆成两步看——仅开启 `pw=4, f0` 已彻底消除预取排队队头阻塞（`141.3 → 0.2 ms`）；再开启 `prefetch_fanout=True`（`pw=4, f1`）后，480 s 完成量较 `pw=4, f0` 基本持平（`1,009 → 1,005 req`），TP0 C2C 拷贝较 `pw=4, f0` 再降 `-54% / -54%`（较 `pw=1, f0` 为 `-45% / -59%`），`evicted_before_load` 降至 `2.50%`，全周期 TTFT P99 较 `pw=4, f0` 压降 **`-27.7%`**（`60.62 → 43.85 s`；较 `pw=1, f0` 为 `-26%`，burst 峰值 P99 `67.0 → 40.1 s`）。需要如实说明：在这一单臂 480 s 紧池测试中，`pw=4` 两臂完成量（`1,009 / 1,005 req`）较单臂 `pw=1`（`1,071 req`）低约 `6%`，目前不能排除单次运行波动或并发预取竞争影响（尚未做 ABBA 重复）；`prefetch_fanout` 更适合作为高并发 / 大集群场景下保护 C2C 带宽与收口尾延迟的开关。
- **写出策略状态**：当前默认采用 `write_through`（`wt`，`write_through_threshold = 1`；延迟写透 `write_through_threshold = 2` 此前已证伪，吞吐 `-9.7%`）。按 HiCache 驱逐触发语义重做的 `write_back` 已完成代码实现与 CPU 单测，待 4N 紧池 GPU 复测；先前低水位异步预写原型不符合真正的 HiCache 驱逐触发 `write_back` 语义，已明确剔除，不计入本表。

---

## 4. 更大规模扩展（8 节点 32× GB300 实测）

![4N 至 8N 32× GB300 近线性扩展与 8 节点输出均衡](assets/fig4-8n-scaling-balance.png)

8N 扩展验证采用同一高迁移长思考轨迹，`C=512`、900 s、全域 3,200 GiB 共享 L2/L3，比较 `L1 Only`、`L1 + Mooncake RDMA`、`L1 + EGM Store` 与 `EGM Only`（`layer_wise`）参照臂。全臂 `0 errors`。

| 方案（8N 32× GB300，长思考 `C=512`） | KV 命中率（steady） | TTFT P50 / P95（E2E P50，s） | 900 s 完成量（相对 `L1 Only`） | 相对 4N 扩展倍率 |
|---|---|---|---|---|
| `L1 Only` | `30.3%` | `4.11 / 24.09`（`93.91`） | `3,484 req / 2.430M tok`（`1.00×`） | `1.95×`（`1,786 → 3,484 req`） |
| `L1 + Mooncake RDMA` | `91.7%` | `8.38 / 27.25`（`34.65`） | `8,979 req / 6.402M tok`（`2.58×`） | `2.01×`（`4,477 → 8,979 req`） |
| **`L1 + EGM Store`（`pw=4, f0`）** | **`91.4%`** | **`8.37 / 27.99`**（**`35.81`**） | **`8,858 req / 6.320M tok`（`2.54×`，`97.9%` `layer_wise` 参照）** | **`2.00×`（`4,432 → 8,858 req`）** |
| `L1 + EGM Store`（`pw=4, f1`）* | `90.0%` | `8.26` / **`24.69`**（`34.87`） | `8,433 req / 5.995M tok`（`2.42×`） | —（1 节点初版 OOM 降速，见下注） |
| `EGM Only`（`layer_wise`） | `91.9%` | `9.42 / 25.54`（`35.02`） | `9,046 req / 6.446M tok`（`2.60×`） | `1.99×`（`4,540 → 9,046 req`） |

- **`L1 + EGM Store` 达成近线性扩展且零延迟退化**：4N `L1 + EGM`（`4,432 req`）使用 `pw=1, f0`，8N（`8,858 req`）使用 `pw=4, f0`（带 10 s 并发爬升），请求数扩展 `1.999×`、输出 tokens `3.155M → 6.320M` 扩展 `2.003×`；E2E P50 基本持平（`35.4 → 35.81 s`），均值 ITL 反而略优（`37.4 → 37.1 ms`），8 节点负载差异仅 **`CV = 1.4%`**。
- **规模扩大后仍优于 `L1 + Mooncake RDMA` 且无 RDMA 带宽占用**：`L1 + EGM` 全周期 TTFT P50 / P99 为 **`7.10 / 37.30 s`**，优于 `L1 + RDMA` 的 `7.73 / 40.01 s`（P95 基本持平：`29.32 vs 29.36 s`）；排队剔除后的纯执行 TTFT 均值也更低（**`0.62 vs 0.69 s`**），且全部 L2 流量保留在机柜内 NVLink-C2C / NVLink。
- **图 4 口径说明**：Panel B 每节点输出 tokens（`807.6k–847.4k`，均值 `825.4k`，合计 `6.60M`）为全周期服务端统计，包含 warmup 与收尾；上表 `6.320M` 为固定 900 s 正式窗口截断口径。
- **`*` `pw=4, f1` 说明**：7/8 个健康节点平均生成 **`848.4k`** tokens（较 `pw=4, f0` 的 `825.4k` **`+2.8%`**），TP0 C2C 拷贝 `p50 / p99` 降至 **`17.7 / 53.5 ms`**（`-46% / -36%`），steady TTFT P95 降至 **`24.69 s`**；剩余 1 个 HBM 更紧的节点在激活峰值触发 lazy primary-context OOM（仅 `324.3k` tok），已通过启动期预初始化修复，待 8N 整臂复测。

---

## 5. 必要参数设置与评估口径

- **测试平台与模型**：单 NVL72 NVLink Fabric 域 GB300（`4N / 8N × TP4`），`GLM-5.2-NVFP4`（`FP8 KV`、`page_size = 64`、紧凑 DSA 索引层 `21/78`）；单节点 HBM 预算常规 / 长思考 `3.10M` tokens、紧池高压 `2.56M` tokens；路由 `sgl-router`（`cache_aware` + `SupernodeBalance` + Prefix-Home，解除默认每 worker 64 并发上限）。
- **关键功能参数与默认值**：
  - 跨节点 L1 池：`SGLANG_GLM_DSA_FIXED_FABRIC_POOL=1`；
  - 调度与写出：`SGLANG_LINKER_PREFETCH_LOOKAHEAD`（准入前瞻窗口，配 TP 秩 MIN 共识门控）、`SGLANG_LINKER_WRITE_POLICY`（默认 `write_through`）、`SGLANG_LINKER_WRITE_THROUGH_THRESHOLD`（默认 `1`）；
  - EGM 预取数据面（`EGMDirectLinker`）：`prefetch_workers`（默认 `4`）、`prefetch_fanout`（默认 `False`）、`touch_prefix` + `touch_gate="evict"`（默认开启，未驱逐时零额外 touch RPC）。
- **对比口径与适用边界**：`L1 Sharing` / `L1 + Mooncake RDMA` / `L1 + EGM Store` 均采用 `load_mode="prefetch"`，`EGM Only` 参照臂采用 `load_mode="layer_wise"`；`steady` 为剔除冷启动后的稳态窗口；固定时长完成量按正式段 `900 s` / `480 s` 截断统计。EGM Store 依赖 Grace CPU 内存与同域 NVLink-C2C / NVLink FABRIC，仅适用于单 NVL72 域 GB200 / GB300，当前支持 FULL MHA / MLA / 紧凑 DSA + TP（暂不支持跨域、x86 节点、PP/CP、Mamba hybrid 与 SWA）。

---

<details>
<summary>补充明细：完整指标与审计佐证数据（按需展开）</summary>

- **8N 长思考输出 tokens 与 16-store EGM 审计（`C=512`，900 s）**：
  - 输出 tokens：`L1 Only` `2.430M`、`L1 + Mooncake RDMA` `6.402M`、`L1 + EGM` `6.320M`、`L1 + EGM + TP Fanout` `5.995M`、`EGM Only` `6.446M`。
  - 16 个 EGM Store 合计 `committed = 1,331,626`、`evicted = 206,122`（`15.5%`）、`used = 3,200 GiB`；TP0 审计 **`7,190 / 7,190`** 预取 100% 成功、**`0` `evicted_before_load`**、`queue_ms p99 = 0.20 ms`（仅 `5 / 7,190` 超过 `1 ms`）、`copy_ms p50 / p99 = 32.6 / 83.4 ms`、`total_ms p50 / p99 = 50.6 / 285.5 ms`。
- **三工况全量参照（含输出 tokens 与 `EGM Only` `layer_wise` 参照）**：
  - 长思考高迁移（900 s）：`L1 Only` `1.246M tok`、`L1 Sharing` `1.429M tok`、`L1 + Mooncake RDMA` `3.193M tok`、`L1 + EGM` `3.155M tok`、`EGM Only (layer_wise)` `4,540 req / 3.232M tok`（steady 命中 `91.86%`，P50/P95 `9.85 / 23.67 s`，1 次瞬态读 OOM）。
  - 紧池写满高压（480 s）：`L1 Only` `202.7k tok`、`L1 Sharing` `212.9k tok`、`Mooncake Only` `695 req / 406.4k tok`、`L1 + Mooncake RDMA` `445.8k tok`、`L1 + EGM` 上代 `528.7k tok` → 同版 `pw=1` `738.3k tok` / `pw=4, f0` `1,009 req / 673.0k tok` / `pw=4, f1` `656.2k tok`、`EGM Only (layer_wise)` `1,127 req / 757.2k tok`（steady 命中 `79.90%`，P50/P95 `10.82 / 27.44 s`）。
  - 自然生产常态（900 s）：`L1 Only` `1.099M tok`（P95 `110.28 s`）、`L1 Sharing` `1,686 req / 1.084M tok`（P50/P95 `0.65 / 111.67 s`）、`L1 + Mooncake RDMA` `2,018 req / 1.385M tok`（命中 `67.21%`，P50/P95 `0.73 / 85.74 s`）、`L1 + EGM` `1,998 req / 1.372M tok`（外置命中 `131.2M vs 118.3M` tok，旧版单线程预取 P95 `93.47 s`）。
- **EGM 数据面细分审计（4N 512 GiB）**：
  - 写透带宽占空比仅 **0.86%–1.69%**（单次写 `p50 = 2.1–3.5 ms`），证实写带宽并非瓶颈。
  - `pw=4, f1` 单次预取细分（TP0 p50 / p99）：控制面 `acquire_ms` `2.6 / 7.1 ms`、等待前向释放复用页 `ready_ms` `41.9 / 201.2 ms`、C2C `copy_ms` `19.1 / 70.0 ms`、同机 NVLink 扇出 ACK 等待 `24.9 / 109.2 ms`、`evicted_before_load` `2.50%`（`28/1,121`，对比 `pw=1` `2.90%`、`pw=4, f0` `3.33%`、上代 `4.59%`）。

</details>
