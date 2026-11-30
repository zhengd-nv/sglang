# NVL72 L2 sharing：GB300 上的实测（`egm` 与 Mooncake RDMA）

一个 NVL72 域里的多个 SGLang Engine 共用一份 KV cache 二级缓存（L2）：前缀 KV 写一次，域内任何 Engine 都能读回 HBM，不必重算。
本分支的 `egm` 后端把 L2 放在各节点的 Grace 内存（EGM）里、经 NVLink 读写；本文把它与经 RDMA 访问的 Mooncake Store 对比。

状态截至 2026-11-27。本文只写 GB300 NVL72 上实测过的结论与源码核对的结果，没测的部分在各节与「没测 / 已知限制」里写明。
本目录脚本的用法（两节点演示）与 GB200 上的实测（含与 HiCache 的对比）见 [`README-GB200.md`](README-GB200.md)；EGM master 的设计与协议见 [`egm-l2-master-reference.md`](egm-l2-master-reference.md)。

下文 **E** = 本分支的 `egm` 后端，**R** = Mooncake Store 经 RDMA。

## 结论

1. **两者读回的 KV 都正确。** 尾部 logprob 对首次计算的最大偏差：E 从 L2 读回 0.12–0.35，R 0.13–0.26；同一服务 GPU 命中 0.10–0.37，新服务从零重算 0.12–0.36，同一量级（第 1 节）。
2. **排队不主导 TTFT 时（C=32，L2 读回约占 prompt 的 20%），E 与 R 的吞吐差在 3% 以内**：四种路由下 E ÷ R 为 1.002–1.026。路由策略本身的影响（5–10%）比后端大（第 2、3 节）。
3. **要从 L2 读回的请求，E 的延迟稳定更低。** C=32、`least_requests` 下 E、R 交错各跑三臂，吞吐相同（945 tok/s），迁移轮（上一轮在另一个 Engine 上）的 TTFT 中位数 E 358 ms、R 512 ms（低约 30%），
   全部请求的 TTFT 中位数 255 / 293 ms（低 13%），未迁移轮相同；三项延迟里 E 三臂与 R 三臂的范围都不重叠（第 3 节）。
4. **L2 读回多时（C=64，约占 prompt 的 65%），E 的吞吐高 7–10%、ITL p50 低 12–15%**（只计没崩的臂）。R 的按层读取分组与在途数加倍、或 4 个 rank 各读一份，三种 R 配置的吞吐相差不到 2.5%。
   把输出固定为 256 token、让每个输出 token 摊到的 L2 读回增到约 3 倍，吞吐差没有放大（E ÷ R = 1.065），R 的 prefill 长 44%（第 2 节）。
5. **E 偶发崩溃，全在 TP0（GPU 0）**：C=64 时默认配置 23 臂崩 6 次，抓到 dmesg 的都是 Xid 13 CGA 异常；R 11 臂 0 次。把 MoE 后端换成 cutlass、或让 4 个 rank 都跑读拷贝，照样崩、仍只崩 GPU 0；
   4 节点、每 Engine 16 个 lane 的 cache_aware 也崩过 1 次。出错的 kernel 没有定位（第 6 节）。
6. **全域 store 写满后（160 GiB，`random` 路由，C=32），结果取决于 E 每节点的 store 布局。** 每节点 NUMA 0 / NUMA 1 各一个 40 GiB store 时，E 比 R 低约 20%（同一对节点交错 6 臂，589 vs 744 tok/s），
   差在迁移轮的 L2 命中上（76–78% vs 84%），GPU 命中相同；每节点只在写入方的 NUMA 0 开一个 80 GiB store 时，E 与 R 持平（730 vs 744 tok/s，迁移轮命中 83–85% vs 84%），1 h 运行也持平（813 vs 791 tok/s）。
   两种布局只差在有没有只作溢写区的 NUMA 1 store，它写满后淘汰 0 次（第 4 节）。
7. **单个请求从 L2 恢复，R 的开销是 E 的 1.8–2.0 倍**（0.32–0.74 s 对 0.17–0.42 s），单个请求单独跑时落到 TTFT 上只差 2–6%（第 5 节）。
8. **两者在 DSA 上都只由 TP rank 0 存一份**，同样的主机内存放得下同样多的前缀（第 1 节）。

## 比较的两种后端

sglang 侧两者走同一条路：关 HiCache、开 direct external linker、`--hicache-write-policy write_through`。
GLM-5.2 的 DSA KV 在各 TP rank 上相同，两个 linker 都只让 rank 0 写（`offload_owner = not rank_replicated or tp_rank == 0`），读回时 rank 0 读、逐层广播给其余 rank（E 配 `"broadcast": true`，R 开 `--enable-linker-mla-dedup`）。

| | E：本分支的 `egm` | R：Mooncake Store，上游 main `66fb940e` |
|---|---|---|
| linker | `--unified-cache-external-linker-backend dynamic`，`EGMDirectLinker`；配置 `"write_store"`（本节点 NUMA 0 的 store）、`"master"`、`"broadcast": true` | `--unified-cache-external-linker-backend mooncake`；`protocol` 为 `rdma`，每节点 4 个 RoCE VF；按层读取 4 层一组、2 组在途（本分支的 `load_layers_per_call` / `load_inflight`）|
| L2 内存 | 每节点每 NUMA 一个 store 进程，持有 Grace 内存；每域一个 EGM master | 每个 TP rank 进程向 Mooncake 挂一个 segment（主机内存，`global_segment_size` 由 sglang 按 TP 均分）；一个 Mooncake master |
| 数据怎么搬 | rank 0 的 GPU 发拷贝 kernel（`kv_peer_read`），经 NVLink / C2C 读写 Grace 内存 | 网卡经 RDMA 直接读写 rank 0 的显存，GPU 不发拷贝 kernel |
| 写到哪 | 本节点 NUMA 0 的 store；不淘汰就放不下时，写到 master 选的有空闲的 store（溢写）；全都满了，在本节点 NUMA 0 按 LRU 淘汰 | master 在全部 segment 里随机放置（默认策略；sglang 没传 `preferred_segments`）|
| 淘汰 | 只在写入方本地的 store 内，按页 LRU | master 全局：用量超过 90% 时每轮淘汰约 5% |
| 查找与读 | 查找（问 master）不加 Pin；读前按 store `acquire`，整批加 Pin | 查找（`batch_exists_v2`）不发租约；读前 `batch_get_session_start`，master 发读租约 |
| 每页对象 | 1 个（latent KV 与 indexer K 在一起）| 2 个（KV、indexer K 各一个）|
| Engine 退出后 | KV 留在 store 进程里，新 Engine 能读回 | segment 是 Engine 进程的内存，随进程释放 |

- **R 的显存注册**：节点没有 nvidia-peermem。sglang 的 Mooncake linker 把 GPU 上的 KV 池注册给 Mooncake（`register_buffer`，失败即报错），
  Mooncake `66fb940e` 对显存在没有 peermem 时导出 dma-buf（`cuMemGetHandleForAddressRange`）再 `ibv_reg_dmabuf_mr`；运行中注册没有报错。
  日志里每个 rank 16 MiB 的 `Registering local memory` 是 Mooncake client 的本地缓冲，不是 KV 池。
- R 不是本目录脚本里的 `BACKEND=mooncake`：那是 Mooncake 的 nvlink transport 加独立的 EGM provider，GB300 上没测。

## 环境与负载

- **硬件**：GB300 NVL72，每节点 4 GPU + 2 Grace（GPU 0/1 在 NUMA 0，GPU 2/3 在 NUMA 1），单卡 HBM 284,208 MiB（`nvidia-smi`），驱动 580.159.03；
  计算网络每节点 4 个 RoCE VF，没有 nvidia-peermem。两节点的实验都在同一个 NVL72 域内（ClusterUUID 相同）。
- **软件**：镜像 `lmsysorg/sglang:nightly-dev-cu13-20261103-797af717`（sglang-kernel 0.4.10、flashinfer 0.7.2、torch 2.14.1+cu130）；
  sglang 为本分支 `0ae90de3a0`，Rust 扩展取自该镜像（崩溃排查另加过默认关闭的调试开关，见第 6 节）；
  Mooncake 上游 main `66fb940e`（0.3.14），自编 master 与 Python store 扩展；`sglang_router` 0.3.2；[agentx-harness](https://github.com/SemiAnalysisAI/agentx-harness) 1.0.13。
- **模型与服务**：`nvidia/GLM-5.2-NVFP4`（HF `53e0691e`），每节点一个 TP4 Engine；overlap 调度、CUDA Graph、chunked prefill 16384、page size 64、fp8 KV、上下文 262,144，
  其余用默认（`--mem-fraction-static` 自动取 0.901）。每个 Engine 的 GPU KV 池约 3.15M token（E 3,148,736，R 3,162,432）。
- **与 cookbook 的差别**（`GLM-5.2.mdx` 的 GB300 NVFP4 agentic 配方）：cookbook 的聚合 TP4 配方只有并发 1 一个点（MTP 4-1-5、HiCache 100 GB/rank、chunked prefill 8192、上下文 1M），
  更高并发的都是 PD 分离；这里是两个聚合 TP4 Engine，并发 16–64。没开 MTP（linker 不覆盖 MTP 的 draft 层）；L2 用 E / R，没开 HiCache
  （direct linker 不能与 `--enable-hierarchical-cache` 同开）；router 用 `sglang_router`，不是 Dynamo。
- **L2 容量**：E 每节点 2 × 300 GiB store，全域 1200 GiB；R 每个 TP rank 150 GiB segment，全域 8 × 150 = 1200 GiB。写满实验另见第 4 节。
- **负载**：agentx-harness 回放真实的 Claude Code 会话（`semianalysis_cc_traces_weka_062126_256k`，393 条会话，单个请求不超过 256K token），
  多轮、闭环、保留轮间的思考时间；两个 Engine 前面一个 router；先 warmup，再测 900 s。

  ```bash
  agentx profile --url http://<router> --endpoint-type chat --model <served-model-name> \
    --tokenizer <GLM-5.2-NVFP4 路径> --public-dataset semianalysis_cc_traces_weka_062126_256k \
    --concurrency <C> --benchmark-duration 900 --max-context-length 262144 \
    --use-server-token-count --random-seed 20261108
  ```

| 指标 | 含义 |
|---|---|
| C | 同时回放的会话数（两个 Engine 合计）|
| out tok/s | 测量阶段两个 Engine 合计的输出吞吐；E ÷ R 为两者之比 |
| 命中 | `cached_tokens ÷ prompt_tokens`；按来源分 GPU 与 L2（sglang `/metrics` 的 device / host）|
| 迁移轮 | 同一会话的上一轮在另一个 Engine 上的轮次。它的前缀不在本 Engine 的 GPU 上，只能从 L2 读回或重算 |
| 排队占 TTFT | pooled = Σ排队 ÷ ΣTTFT（由少数长等待主导）；median = 逐请求「排队 ÷ TTFT」的中位数 |
| 路由 | `sglang_router` 的 `cache_aware`（前缀亲和）、`random`；`least_requests` = `power_of_two` 加 `SGLANG_ROUTER_P2C_LOAD_METRIC=least_requests`（按 router 在途请求数）；`p2c_tokens` = 同上取 `tokens`（按 Engine 上报的已用 KV 与排队 token）|

## 实测

### 1. 正确性

**E，单节点**：GLM-5.2-NVFP4 的前 8 层，TP4，store 2 × 16 GiB 加 master。第一个 Engine 从零计算并写透 2048 / 16384 / 32768 token 的前缀（各 2 个）；
停掉后起新 Engine（GPU 缓存为空），整段从 store 读回（1,600 / 1,600 页）。指标是 teacher-forced 尾部 8 个 token 的 logprob 对首次计算的最大差：

| | 2048 | 16384 | 32768 |
|---|---|---|---|
| 同一 Engine，GPU 命中 | 0.101 | 0.271 | 0.144 |
| 新 Engine，rank 0 读后广播 | 0.124 | 0.346 | 0.184 |
| 新 Engine，各 rank 各读 | 0.116 | 0.188 | 0.216 |
| 新 Engine，不开 L2、从零重算 | 0.121 | 0.266 | 0.278 |

**E，两节点**：Qwen2-1.5B TP1，读方 GPU 缓存为空，从另一节点的 store 读回（空闲，生成 8 token，8 次）：8/8 命中、输出与写方一致；
16384 前缀恢复 p50 41 ms、重算 93 ms（2048：34 / 40 ms）。一次 16384 恢复，store 所在节点的 GPU 0 发出 447 MiB，读方 GPU 收到 447 MiB。
master 的功能检查全部通过：经 master 发现另一节点的 store、溢写到两个 store 后拼回整段、store 重启后重新导入、master 被杀后退回直接问各 store。

**R**：segment 在 Engine 进程里，换新 Engine 就读不回，所以在同一个 Engine 上测：从零计算并写透 → GPU 命中再算一次 →
写透落定后 `POST /flush_cache` 清掉 GPU 上的前缀缓存 → 再算一次，这次整段从 Mooncake 读回（L2 命中 102,400 token，master 记 3,200 个对象读取，每页 2 个）。
模型与前缀同上，每个 Engine 32 GiB segment。

| | 2048 | 16384 | 32768 |
|---|---|---|---|
| 同一 Engine，GPU 命中 | 0.158 | 0.365 | 0.247 |
| 同一 Engine，flush 后从 L2 读回 | 0.130 | 0.152 | 0.260 |
| 新 Engine，不开 L2、从零重算 | 0.178 | 0.325 | 0.362 |

R 的日志里四个 rank 都是 `rank_replicated=True`，只有 TP0 `offload_owner=True`：R 在 DSA 上也只由 rank 0 写一份。

### 2. 并发与排队（`least_requests` 路由，store 未写满）

| C | 排队占 TTFT（pooled / median）| L2 读回占 prompt | E / R out tok/s | E ÷ R | 说明 |
|---|---|---|---|---|---|
| 16 | 8–11% / 1% | 约 8% | 579.5 / 601.5 | 0.963 | 每 Engine 平均只跑 3–3.4 个请求。E 多出的 ITL 集中在测量的前三分之一（三段 ITL 均值 E 23.8 / 17.6 / 10.4 ms，R 13.3 / 17.4 / 10.2 ms）；E 是作业的第一臂，顺序的影响没有排除 |
| 32 | 20–23% / 2% | 约 20% | 955.1 / 936.3 | 1.020 | TTFT p50 0.25 / 0.31 s，prefill 均值 0.49 / 0.53 s |
| 64 | 86–87% / 6–7% | 约 65% | 1,323.7–1,354.6 / 1,239.2–1,250.7 | 约 1.07 | E 4 臂、R 3 臂（其中 6 臂在同一对节点上），只计没崩的 E 臂（第 6 节）。ITL p50 E 23.3–23.8 ms，R 26.4–27.6 ms。E 的 NUMA 0 store 在测量中写满、开始溢写，全域没有写满。另一对节点上的复测见下 |

排队集中在成批到达的少数请求上（C=64 时排队 p50 ≤ 0.06 s、p90 13–18 s），所以两种口径分得很开。

**R 的配置**（C=64，另一对节点，按表中顺序各一臂，R 默认在首尾各一臂）：

| 配置 | out tok/s | TTFT p50 s | ITL p50 ms | prefill 均值 s |
|---|---|---|---|---|
| R 默认 | 1,219.7 / 1,222.6 | 1.54 / 1.57 | 26.0 / 26.1 | 0.65 / 0.66 |
| R 按层读取 8 层一组、4 组在途 | 1,239.3 | 1.47 | 26.8 | 0.65 |
| R 不做 MLA 去重（4 个 rank 各读一份，master 的读取条目约 3.8 倍）| 1,248.9 | 2.53 | 26.1 | 0.69 |
| E（拷贝 kernel 16 个 block，见第 6 节）| 1,341.2 | 1.14 | 22.9 | 0.48 |

R 的三种配置之间相差不到 2.5%；E ÷ R 默认 = 1.098。

**输出固定 256 token**（C=64，`least_requests`；agentx 加 `ignore_eos` 与 `max_tokens` 256，每个请求的输出都正好 256 token）：平均输出从约 720 token 降到 256，
测量窗口内完成的请求多约 30%，每个输出 token 摊到的 L2 读回约 220–236 token（自然输出长度时约 77）。同一对节点按 E、R、R′、E、R′、R 交错（R′ = 8 层一组、4 组在途）：

| 配置（各 2 臂）| out tok/s | TTFT p50 s | prefill 均值 s | decode 均值 s | ITL 均值 ms |
|---|---|---|---|---|---|
| E（16 个 block）| 621.9 / 629.3 | 4.69 / 4.17 | 1.49 / 1.44 | 6.95 / 6.88 | 27.3 / 27.0 |
| R 默认 | 589.1 / 586.0 | 5.08 / 5.55 | 2.10 / 2.11 | 7.65 / 7.33 | 30.0 / 28.8 |
| R′ | 551.1 / 555.3 | 6.29 / 6.50 | 2.45 / 2.37 | 7.86 / 7.79 | 30.8 / 30.6 |

E ÷ R 默认 = 1.065，不比自然输出长度时大；R 的 prefill 长约 0.6 s（+44%），decode 长约 0.6 s（+8%）。命中各臂都是 91.6–92.9%，没有崩溃。

### 3. 路由（C=32，store 未写满）

| 路由 | 迁移率 | E / R out tok/s | E ÷ R | TTFT p50 ms E / R | 排队占 TTFT（pooled）E / R | ITL 均值 ms E / R | 每 Engine L2 读回 token | 迁移轮 prefill 均值 s E / R |
|---|---|---|---|---|---|---|---|---|
| `cache_aware` | 0% | 1,033.2 / 1,027.9 | 1.005 | 189 / 190 | 9% / 9% | 15.5 / 14.7 | 0.4–1.3M | —（几乎没有迁移轮）|
| `random` | 51–52% | 1,011.4 / 985.5 | 1.026 | 214 / 224 | 13% / 18% | 15.5 / 16.1 | 13–16M | 0.31 / 0.39 |
| `p2c_tokens` | 36% | 942.5 / 940.7 | 1.002 | 242 / 321 | 22% / 15% | 21.6 / 22.1 | 15–20M | 0.51 / 0.61 |
| `least_requests`（另一对节点，即第 2 节 C=32）| — | 955.1 / 936.3 | 1.020 | 255 / 306 | 23% / 20% | 21.4 / 22.2 | 14–21M | — |

- 6 臂 0 出错，命中 91.6–93.0%；迁移轮命中 96–97%，两者都接住了迁移。
- E 只在迁移轮的 prefill（含 L2 读回）上快 0.08–0.10 s。
- `cache_aware` 与 `random` 的吞吐比 `p2c_tokens`、`least_requests` 高 5–10%，ITL 低约 30%。

**TTFT 重复臂**（`least_requests`，C=32，另一对节点按 E R R E E R 交错）：迁移率约 35%，每个迁移轮从 L2 读回 37–42K token，服务端排队占 TTFT 18–27%。

| 臂（顺序）| out tok/s | TTFT p50 ms | 未迁移轮 TTFT p50 ms | 迁移轮 TTFT p50 ms | 迁移轮 prefill p50 ms |
|---|---|---|---|---|---|
| E（1）| 949.3 | 252 | 194 | 340 | 229 |
| R（2）| 947.8 | 294 | 197 | 515 | 390 |
| R（3）| 945.7 | 287 | 190 | 538 | 408 |
| E（4）| 947.2 | 255 | 191 | 401 | 296 |
| E（5）| 939.0 | 258 | 194 | 333 | 238 |
| R（6）| 942.3 | 298 | 203 | 482 | 349 |

- 平均：吞吐 E 945.2 / R 945.3 tok/s；TTFT p50 255 / 293 ms；迁移轮 TTFT p50 358 / 512 ms；迁移轮 prefill p50 254 / 382 ms。E 三臂与 R 三臂在后三项上范围不重叠。
- 同一后端各臂之间迁移轮 TTFT p50 差 10–20%，E 与 R 之间差约 150 ms。ITL p50 E 低约 2%，TTFT p90 低约 6%。

**Engine 摘除（4 节点）**：4 个 TP4 Engine（每节点一个），`cache_aware`、C=64（每 Engine 16 个 lane），store 每节点 150 / 150 GiB（全域不写满）；测量第 450 s 从 router 摘掉一个 Engine（store 不动）。同一组节点按 E R R E 交错：

| 臂（顺序）| out tok/s | TTFT p50 ms | 摘除后 0–120 s 吞吐 | 被摘除挪走的轮：数 / 命中 / TTFT 均值 | 迁移轮：数 / TTFT p50 ms |
|---|---|---|---|---|---|
| E（1）| 1,734.0 | 192 | 2,632 | 15 / 98% / 1.3 s | 19 / 435 |
| R（2）| 1,775.4 | 197 | 2,517 | 13 / 98% / 0.7 s | 19 / 862 |
| R（3）| 1,917.4 | 198 | 2,652 | 14 / 99% / 1.1 s | 18 / 476 |
| E（4）| 1,978.5 | 194 | 2,601 | 21 / 98% / 0.3 s | 26 / 329 |

- 吞吐按 E R R E 平均 1,856 / 1,846 tok/s；四臂依次上升（臂序）。摘除只挪走 13–21 个轮次，两者都从 L2 读回、命中 98–99%；每臂 18–26 个迁移轮，同一后端两臂之间的差与 E / R 之间的差一样大。

### 4. store 写满后的稳态

全域容量缩到 160 GiB：E 每节点 2 × 40 GiB store；R 每个 TP rank 20 GiB segment（8 × 20 GiB）。`random` 路由、C=32；同一对节点上按 E → R → R → E 跑四臂，臂间清空 L2。

| 臂（顺序）| out tok/s | 完成请求 | TTFT p50 / p90 s | 迁移率 | 迁移轮命中 | 迁移轮需新算 token（均值）| 未迁移轮命中 | 排队占 TTFT（pooled）| ITL p50 ms |
|---|---|---|---|---|---|---|---|---|---|
| E1（1）| 704.9 | 1,058 | 0.30 / 7.96 | 52% | 78% | 17.8K | 93% | 53% | 17.7 |
| R2（2）| 845.7 | 1,158 | 0.22 / 6.45 | 50% | 87% | 10.9K | 94% | 53% | 15.8 |
| R3（3）| 697.6 | 1,041 | 0.33 / 10.34 | 50% | 83% | 14.2K | 91% | 65% | 16.5 |
| E4（4）| 540.2 | 913 | 0.44 / 18.67 | 52% | 75% | 20.0K | 87% | 71% | 16.8 |
| 对照：1200 GiB 未写满（第 3 节 `random`）E / R | 1,011.4 / 985.5 | 1,317 / 1,297 | — | 51–52% | 96% / 96% | 3.4K / 3.9K | 96% / 96% | 13% / 18% | — |

- **吞吐**：写满后从约 1,000 tok/s 降到 540–846，迁移轮命中从 96% 降到 75–87%。两组相邻的 E / R 里 R 都领先：R2 ÷ E1 = 1.20，R3 ÷ E4 = 1.29；
  R 的迁移轮命中高 8–9 个百分点，迁移轮要新算的 token 少 29–39%。同一后端两次之间差 21–30%（E 540–705，R 698–846）。
- **E 的 store**：两节点的 NUMA 0 在测量开始后 48–54 s 写满，之后每臂各淘汰 13.1–17.2 万页；写入时本 store 已有的只有 0.3–1.6 万页。
  NUMA 1 在 109–135 s 被溢写填满（各 14,068 页，40 GiB），**之后淘汰 0 次**，测量期内仍提供 rank 0 读入页的 26–38%。rank 0 读入的页有 75–82% 来自另一节点的 store。
- **E 的写入**：写满后约 95% 的 offload 变成「本地不淘汰被拒 → 本地淘汰」两步，每批多约 3–4 ms；offload 整次耗时 p99 约 300 ms，与未写满时相同。
- **R 的 master**：占用一直在 139.7–141.1 GiB（约 88%），每臂 104–109 轮淘汰、共淘汰 54–57 万个对象（772–809 GiB），分配失败 0、读取查询失败 0；
  8 个 segment 结束时各占 17.2–17.9 GiB。
- **查找与 Pin 之间被淘汰**：E4 臂 warmup 中出现一次。B 的 Engine 查到的 1,905 页在 A 的 NUMA 0 store 上，Pin 之前被 A 的写入淘汰；
  按读失败处理，4 个请求撤回、整段重算（其中一个 233K token），客户端没有报错。R 的查找同样不发租约、读之前才取，同样有这个窗口。
  本节全部写满臂合计（含下面的布局对比与 1 h 运行）：E 默认布局 6 臂 3 次、E 单 store 布局 3 臂 3 次、R 6 臂 0 次。
  读失败的请求按 `unified_cache_external_linker_load_failure=recompute`（默认）重新排队，但正在分块 prefill 的请求不重排、以 503 结束（scheduler 里注明分块请求重排还不安全）：E 单 store 的一臂因此有 2 个请求在客户端出错。
- 作业期间两节点的 dmesg 没有新的 Xid；E1 的 1 个出错是 router 往 B 转发时连接失败，请求没到 Engine。

**store 布局对比**（另一对节点，按表中顺序交错 6 臂；全域容量都是 160 GiB）：E 默认 = 每节点 NUMA 0 / NUMA 1 各 40 GiB；
E 单 store = 每节点只在写入方的 NUMA 0 开一个 80 GiB store，没有只作溢写区的 store；R = 每个 TP rank 20 GiB segment。

| 臂（顺序）| 布局 | out tok/s | TTFT p50 / p90 s | GPU 命中 | 迁移轮命中 | 未迁移轮命中 | 未命中（全部 / 迁移轮）|
|---|---|---|---|---|---|---|---|
| 1 | E 默认 | 564.5 | 0.31 / 14.4 | 72.3% | 76% | 90% | 19.8% / 26.8% |
| 2 | E 单 store | 773.8 | 0.29 / 8.2 | 72.0% | 83% | 93% | 14.3% / 19.9% |
| 3 | R | 734.8 | 0.30 / 8.4 | 72.1% | 84% | 91% | 15.4% / 18.9% |
| 4 | R | 753.1 | 0.27 / 9.2 | 74.5% | 84% | 93% | 14.3% / 18.0% |
| 5 | E 单 store | 686.8 | 0.25 / 10.5 | 70.1% | 85% | 91% | 15.3% / 18.8% |
| 6 | E 默认 | 614.1 | 0.34 / 12.5 | 72.6% | 78% | 89% | 18.5% / 23.4% |

- 平均 E 默认 589.3、E 单 store 730.3、R 744.0 tok/s。GPU 命中六臂相同，差别在 L2：E 默认在未迁移轮也读回得少（未迁移轮 L2 读回占 prompt 2.2–2.5%，另两种 3.2–6.7%）。
- E 默认两臂的 NUMA 1 store 在测量开始后 118–130 s 写满、之后淘汰 0 次，仍提供 rank 0 读入页的 28–38%。E 单 store 的 store 在 98–145 s 写满，之后每臂淘汰 11.8–13.5 万页，写入时本 store 已有的页 2.3–7.7 万（E 默认 0.3–1.8 万）。
- R 的 master 每臂 114–115 轮淘汰、约 60 万个对象，分配失败 0、读取查询失败 0。

**1 h 运行**（又一对节点，每臂测 3000 s，E 默认 → E 单 store → R 各一臂）：

| 布局 | out tok/s | TTFT p50 / p90 | 迁移轮命中 | 迁移轮 TTFT p50 ms | 未命中（全部 / 迁移轮）|
|---|---|---|---|---|---|
| E 默认 | 764.2 | 318 ms / 10.2 s | 74% | 1,060 | 18.4% / 27.0% |
| E 单 store | 812.9 | 281 ms / 8.4 s | 82% | 408 | 14.7% / 18.5% |
| R | 790.9 | 290 ms / 9.0 s | 80% | 561 | 16.1% / 21.2% |

- 三臂的 GPU 命中 74.7–75.3%、未迁移轮命中都是 91%。E 默认的 NUMA 1 读入占比前 50 分钟在 12–49% 之间，最后 5 分钟降到 3%。
- 另一次 1 h 的 E 默认 / R 对比（每臂测 3600 s，又一对节点）：E 746.3、R 773.4 tok/s（R ÷ E = 1.036），E 的 NUMA 1 读入占比在最后 15 分钟降到 1–3%。
- 1 h 臂里三种布局的吞吐差（3–6%）比 20 分钟的 6 臂（约 20%）小；1 h 臂的服务端排队占 TTFT 51–55%，20 分钟臂 62–71%。

### 5. 单请求从 L2 恢复的开销

单节点一个 Engine（上下文 524,288），没有别的负载。每个场景 C 个请求同时发，各带 N token 的 prompt，其中 90% 是已缓存的前缀，输出 512 token（贪婪、`ignore_eos`）；
l1 = 前缀还在 GPU 缓存里，l2 = 前缀先被填充请求（合计 1.3 倍 KV 池）挤出 GPU、再从 L2 读回。每个场景 3 轮，比平均 TTFT。
E 每 NUMA 300 GiB store 加 master；R 每个 TP rank 150 GiB segment，单节点上 RDMA 走网卡自环。

| 场景（N × C）| E TTFT l1 / l2 s | E 恢复开销 l2 − l1 | R TTFT l1 / l2 s | R 恢复开销 | 开销 R ÷ E | l2 TTFT R ÷ E |
|---|---|---|---|---|---|---|
| 128K × 8 | 4.359 / 4.643 | 0.28 s（×1.065）| 4.351 / 4.913 | 0.56 s（×1.129）| 1.98 | 1.058 |
| 256K × 2 | 4.278 / 4.444 | 0.17 s（×1.039）| 4.271 / 4.595 | 0.32 s（×1.076）| 1.95 | 1.034 |
| 512K × 2 | 13.129 / 13.544 | 0.42 s（×1.032）| 13.098 / 13.838 | 0.74 s（×1.056）| 1.78 | 1.022 |

- 每组都按预期命中（l1 整段在 GPU；l2 GPU 命中 0、整段从 L2 读回），没有加载失败，dmesg 没有新的 Xid。
- E 的 linker 记录：一组请求合计读回 7,200 页约 0.13–0.14 s（256K × 2），14,400 页约 0.22 s（512K × 2）、0.30–0.33 s（128K × 8）；查找最长 4–15 ms。
- 落到 TTFT 上的差距不随前缀变长而变大：128K 时 5.8%，512K 时 2.2%。

### 6. E 在 C=64 的崩溃

- **频率**：默认 MoE 后端下，C=64 的 E 臂 23 臂崩 6 次：拷贝 kernel 64 个 block（默认）时不开 coredump 的 10 臂崩 5、开 coredump 的 4 臂崩 0；16 个 block 时 9 臂崩 1（其中 2 臂是输出固定 256）。
  R 在 C=64 共 11 臂 0 次；两节点 C=16 / 32 的 17 个 E 臂（含第 4 节写满的臂）没有崩；4 节点、cache_aware、每 Engine 16 个 lane 的 2 个 E 臂崩 1 次（测量第 885 s）。
  崩溃分布在 9 个不同的 NVL72 机架上（含下面换 MoE、各 rank 各读与 4 节点的崩溃），**全部在 Engine 的 TP0（GPU 0）**；DSA 下默认只有 TP0 跑 EGM 拷贝（读后广播，写回也只由 TP0 做）。
- **现象**：linker 报 `EGM copy left FAILED_UNCERTAIN: group 0: CUDA error 719` 后 scheduler 退出，这个 Engine 上的请求出错（每次 34–55 个）。
  抓了 dmesg 的 5 次（含下面换 MoE 后端的 1 次）都在同一时刻、同一 GPU 上报 `Xid 13, Graphics SM Cga Exception ... CTA Not Present`，没有 Xid 31（MMU 故障）；最早的 2 次没有抓 dmesg。
- **源码**：E 的拷贝 kernel `page_row_copy` 不以 thread block cluster 启动，访存只用 `ld.global` / `st.global`。CGA（cluster）异常只会出自以 cluster 启动的 kernel，
  所以出错的不是这个拷贝 kernel，而是同时在 TP0 上运行的某个 cluster kernel；是哪一个，没有定位。
- **排查**（调试开关默认关闭，各跑 3 臂）：
  - 写满后不溢写、只在本地淘汰：崩 1 次。溢写不是必要条件。
  - 每个拷贝批次前后同步设备，并把设备上的地址表与页号读回与主机比对：崩 1 次。那一批启动前设备没有错误、地址表一致，错误在启动后同步时出现；这项检查让吞吐降约 3%。
- 开着 GPU 异常 coredump 的 4 臂都没崩（不开的 10 臂崩 5，Fisher 精确检验 p ≈ 0.13），所以没拿到 coredump。
- **拷贝 kernel 的 block 数**：16 个 block 时吞吐与 64 个相同（不崩的臂 1,312–1,359 tok/s），崩溃 9 臂 1 次（64 个 block 时 10 臂 5 次，单侧 Fisher p ≈ 0.09），没有消除崩溃。
- **换 MoE 后端**：MoE 从默认的 `flashinfer_trtllm` 换成 `flashinfer_cutlass`（其余同 64 个 block 的配置），第 1 臂就以同样的 Xid 13 CGA 崩在 GPU 0，所以出错的不是（或不只是）trtllm-gen 的 MoE kernel。
- **4 个 rank 都跑读拷贝**（linker `broadcast: false`：每个 rank 自己从 L2 读，写回仍只由 TP0 做；64 个 block）：6 臂崩 3，三次都在 GPU 0，GPU 1–3 的读拷贝没有出过错；错误都先出现在 TP0 的写回路径上（`EGM offload failed`）。
- **没做**：定位出错的 kernel；不跑 E、只在 TP0 上加同样的拷贝负载，看能否复现。

## E 的潜在优化点

每项先写 GB300 上观察到的现象（实测或源码），再写候选改法。**都还没实现，也没有数据。**

### O1 全域淘汰：让溢写区也参与轮换

- **现象**：store 只在分配空间、且调用方允许淘汰时才淘汰，已写入的对象没有 TTL（`egm/service.py`）。linker 的写入顺序是「本地 store 不淘汰 → master 选的空闲 store 不淘汰 →
  本地 store 按 LRU 淘汰」（`egm/linker.py` 的 `_write_plan`），写溢写目标时从不淘汰。每个 Engine 只写本节点 NUMA 0 的 store，没有 Engine 写 NUMA 1，
  所以 NUMA 1 被溢写填满后内容不再变化，直到 store 重启。第 4 节里 NUMA 1 填满后淘汰 0 次，测量期内仍提供 26–38% 的读入页；
  把一臂的回放（含 warmup，约 20 分钟）分成 8 段，这一占比在 0–67% 之间跳动，没有下降趋势。同容量的 R 由 master 全局淘汰，8 个 segment 均匀轮换。
- **候选**：
  - a. 近似全域 LRU：store 定期向 master 上报最旧的未 Pin 对象的最近访问时间；全域写满后，写入的第三步由 master 选最旧的 store、带淘汰写过去。
  - b. 简化版：第三步按占用或轮转选 store 淘汰，不看访问时间。
  - c. 老化：store 在后台淘汰超过 T 秒没被读的对象，给新的溢写腾位置。
- **代价**：跨节点写变多；master 依据心跳上报，信息有延迟；涉及 store、master、linker 三处。
- **相关实测**：每节点只在写入方 NUMA 0 开一个 store（所有 store 都参与轮换、容量不变）时，写满下 E 与 R 持平，20 分钟与 1 h 都是（第 4 节）；1 h 运行里 E 默认布局的 NUMA 1 读入占比在最后 5–15 分钟降到 1–3%。
- **没有数据**：冻住区里的页在测量期被读过多少次；O1 本身没做。

### O2 放置均衡

- **现象**：E 本地优先，NUMA 0 先写满（第 4 节 48–54 s，NUMA 1 到 109–135 s 才被溢写填满）；`random` 路由下 E 的读入页 75–82% 来自另一节点的 store。R 由 master 在全部 segment 里随机放置。
- **候选**：写入一开始就按空闲在全域放置（与 O1 一起用），各 store 同时写满、同时轮换。
- **代价**：本节点读写的比例下降。GB300 上本节点与跨节点 EGM 读的延迟差没有单独测。

### O3 前缀感知淘汰

- **现象**：store 按页 LRU，不看页属于哪条前缀；查找只认从头连续命中的页，中间缺一页，后面的页都用不上（源码）。
  第 4 节每个 NUMA 0 每臂淘汰 13.1–17.2 万页，写入时本 store 已有的只有 0.3–1.6 万页。
- **候选**：从前缀尾部淘汰，或整条前缀一起淘汰。
- **没有数据**：按页 LRU 实际切掉了多少前缀头、留下多少查不到的尾页。

### O4 分散 TP0 上的拷贝负载

- **现象**：DSA 下 E 的读写都由 TP0 的 GPU 发拷贝 kernel；R 由网卡搬运，GPU 不发拷贝 kernel。E 在 C=64 的 5 次崩溃全在 TP0（第 6 节）。
- **候选**：
  - a. 调低拷贝 kernel 的 `num_blocks`（linker 配置，默认 64，读写共用一个 `KvPeerReader`；不改代码）。
  - b. 写回改走 copy engine，不占 SM。
  - c. 按层分给各 rank：DSA 的 KV 各 rank 相同，每个 rank 负责 1/4 的层，读回后各自广播；要改 linker 与广播的分组约定。
- **相关实测**：`num_blocks` 16 时吞吐与 64 相同，崩溃 9 臂 1 次（64 时 10 臂 5 次，第 6 节）。
  4 个 rank 各读全部层（不广播，C=64）时吞吐比广播低 6–8%（1,238–1,252 tok/s），ITL p99 112–141 ms（广播约 75 ms）；默认 `mem_fraction_static`（0.901）下，TP1–3 第一次走读路径时出现过 OOM（服务开始后剩余显存 0.06–0.13 GiB）。
- **没有数据**：b、c 没做。

### 不是 E 的优化，但影响对比的配置差别

- R 用的是 Mooncake 默认放置（全域随机），sglang 没传 `preferred_segments`；本地优先的 R 没测。
- R 只测了「segment 由 Engine 进程提供」的部署；由独立进程提供 segment 的 R 在 GB300 上没测。

## 没测 / 已知限制

- 除第 3 节的一组 Engine 摘除用了四节点外，都在两个节点（两个 TP4 Engine）上跑；更大规模没测。
- 写满只测了全域 160 GiB、`random` 路由、C=32；更大容量、`cache_aware` 路由下的写满没测。最长运行 1 h。
- C=64 的 E / R 对比只计没崩的 E 臂；R 在 C=64 共 11 臂（含输出固定 256 的 4 臂）没有崩。
- E 只能在一个 NVL72 域内用：linker 启动时比对 ClusterUUID，拒绝别的域的 store。R 走 RDMA，没有这个限制。跨域在 GB300 上没测。
- HiCache 在 GB300 上没测；PD 分离、MTP 没测（linker 不覆盖 MTP 的 draft 层）。
- 只测了 GLM-5.2-NVFP4（MLA / DSA，每 token 的 KV 小）；每 token KV 大的模型没测。
- 读失败的兜底是撤回请求、整段重算，代价可以很大（写满时一个 233K token 的请求从零算）；正在分块 prefill 的请求不重排、以 503 结束（第 4 节）。
- E 的 store 用 HOST_NUMA 内存（`cuMemCreate`），申请多次失败：该 NUMA 空闲 163–195 GiB、页缓存 250 GiB 以上时，150–300 GiB 的申请报 `CUDA_ERROR_OUT_OF_MEMORY`，重试或缩小容量后起来；原因没查。
