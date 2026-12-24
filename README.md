# Ascend 950DT K8s 灵衢/HCCL/HIXL 压测工具（v3-1 报告规范）

基于 Kubernetes 的一键 YAML 模板压测工具，针对华为昇腾 950DT 超节点（每柜 8 台，每台 8 卡），报告格式对齐 `D:\昇腾950DT 灵衢带宽测试 v3-1.xlsx`。

## 核心能力

1. **节点发现与机柜归属**
   - **`topology.mode: auto`（默认）**：自动通过 K8s API 扫描所有 `Ready`、带有 `node.kubernetes.io/npu.chip.name=Ascend950DT` 标签且未被占用的空闲节点；优先读取 `volcano.sh/hypernode`（回退 `network.scitix.ai/unit`）作为所属机柜标签，支持 `superpod_id`、`cabinets`、`max_cabinets` 过滤。
   - **`topology.mode: nodes`**：在 ConfigMap `topology.nodes` 中手工指定 K8s Node Name，自动反查 K8s Node Label 归类机柜。
   - **`topology.cabinet_nodes`（可选）**：当目标集群节点缺少机柜标签时，可直接按 `{柜号: [节点列表]}` 手工覆盖机柜归属。
2. **HCCL 带宽与时延测试（`1K~8GiB` 全梯度 + 双指标列 + 执行命令）**
   - 按 2 柜拆组并行，组内按互不重叠 `combo` 槽位流水并发跑完 14 个用例（无每算子同步栅栏）。
   - **双指标记录规则**：每个算子占 2 列（`带宽(GB/s)` + `时延(us)`）：
     - **高带宽模式 (`high_bw`)**：`HCCL_ALGO=meshconcur`, `-a default`，记录 **`8G`** 档位的带宽与时延。
     - **低时延模式 (`low_lat`)**：unset `HCCL_ALGO`, `-a ccu_ms`（不支持时自动回退 `ccu_sched`），记录 **`1K`** 档位的带宽与时延。
   - 完整 24 档位（`1K..8G`）同时写入 `hccl_full_ladder.csv` 与原始日志。
   - **跨组全量节点 HCCL (`cluster_hccl`)**：`hccl.extra_scales` 默认为空 `[]`（去掉 `v3-1.xlsx` 原第 48–49 行 `24n`/`32n`；如需加测可手动设 `[24, 32]`）。大于 2 柜时，在所有 2 柜组测完后自动执行全节点全卡 **7 算子 × 双模式 = 14 条用例**（如 64 节点 = 512 卡），带宽/时延记录方式、执行命令与组内 HCCL 完全一致，且受 `suites` 门控（仅 `hccl` 或 `cluster_hccl` 在 `suites` 中时执行）。
3. **HIXL 灵衢带宽测试（自动替换 `libcann_hixl.so` + 可配拓扑绑核 + 全 8 卡 `D2rD`/`rD2D`）**
   - Worker 启动编译 `hixl_comm_bench` 后，自动将新编译的 `build/src/hixl/libcann_hixl.so` 替换掉 `/usr/local/Ascend/cann-9.2.0/aarch64-linux/lib64/libcann_hixl.so`（校验 SHA256、前置 `LD_LIBRARY_PATH` 并通过 `ldd` 记录 `hixl_so_ldd` 写入 `/tmp/worker_ready`），确保 `D2rD 1G` 走正确灵衢链路（实测 ~309 GB/s）。
   - **拓扑绑核开关 `hixl.cpu_bind`（默认 `true`）**：
     - `true`：Worker 自动执行 `npu-smi info -t topo` 并结合 `numactl --hardware`（回退 `/sys/devices/system/node/node*/cpulist`）解析每张卡真实的 `CPU Affinity` 与 NUMA 节点，下发时按 `numactl --physcpubind=<range> --membind=<numa>`（无 `numactl` 时回退 `taskset -c <range>`）精确绑核，实测 `H2rH` / `rH2H` 与 `D2rH` / `H2rD` 可从错绑的 `38 GB/s` / `74 GB/s` 提升至 `90–94 GB/s`。
     - `false`：不进行任何绑核，直接执行 `hixl_comm_bench`。
   - **v3-1 全 8 卡配对矩阵**（节点/节点对间槽位流水并行；同节点/节点对内逐对串行测无争抢单链路极限带宽）：
     - **单机双卡（`1node`）**：`D2rD`/`rD2D` 覆盖全 8 卡（柜 A 跨 Socket `(0,4),(1,5),(2,6),(3,7)`，柜 B 同 Socket `(0,1),(2,3),(4,5),(6,7)`）+ 10 组 Host 路径 = 18 组合 × 4 模式（2 柜 16 节点共 1,152 行）。
     - **同柜跨节点（`2node_intra`）**：`D2rD`/`rD2D` 覆盖全 8 卡（柜 A 同号卡 `(0,0)..(7,7)`，柜 B 跨 Socket `(0,4)..(7,3)`）+ 10 组 Host 路径 = 26 组合 × 4 模式（2 柜共 832 行）。
     - **跨柜跨节点（`2node_inter`）**：前半节点对同号卡 `(0,0)..(7,7)`，后半节点对跨 Socket `(0,4)..(7,3)` + 10 组 Host 路径 = 26 组合 × 4 模式（2 柜共 832 行）。
   - 异步 `batch=2/4` 采用单次 `hixl_comm_bench` 调用（`2GiB` / `4GiB`）并轮询协调端口就绪，单项提速 >2 倍。
4. **v3-1 报告输出（默认 `hccl + hixl`，可选旧版 `v2` `bus`，节点 IP 显式标注）**
   - 默认执行 `suites: [hccl, hixl]`（与 `v3-1.xlsx` 对齐；旧版 `v2` 单机/双机 `D2H/H2D/D2D` 的 `bus` 套件仍保留，按需加入 `suites` 即可启用）。输出 4 个 Sheet：**`HCCL`**（3 行表头 + 双列带宽/时延 + `执行命令`，`节点组合` 形如 `节点0(10.x.x.x)、节点1(10.x.x.y)`，>2 柜时底部追加 `每次选<N>个节点` 全量 14 条用例行）、**`HIXL`**（A–L 用例定义 + M–T `16K..1G` 带宽 + U `状态` + V `执行命令`，`client`/`server` 形如 `柜0-节点0(10.x.x.x)-NPU0`）、**`耗时`**（实测分钟数 + `=SUM(...)` + `PASS/TOTAL`）、**`Meta_Summary`**（含 8 列 `节点清单` 映射表）；启用 `bus` 时追加 **`Bus`** Sheet（`D2H`/`H2D`/`D2D` 总线带宽，含 `节点IP` 与 `执行命令`）。
   - 同时输出 `hccl_results.csv`（含 `node_ips`、`record_size`、`command`）、`hccl_full_ladder.csv`（含 `node_ips`）、`hixl_results.csv`（含 `client_ip`、`server_ip`、`command`）、`summary.md`（含 `## 节点清单`）、`results_index.json` 及原始日志（启用 `bus` 时额外输出 `bus_results.csv`）。
5. **多组并行与耗时评估（实测基线）**
   - 超过 2 柜（16 台）时，Coordinator 使用 `ThreadPoolExecutor(max_workers=len(groups))` **同时并行所有 2 柜组**（如 64 台 = 4 个 16 节点组同时跑），每组内再按互不重叠槽位并发。
   - **16 台（1 组，3,446 条用例）全量参考**：初始化 ~2.5m + HCCL（630 条）~42m + HIXL（2,816 条）~128m（`1node` ~27m + `2node_intra` ~40m + `2node_inter` ~40–60m）≈ **~2.5–3 小时**。
   - **64 台（4 组并行 + 全量 64 节点 14 条 HCCL，13,798 条用例）**：4 组并行耗时 ≈ 单组耗时（**~2.5–3 小时**），再加串行阶段（全量 64 节点 512 卡 7 算子 × 双模式 = 14 条）≈ **~3.0–3.3 小时**。

## 快速使用（推荐解耦模式：轻量配置 + 一列节点列表）

> **零宿主机依赖**：`scripts/preview_topology.py` 与 `scripts/run_bench.sh` 仅依赖 Linux 自带 `bash`、`python3`（纯标准库，无需安装 `PyYAML`/`requests`）与 `kubectl`，解压后即可直接执行。

### 部署到目标节点

```bash
# 1. 将 ascend950dt-k8s-bench.tar.gz 上传到有 kubectl 权限的跳板机/管理节点并解压
tar -xzf ascend950dt-k8s-bench.tar.gz
cd ascend950dt-k8s-bench

# 2. 按需编辑节点列表与轻量配置（日常只需修改这两个小文件）
vi config/nodes.txt
vi config/bench-config.yaml

# 3. 只读预览 3 级标签分组、节点忙闲与用例总数（不修改集群）
python3 scripts/preview_topology.py -c config/bench-config.yaml --kubeconfig /path/to/kubeconfig

# 4. 预演验证 ConfigMap 与 Job（不写集群）
./scripts/run_bench.sh -c config/bench-config.yaml --kubeconfig /path/to/kubeconfig --dry-run

# 5. 一键提交压测（自动安装 deploy/bench-engine.yaml、创建配置 ConfigMap 并提交轻量 deploy/bench-job.yaml）
./scripts/run_bench.sh -c config/bench-config.yaml --kubeconfig /path/to/kubeconfig
```

- **[config/bench-config.yaml](config/bench-config.yaml)**：统一测试配置（测试项 `suites`、报告目录 `output_dir`、自动绑核 `hixl.cpu_bind`、节点文件 `nodes_file` 等）
- **[config/nodes.txt](config/nodes.txt)**：一列节点 IP 或 K8s NodeName（工具自动读取 3 级 Volcano 标签完成分组：`volcano.sh/hypercluster` 参数面 → `volcano.sh/hyperinstance-group` 超平面 L2 → `volcano.sh/hypernode` 同柜 L1，2 柜配对严格限定在同一 L2 域内）

也保留兼容的单文件模板：

```bash
kubectl apply -f deploy/ascend950dt-stress-bench.yaml
```
