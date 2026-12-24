# Ascend 950DT K8s 灵衢压测工具使用指导与架构说明

> 本文档面向昇腾 950DT（A5，单柜 8 节点、单机 8 卡）Kubernetes 集群压测场景，完整说明工具架构、执行流程、核心文件职责、操作步骤、参数说明、测试矩阵及排障方法。
> 当前版本对齐 `昇腾950DT 灵衢带宽测试 v3-1.xlsx`（去除原第 48–49 行 `24n`/`32n`，改为在 >2 柜时追加全量节点全卡 **7 算子 × 2 模式 = 14 条** HCCL 用例；旧版 `v2` 的 `bus` 总线测试保留为可选开关）。

---

## 一、工具简介与核心能力

- **K8s 原生一键编排**：基于 `ServiceAccount` / `ClusterRole` / `ConfigMap` / `Job` 驱动，自动在目标计算节点拉起持久化特权 Worker Pod，测试结束自动清理临时资源。
- **宿主机零依赖**：管理机/跳板机只需具备 `bash`、`python3`（纯标准库，**无需安装 `PyYAML` 或 `requests`**）和 `kubectl`，解压即可直接运行预览与提交脚本。
- **配置与代码解耦**：日常压测只需维护一列 IP 的 `config/nodes.txt` 和轻量配置文件 `config/bench-config.yaml`；底层引擎脚本已预打包进 `deploy/bench-engine.yaml`。
- **Volcano 3 级标签自动分组**：自动读取 K8s 节点标签完成 3 级拓扑识别，2 柜配对严格限定在同一 L2 超平面域内，杜绝跨 L2 误配。
- **多组并行 + 组内槽位流水并发**：超过 2 柜（16 节点）时，所有 2 柜组通过 `ThreadPoolExecutor` 同时并行；组内按互不重叠的节点/节点对槽位流水并发，无冗余同步栅栏。
- **关键精度保障**：
  - HCCL 自动构建 `hccl_test`（经 `/opt/by.sh`）与 `sendrecv_test`（基于内置源码），全梯度跑 `1K~8G`；高带宽记 `8G` 带宽+时延，低时延记 `1K` 带宽+时延，同时保留 24 档位明细与完整执行命令。
  - HIXL 自动将新编译的 `libcann_hixl.so` 替换进 CANN `lib64` 目录并记录 SHA256 与 `ldd` 路径；支持 `hixl.cpu_bind` 开关，开启时读取**容器内** `npu-smi info -t topo` + NUMA 信息精确绑核（`numactl --physcpubind/--membind`，无 `numactl` 回退 `taskset`）。
- **报告显式标注节点 IP**：输出 `.xlsx`、`.csv`、`summary.md`、`results_index.json` 及原始日志，HCCL / HIXL / `Meta_Summary` 均包含节点 IP 与执行命令。

---

## 二、整体架构图

![Ascend 950DT K8s 灵衢压测工具整体系统架构图](docs/images/architecture.png)

---

## 三、端到端执行流程图

![Ascend 950DT K8s 灵衢压测工具端到端执行流程图](docs/images/workflow.png)

---

## 四、目录结构与核心文件说明

工具包共包含 **22 个干净文件**（无缓存、无历史报告、文本文件全 LF 换行）：

```text
ascend950dt-k8s-bench/
├── README.md                              # 简明快速上手说明
├── GUIDE.md                               # 本文档（完整使用指导、架构与流程图）
├── docs/
│   └── images/
│       ├── architecture.png               # 整体系统架构图（高清 PNG）
│       └── workflow.png                   # 端到端执行流程图（高清 PNG）
├── config/
│   ├── bench-config.yaml                  # 日常修改：轻量用户配置入口
│   ├── nodes.txt                          # 日常修改：一列节点 IP 或 K8s NodeName
│   └── default-config.yaml                # 全量默认参数参考与渲染模板基准
├── deploy/
│   ├── bench-engine.yaml                  # 引擎清单：RBAC + 预置脚本 ConfigMap
│   ├── bench-job.yaml                     # 轻量 Coordinator Job 模板
│   └── ascend950dt-stress-bench.yaml      # 兼容模式：单文件 All-in-One 清单
├── scripts/
│   ├── preview_topology.py                # 只读预览 3 级分组、节点忙闲与用例数（纯标准库）
│   ├── run_bench.sh                       # 一键部署与 --dry-run 脚本（纯标准库）
│   └── render_yaml.py                     # 源码变更后重新渲染 deploy/*.yaml（需 PyYAML）
├── src/
│   ├── coordinator.py                     # 主协调器：拓扑发现、Worker 生命周期、Phase 1/2 并发调度
│   ├── k8s_client.py                      # K8s API 客户端与特权 Worker Pod Spec 构造
│   ├── matrix.py                          # 3 级标签分组算法与 HCCL/HIXL/Bus 用例矩阵构建
│   ├── parsers.py                         # 节点文件、HCCL/HIXL/ascend-dmi 及 npu-smi topo 解析器
│   ├── report_generator.py                # v3-1 规范 Excel、CSV、Markdown 与 JSON 报告生成
│   ├── worker_init.sh                     # Worker 启动引导：库链接、sshd、编译、替换 .so、topo 采集
│   └── cpp/
│       ├── hccl_sendrecv_rootinfo_test.h  # sendrecv_test 头文件
│       └── hccl_sendrecv_rootinfo_test.cc # sendrecv_test 源码（编译为 bin/sendrecv_test）
└── tests/
    └── test_matrix_and_report.py          # 矩阵、分组、解析、绑核及报告单元测试（10 项）
```

| 文件路径 | 执行位置 | 核心作用 | 日常是否修改 |
|---|---|---|---|
| `config/bench-config.yaml` | 用户机 -> ConfigMap | 统一配置 `run_id`、`output_dir`、`suites`、`nodes_file`、`hixl.cpu_bind`、`hccl`/`cluster_hccl` 等 | **是（主要入口）** |
| `config/nodes.txt` | 用户机 -> ConfigMap | 一列节点 IP 或 NodeName（支持 `#` 注释与逗号分隔，自动去重） | **是（按需编辑）** |
| `config/default-config.yaml` | 开发/渲染阶段 | 全量默认值参考，未在 `bench-config.yaml` 指定的字段会回退到这里 | 否（高级定制时参考） |
| `scripts/preview_topology.py` | 跳板机/管理节点 | 只读拉取 K8s `nodes`/`pods`，校验分组、忙闲和用例总数（零三方依赖） | 否 |
| `scripts/run_bench.sh` | 跳板机/管理节点 | 动态 patch 命名空间/存储路径/Job，提交引擎、ConfigMap 与 Job（支持 `--dry-run`） | 否 |
| `scripts/render_yaml.py` | 容器/开发机 | 修改 `src/` 后重新生成 3 个 `deploy/*.yaml`（将 `src/` 内嵌为 ConfigMap） | 仅改源码后运行 |
| `deploy/bench-engine.yaml` | `kubectl apply` | 含 `ServiceAccount`、`ClusterRole`、`ClusterRoleBinding`、`ascend950dt-bench-scripts` | 否 |
| `deploy/bench-job.yaml` | `kubectl apply` | 轻量 Coordinator Job 定义，挂载配置与引擎 ConfigMap 及报告目录 | 否 |
| `deploy/ascend950dt-stress-bench.yaml` | `kubectl apply` | 兼容的单文件版本（含全部 6 个 K8s 资源对象） | 否 |
| `src/coordinator.py` | Coordinator Pod | 总控编排：拓扑发现、SSH 密钥、Worker 就绪轮询、Phase 1/2 并发下发、报告汇总与资源回收 | 否 |
| `src/k8s_client.py` | Coordinator Pod | 通过 In-Cluster Token 调用 K8s API；构造挂载驱动/IB/共享存储的 Worker Pod | 否 |
| `src/matrix.py` | Coordinator / 预览脚本 | `group_k8s_nodes_by_labels` 3 级分组及 HCCL/HIXL/Bus 全量用例波次构建 | 否 |
| `src/parsers.py` | Coordinator / 预览脚本 | 解析 `nodes.txt`、HCCL `1K~8G` 梯度、HIXL 吞吐汇总、`ascend-dmi` 及 `npu-smi info -t topo` | 否 |
| `src/report_generator.py` | Coordinator Pod | 生成对齐 `v3-1.xlsx` 的 Excel（含双指标列与命令列）、CSV、MD 及 JSON | 否 |
| `src/worker_init.sh` | Worker Pod | 软链宿主机 URMA/UMMU/IB/numa 库、起 `sshd:38987`、编译工具、替换 `libcann_hixl.so`、输出 `/tmp/worker_ready` | 否 |
| `src/cpp/hccl_sendrecv_rootinfo_test.*` | Worker Pod 编译期 | 补齐 `hccl_test` 中缺失的 `sendrecv_test` 二进制 | 否 |
| `tests/test_matrix_and_report.py` | 诊断容器/开发机 | 验证 2 柜矩阵、多 L2 隔离、默认 7 算子 `cluster_hccl`、topo 解析与报告格式 | 否 |
| `README.md` / `GUIDE.md` | 查阅文档 | 简要说明 / 完整架构与使用手册 | 否 |
| `docs/images/architecture.png` / `workflow.png` | 文档配图 | 高清整体系统架构图与端到端执行流程图（`GUIDE.md` 内嵌） | 否 |

---

## 五、快速上手与配置说明

### 5.1 标准执行步骤（推荐解耦模式）

```bash
# 1. 上传压缩包到具备 kubectl 权限的跳板机/管理节点并解压
tar -xzf ascend950dt-k8s-bench.tar.gz
cd ascend950dt-k8s-bench

# 2. 按需修改节点清单与轻量配置
vi config/nodes.txt
vi config/bench-config.yaml

# 3. 只读预览 3 级标签分组、忙闲状态和用例总数（不写集群）
python3 scripts/preview_topology.py -c config/bench-config.yaml --kubeconfig /path/to/kubeconfig

# 4. 预演验证 ConfigMap 和 Job（不写集群）
./scripts/run_bench.sh -c config/bench-config.yaml --kubeconfig /path/to/kubeconfig --dry-run

# 5. 一键提交压测
./scripts/run_bench.sh -c config/bench-config.yaml --kubeconfig /path/to/kubeconfig

# 6. 跟踪 Coordinator 执行日志
kubectl --kubeconfig /path/to/kubeconfig logs -f -n default job/ascend950dt-bench-coordinator
```

> 兼容单文件模式：也可直接执行 `kubectl apply -f deploy/ascend950dt-stress-bench.yaml`（需先按需调整其中的 ConfigMap 内容）。

### 5.2 命令行参数速查

**`scripts/preview_topology.py`**

| 参数 | 说明 |
|---|---|
| `-c, --config <path>` | 指定配置文件，默认 `config/bench-config.yaml` |
| `-n, --nodes <path>` | 临时覆盖一列节点列表文件路径 |
| `--kubeconfig <path>` | 指定 kubeconfig 文件路径 |
| `--ignore-busy` | 预览时忽略忙碌节点报错，仅打印 `[BUSY]` 标记 |

**`scripts/run_bench.sh`**

| 参数 | 说明 |
|---|---|
| `-c, --config <path>` | 指定配置文件，默认 `config/bench-config.yaml` |
| `-n, --nodes <path>` | 临时覆盖一列节点列表文件 |
| `--kubeconfig <path>` | 指定 kubeconfig 文件路径 |
| `--namespace <ns>` | 覆盖目标 K8s Namespace（同时 patch engine 与 job） |
| `--coordinator-node <ip>` | 将 Coordinator Job 固定调度到指定 `nodeName` |
| `--dry-run` | 仅渲染并输出 ConfigMap 摘要与 Job YAML，不写集群 |

### 5.3 核心配置项说明（`config/bench-config.yaml`）

| 配置项 | 默认值 | 说明 |
|---|---|---|
| `run_id` | `""` | 留空自动生成 `run-YYYYMMDD-HHMMSS` |
| `output_dir` | `"/mnt/sfs_turbo/yace-reports"` | 报告输出目录（宿主机共享存储路径） |
| `namespace` | `"default"` | 下发压测资源的 K8s Namespace |
| `image_pull_secret` | `"default-secret"` | 镜像拉取密钥名 |
| `suites` | `[hccl, hixl]` | 测试套件开关；如需旧版 `v2` 单/双机 `D2H/H2D/D2D` 可追加 `bus` |
| `nodes_file` | `"nodes.txt"` | 一列节点 IP/NodeName 文件；置空 `""` 时自动发现全集群空闲 `Ascend950DT` 节点 |
| `topology.only_free_nodes` | `true` | 是否拒绝有活跃 NPU Pod 占用的节点 |
| `hccl.scales` | `[1, 2, 4, 8, 16]` | 2 柜组内 HCCL 并发规模阶梯 |
| `hccl.extra_scales` | `[]` | 默认关闭原 `v3-1.xlsx` 第 48–49 行 `24n`/`32n`；如需加测可设 `[24, 32]` |
| `hccl.roce_switch` | `false` | `false` 走 UB 超平面（按 L2 分组）；`true` 走 RoCE 参数面（按 `hypercluster` 分组） |
| `hccl.high_bw_record_size` | `"8G"` | 高带宽模式写入报表主表的数据档位 |
| `hccl.low_lat_record_size` | `"1K"` | 低时延模式写入报表主表的数据档位 |
| `cluster_hccl.enabled` | `true` | 超过 2 柜时是否执行全量节点全卡 HCCL |
| `cluster_hccl.operators` | 全部 7 算子 | `alltoall`, `all_gather`, `all_reduce`, `broadcast`, `reduce_scatter`, `alltoallv`, `sendrecv` |
| `cluster_hccl.modes` | `["high_bw", "low_lat"]` | 全量节点模式（7 算子 × 2 模式 = 14 条） |
| `hixl.transport` | `"ub"` | 传输协议（`ub` / `uboe` / `ub_rtp` / `roce`） |
| `hixl.cpu_bind` | `true` | 是否按容器内 `npu-smi info -t topo` + NUMA 自动绑核 |
| `hixl.subsets` | `["1node", "2node_intra", "2node_inter"]` | HIXL 子集开关 |
| `hixl.sync_modes` | `["sync", "async"]` | 同步/异步模式 |
| `hixl.async_batch_nums` | `[1, 2, 4]` | 异步批次大小 |

> 其他高级参数（如 `image`、`ssh_port`、`worker_ready_timeout`、`keep_workers_on_failure`、`topology.cabinet_nodes` 等）见 `config/default-config.yaml`，直接写进 `config/bench-config.yaml` 即可覆盖。

### 5.4 常用配置场景示例

- **场景 A：指定 16 节点跑全量 `v3-1`**
  保持默认配置，将 16 个节点 IP 写入 `config/nodes.txt`（每行一个 IP），执行 `preview_topology.py` 确认 `group-00` 含 2 个同 L2 机柜后下发。
- **场景 B：自动发现 64 节点全集群（含 64 节点 512 卡 14 条 HCCL）**
  将 `config/bench-config.yaml` 中 `nodes_file` 置为 `""`（或通过 `config/nodes.txt` 填入 64 个 IP），自动拆分为 4 组 16 节点并行 + 全量 64 节点 14 条 HCCL。
- **场景 C：仅跑 HCCL 或切换 RoCE 参数面 / 关闭 HIXL 绑核**
  - 仅跑 HCCL：`suites: [hccl]`
  - 切换 RoCE：`hccl.roce_switch: true`
  - 验证不绑核对照：`hixl.cpu_bind: false`

---

## 六、测试用例矩阵、指标口径与耗时评估

### 6.1 Volcano 3 级标签分组规则

| 层级 | 默认标签 | 回退标签 | 含义与作用 |
|---|---|---|---|
| 参数面（RoCE） | `volcano.sh/hypercluster` | - | 相同表示同一 RoCE 参数面网络 |
| 超平面 L2（UB） | `volcano.sh/hyperinstance-group` | `network.scitix.ai/pod` | 相同表示同一 L2 超节点网络；**2 柜配对严格限定在同一 L2 内** |
| 同柜 L1 | `volcano.sh/hypernode` | `network.scitix.ai/unit` | 相同表示同一机柜（8 台节点） |

> 若集群节点缺少机柜标签，可在配置中通过 `topology.cabinet_nodes: {cab-00: [...], cab-01: [...]}` 手工指定机柜归属。

### 6.2 HCCL 测试矩阵与记录口径

- **7 个算子**：`alltoall`、`all_gather`、`all_reduce`、`broadcast`、`reduce_scatter`、`alltoallv`、`sendrecv`
- **2 种模式**（均跑 `1K~8G` 全 24 档位梯度）：
  - **高带宽 (`high_bw`)**：`HCCL_ALGO=meshconcur`，`-a default` → 主表记录 **`8G`** 档位带宽（GB/s）与时延（us）。
  - **低时延 (`low_lat`)**：unset `HCCL_ALGO`，`-a ccu_ms`（不支持时自动回退 `-a ccu_sched`）→ 主表记录 **`1K`** 档位带宽（GB/s）与时延（us）。
- **每组（2 柜 16 节点）组合数**：
  - `1n`：16 组合（224 条）
  - `2n`：柜内 8 + 跨柜 8 = 16 组合（224 条）
  - `4n`：柜内 4 + 跨柜 4 = 8 组合（112 条）
  - `8n`：柜内 2 + 跨柜 2 = 4 组合（56 条）
  - `16n`：跨柜 1 组合（14 条）
  - **小计**：45 组合 × 7 算子 × 2 模式 = **630 条/组**。
- **全量节点 HCCL（Phase 2）**：当域内机柜数 > 2 时（如 8 柜 64 节点 = 512 卡），在所有 2 柜组测完后自动执行 **7 算子 × 2 模式 = 14 条**，记录方式与组内完全一致。

### 6.3 HIXL 测试矩阵与绑核策略

- 固定块大小：`16K, 128K, 512K, 1M, 4M, 16M, 64M, 1G`（8 档位）
- 固定模式：`同步`、`异步(1)`、`异步(2)`、`异步(4)`（4 种模式）
- 2 柜 16 节点每组明细：
  - **`1node`（单机双卡）**：16 节点 ×（`D2rD`/`rD2D` 覆盖全 8 卡 8 组合 + 10 组 Host 路径）× 4 模式 = **1,152 条**
  - **`2node_intra`（同柜跨节点）**：8 节点对 ×（`D2rD`/`rD2D` 覆盖全 8 卡 16 组合 + 10 组 Host 路径）× 4 模式 = **832 条**
  - **`2node_inter`（跨柜跨节点）**：8 节点对 ×（前一半同号卡 / 后一半跨 Socket + 10 组 Host 路径）× 4 模式 = **832 条**
  - **小计**：**2,816 条/组**。
- **关键机制**：
  - 自动将 `/opt/hixl_benchmark/.../hixl/build/src/hixl/libcann_hixl.so` 替换进 CANN `lib64` 目录。
  - `hixl.cpu_bind: true` 时使用**容器内** `npu-smi info -t topo` 解析真实卡-CPU-NUMA 映射（规避宿主机与容器逻辑卡号重映射差异），按 `numactl --physcpubind=<range> --membind=<numa>` 精确绑核。实测开启精确绑核后 `H2rH`/`rH2H` 可达 **`93–94 GB/s`**，`D2rH`/`rD2H`/`H2rD`/`rH2D` 可达 **`93–94 GB/s`**，`D2rD`/`rD2D` 可达 **`309–310 GB/s`**。

### 6.4 用例数与实测参考耗时

| 场景 | 2 柜并行组数 | HCCL 用例数 | HIXL 用例数 | 总用例数 | 预估耗时 |
|---|---:|---:|---:|---:|---|
| **16 节点（2 柜）** | 1 | 630 | 2,816 | **3,446** | **~2.5–3 小时** |
| **64 节点（8 柜）** | 4（并行） | 4×630 + 14 = 2,534 | 4×2,816 = 11,264 | **13,798** | **~3.0–3.3 小时** |

> 若显式开启 `suites: [hccl, hixl, bus]`，每组额外增加 8 条旧版 `v2` `D2H/H2D/D2D` 用例（约增加 ~3.5 分钟）。

---

## 七、报告输出与运维排查

### 7.1 输出目录结构（`<output_dir>/<run_id>/`）

```text
<output_dir>/<run_id>/
├── ascend950dt_report_<run_id>.xlsx   # 主报告（对齐 v3-1.xlsx）
├── hccl_results_<run_id>.csv          # HCCL 主表记录（含 node_ips, record_size, command）
├── hccl_full_ladder_<run_id>.csv      # HCCL 1K~8G 全 24 档位明细（含 node_ips）
├── hixl_results_<run_id>.csv          # HIXL 全量带宽（含 client_ip, server_ip, command）
├── bus_results_<run_id>.csv           # 仅启用 bus 套件时生成（含 node_ips, command）
├── summary_<run_id>.md                # Markdown 摘要（含 8 列节点清单）
├── results_index.json                 # 结构化全量结果索引
└── raw/                               # hccl/、hixl/、bus/ 原始执行日志
```

**Excel Sheet 说明**：
- **`HCCL`**：3 行表头，每算子 2 列（`带宽(GB/s)` + `时延(us)`），末列为 `执行命令`；`节点组合` 含 IP；>2 柜时底部追加 `每次选<N>个节点` 全量 14 条用例行。
- **`HIXL`**：A–L 用例定义 + M–T `16K..1G` 带宽 + U `状态` + V `执行命令`；`client`/`server` 含 IP。
- **`耗时`**：各阶段实测分钟数、`=SUM(...)` 合计与 `PASS/TOTAL`。
- **`Meta_Summary`**：运行元信息 + 8 列 `节点清单` 映射表（分组、hypercluster、L2、L1、逻辑节点、柜-节点、IP、主机名）。
- **`Bus`**：仅当 `suites` 包含 `bus` 时生成。

### 7.2 常见问题排查

1. **提示节点忙碌（`Requested node(s) have active NPU workloads`）**
   - 先用 `preview_topology.py --ignore-busy` 查看哪些节点被标注 `[BUSY]`，释放业务 Pod 或从 `config/nodes.txt` 中剔除。若确认需跳过检测，可设置 `topology.only_free_nodes: false`（需谨慎）。
2. **提示节点缺少机柜标签或未分组**
   - 检查节点是否包含 `volcano.sh/hypercluster`、`volcano.sh/hyperinstance-group`、`volcano.sh/hypernode` 标签；缺失时可在 `topology.cabinet_nodes` 手工指定。
3. **Worker Pod 启动失败或编译超时**
   - 临时在 `config/bench-config.yaml` 中加入 `keep_workers_on_failure: true` 保留现场；检查 Worker 日志（`kubectl logs <worker-pod>`）及 `/tmp/bench-worker/{sshd,hccl_build,sendrecv_build,hixl_build}.log`。
4. **如何确认 HIXL 走了正确的 `libcann_hixl.so` 与精确绑核**
   - 查看 Coordinator 日志中 `Worker READY <ip>:` 行，确认 `hixl_so_replaced: true`、`hixl_so_ldd` 指向 `/opt/hixl_benchmark/.../libcann_hixl.so`，以及 `npu_topo` 包含全部 8 张卡的 `cpu_affinity` 与 `numa_nodes`。
   - 检查 `results_index.json` 或 `hixl_results_*.csv` 的 `command` 列是否带有 `numactl --physcpubind=... --membind=...`。
5. **如何手动清理异常残留资源**
   ```bash
   kubectl -n default delete job ascend950dt-bench-coordinator --ignore-not-found
   kubectl -n default delete pod -l app=ascend950dt-stress-bench --ignore-not-found
   kubectl -n default delete secret -l app=ascend950dt-stress-bench --ignore-not-found
   ```
6. **修改 `src/` 源码后如何生效**
   - 在装有 `PyYAML` 的环境（如诊断容器）内运行 `python3 scripts/render_yaml.py`，重新生成 `deploy/*.yaml` 后再执行 `./scripts/run_bench.sh`。
