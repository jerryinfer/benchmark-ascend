#!/usr/bin/env python3
"""Coordinator for Ascend 950DT K8s Stress Benchmark."""
import concurrent.futures
import datetime
import json
import os
import shlex
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import yaml

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from k8s_client import K8sClient, build_worker_pod_spec
from matrix import (
    BusCase,
    GroupSpec,
    HcclCombo,
    HixlCase,
    build_bus_cases,
    build_cluster_hccl_combo,
    build_extra_hccl_combos,
    build_hccl_waves,
    build_hixl_waves,
    group_k8s_nodes_by_labels,
    split_into_2cab_groups,
)
from parsers import (
    load_nodes_file,
    parse_ascend_dmi_bandwidth,
    parse_hccl_output,
    parse_hixl_output,
    parse_nodes_text,
    parse_npu_topo_affinity,
    parse_size_bytes,
)
from report_generator import generate_reports

HIXL_BIN = "/opt/hixl_benchmark/hixl_benchmark_20261121/hixl/build/benchmarks/comm_benchmark/hixl_comm_bench"
HCCL_DIR = "/usr/local/Ascend/ascend-toolkit/latest/tools/hccl_test"

DIRECTION_MAP = {
    "D2rD": ("device", "device", "write"),
    "rD2D": ("device", "device", "read"),
    "D2rH": ("device", "host", "write"),
    "rH2D": ("device", "host", "read"),
    "H2rH": ("host", "host", "write"),
    "rH2H": ("host", "host", "read"),
    "H2rD": ("host", "device", "write"),
    "rD2H": ("host", "device", "read"),
}

_LOG_LOCK = threading.Lock()
_PORT_LOCK = threading.Lock()
_NEXT_HIXL_PORT = 17000


def log(msg: str) -> None:
    with _LOG_LOCK:
        print(f"[coord][{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def alloc_hixl_ports(count: int = 2) -> List[int]:
    global _NEXT_HIXL_PORT
    with _PORT_LOCK:
        ports = list(range(_NEXT_HIXL_PORT, _NEXT_HIXL_PORT + count))
        _NEXT_HIXL_PORT += count
        if _NEXT_HIXL_PORT > 24000:
            _NEXT_HIXL_PORT = 17000
        return ports


def resolve_hixl_bind_prefix(dev_id: int, winfo: Dict[str, Any], cpu_bind_enabled: bool) -> str:
    if not cpu_bind_enabled:
        return ""
    entry = (winfo.get("npu_topo") or {}).get(str(dev_id))
    if not entry:
        return ""
    cpu_aff = str(entry.get("cpu_affinity") or "").strip()
    if not cpu_aff:
        return ""
    numa_nodes = str(entry.get("numa_nodes") or "").strip()
    if bool(winfo.get("numactl")):
        if numa_nodes:
            return f"numactl --physcpubind={cpu_aff} --membind={numa_nodes}"
        return f"numactl --physcpubind={cpu_aff}"
    return f"taskset -c {cpu_aff}"


def ensure_worker_npu_topo(
    nodes: List[str],
    worker_info: Dict[str, Dict[str, Any]],
    ssh_port: int,
    key_path: str,
) -> None:
    topo_cmd = (
        'npu-smi info -t topo 2>/dev/null || true; '
        'echo "===NUMA==="; '
        '(numactl --hardware 2>/dev/null || '
        'for d in /sys/devices/system/node/node[0-9]*; do '
        '[ -f "$d/cpulist" ] && echo "$(basename "$d"):$(cat "$d/cpulist")"; '
        'done)'
    )
    for node_name in nodes:
        winfo = worker_info.setdefault(node_name, {})
        if not winfo.get("npu_topo"):
            rc, out, _ = run_ssh(node_name, topo_cmd, ssh_port, key_path, timeout=30)
            if rc == 0 and "===NUMA===" in out:
                topo_part, numa_part = out.split("===NUMA===", 1)
                winfo["npu_topo"] = parse_npu_topo_affinity(topo_part, numa_part)
        log(f"HIXL topo affinity {node_name}: {winfo.get('npu_topo') or {}}")


def run_ssh(
    host: str,
    cmd: str,
    ssh_port: int,
    key_path: str,
    timeout: int = 600,
) -> Tuple[int, str, str]:
    ssh_cmd = [
        "ssh",
        "-i", key_path,
        "-p", str(ssh_port),
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "ConnectTimeout=15",
        "-o", "ServerAliveInterval=30",
        "-o", "ServerAliveCountMax=5",
        "-o", "BatchMode=yes",
        f"root@{host}",
        f"source /etc/bench_env.sh >/dev/null 2>&1 || true; {cmd}",
    ]
    try:
        proc = subprocess.run(
            ssh_cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode("utf-8", "ignore") if isinstance(e.stdout, bytes) else (e.stdout or "")
        err = e.stderr.decode("utf-8", "ignore") if isinstance(e.stderr, bytes) else (e.stderr or "")
        return 124, out, f"SSH command timed out after {timeout}s\n{err}"


DEFAULT_CONFIG: Dict[str, Any] = {
    "run_id": "",
    "namespace": "default",
    "image": "swr.cn-north-12.myhuaweicloud.com/modelarts-ascend-brain/modelarts-brain-diagnosis-a5:20261123093145",
    "image_pull_secret": "default-secret",
    "ssh_port": 38987,
    "npus_per_node": 8,
    "output_dir": "/mnt/sfs_turbo/yace-reports",
    "worker_start_timeout": 600,
    "worker_ready_timeout": 900,
    "keep_workers_on_failure": False,
    "scripts_configmap_name": "ascend950dt-bench-scripts",
    "suites": ["hccl", "hixl"],
    "nodes_file": "",
    "nodes": [],
    "topology": {
        "mode": "auto",
        "hypercluster_label": "volcano.sh/hypercluster",
        "hyperinstance_group_label": "volcano.sh/hyperinstance-group",
        "hyperinstance_group_fallback_label": "network.scitix.ai/pod",
        "cabinet_label": "volcano.sh/hypernode",
        "cabinet_fallback_label": "network.scitix.ai/unit",
        "hypercluster": "",
        "hyperinstance_group": "",
        "superpod_id": "",
        "cabinets": [],
        "max_cabinets": 0,
        "chip_label": "node.kubernetes.io/npu.chip.name",
        "chip_value": "Ascend950DT",
        "npu_resource_name": "huawei.com/ascend-1980",
        "ub_resource_name": "huawei.com/ub_rdma",
        "only_free_nodes": True,
        "nodes_file": "",
        "nodes": [],
        "cabinet_nodes": {},
    },
    "hccl": {
        "scales": [1, 2, 4, 8, 16],
        "extra_scales": [],
        "modes": ["high_bw", "low_lat"],
        "operators": [
            "alltoall", "all_gather", "all_reduce", "broadcast",
            "reduce_scatter", "alltoallv", "sendrecv",
        ],
        "begin_size": "1K",
        "end_size": "8G",
        "size_label": "1K~8GiB",
        "high_bw_record_size": "8G",
        "low_lat_record_size": "1K",
        "datatype": "fp32",
        "iters": 10,
        "warmup_iters": 5,
        "check": 0,
        "buffsize": "8192",
        "exec_timeout": 450,
        "connect_timeout": 450,
        "case_timeout": 900,
        "roce_switch": False,
        "high_bw_algo": "meshconcur",
        "high_bw_accelerator": "default",
        "low_lat_accelerator": "ccu_ms",
        "low_lat_fallback_accelerator": "ccu_sched",
        "inter_cabinet_parallel": True,
    },
    "cluster_hccl": {
        "enabled": True,
        "force": False,
        "operators": [
            "alltoall", "all_gather", "all_reduce", "broadcast",
            "reduce_scatter", "alltoallv", "sendrecv",
        ],
        "modes": ["high_bw", "low_lat"],
    },
    "hixl": {
        "transport": "ub",
        "cpu_bind": True,
        "subsets": ["1node", "2node_intra", "2node_inter"],
        "directions": ["D2rD", "rD2D", "D2rH", "rH2D", "H2rH", "rH2H", "H2rD", "rD2H"],
        "sync_modes": ["sync", "async"],
        "async_batch_nums": [1, 2, 4],
        "block_sizes": "16K,128K,512K,1M,4M,16M,64M,1G",
        "transfer_size": "1G",
        "buffer_size": "2G",
        "loops": 3,
        "case_timeout": 300,
        "inter_cabinet_parallel": True,
    },
    "bus": {
        "transfer_size": "1G",
        "buffer_size": "2G",
        "loops": 3,
    },
}


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def resolve_input_nodes(cfg: Dict[str, Any], cfg_path: str) -> List[str]:
    """Load deduplicated target nodes from nodes_file (top-level or topology) and/or inline nodes."""
    topo_cfg = cfg.get("topology", {}) or {}
    nodes: List[str] = []
    seen = set()

    def _add(items: List[str]) -> None:
        for it in items:
            t = str(it).strip()
            if t and t not in seen:
                seen.add(t)
                nodes.append(t)

    nf = str(cfg.get("nodes_file") or topo_cfg.get("nodes_file") or "").strip()
    if nf:
        candidates = [nf]
        if not os.path.isabs(nf) and cfg_path:
            candidates.append(os.path.join(os.path.dirname(os.path.abspath(cfg_path)), nf))
        if cfg_path:
            candidates.append(os.path.join(os.path.dirname(os.path.abspath(cfg_path)), os.path.basename(nf)))
        candidates.append("/etc/bench-config/nodes.txt")
        loaded = False
        for cp in candidates:
            if os.path.isfile(cp):
                _add(load_nodes_file(cp))
                loaded = True
                break
        if not loaded:
            raise RuntimeError(f"nodes_file '{nf}' not found (checked: {candidates})")

    for raw in (cfg.get("nodes"), topo_cfg.get("nodes")):
        if not raw:
            continue
        if isinstance(raw, str):
            _add(parse_nodes_text(raw))
        elif isinstance(raw, list):
            _add([str(x) for x in raw])
    return nodes


def discover_topology(k8s: K8sClient, cfg: Dict[str, Any], cfg_path: str) -> Dict[str, Any]:
    topo_cfg = cfg.get("topology", {}) or {}
    manual_cab_nodes = topo_cfg.get("cabinet_nodes") or {}
    if isinstance(manual_cab_nodes, dict) and any(manual_cab_nodes.values()):
        cabinets = {str(k): list(v) for k, v in manual_cab_nodes.items() if v}
        groups = split_into_2cab_groups(cabinets)
        all_n = [n for g in groups for n in g.all_nodes]
        return {
            "groups": groups,
            "cabinets": cabinets,
            "node_meta": {},
            "l2_domains": {"manual": all_n},
            "hc_domains": {"manual": all_n},
        }

    requested_nodes = resolve_input_nodes(cfg, cfg_path)
    all_nodes = k8s.list_nodes()
    busy_nodes = set()
    only_free = bool(topo_cfg.get("only_free_nodes", True))
    npu_res = topo_cfg.get("npu_resource_name", "huawei.com/ascend-1980")
    if only_free:
        for p in k8s.list_pods(all_namespaces=True):
            phase = p.get("status", {}).get("phase", "")
            if phase not in ("Running", "Pending"):
                continue
            nname = p.get("spec", {}).get("nodeName")
            if not nname:
                continue
            for c in p.get("spec", {}).get("containers", []):
                if int(c.get("resources", {}).get("limits", {}).get(npu_res, 0)) > 0:
                    busy_nodes.add(nname)
                    break

    return group_k8s_nodes_by_labels(
        k8s_nodes=all_nodes,
        requested_nodes=requested_nodes or None,
        topo_cfg=topo_cfg,
        busy_nodes=busy_nodes,
    )


def save_log(raw_dir: str, rel_name: str, content: str) -> None:
    full = os.path.join(raw_dir, rel_name)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, "w", encoding="utf-8") as f:
        f.write(content)


def run_single_hccl_case(
    combo: HcclCombo,
    mode: str,
    op: str,
    cfg: Dict[str, Any],
    worker_info: Dict[str, Dict[str, Any]],
    ssh_port: int,
    key_path: str,
    raw_dir: str,
    slot_idx: int,
    hccl_base_port: int,
) -> Dict[str, Any]:
    hccl_cfg = cfg["hccl"]
    begin_sz = str(hccl_cfg.get("begin_size", "8G"))
    end_sz = str(hccl_cfg.get("end_size", "8G"))
    dtype = str(hccl_cfg.get("datatype", "fp32"))
    iters = int(hccl_cfg.get("iters", 10))
    warmup = int(hccl_cfg.get("warmup_iters", 5))
    check = int(hccl_cfg.get("check", 0))
    buffsize = str(hccl_cfg.get("buffsize", "8192"))
    exec_timeout = int(hccl_cfg.get("exec_timeout", 450))
    connect_timeout = int(hccl_cfg.get("connect_timeout", 450))
    cmd_timeout = int(hccl_cfg.get("case_timeout", 600))
    npus_per_node = int(cfg.get("npus_per_node", 8))

    if mode == "high_bw":
        algo_env = str(hccl_cfg.get("high_bw_algo", "meshconcur"))
        accel = str(hccl_cfg.get("high_bw_accelerator", "default"))
        fallback_accel = ""
        record_size = str(hccl_cfg.get("high_bw_record_size", end_sz))
        algo_desc = f"HCCL_ALGO={algo_env},-a {accel}"
    else:
        algo_env = ""
        accel = str(hccl_cfg.get("low_lat_accelerator", "ccu_ms"))
        fallback_accel = str(hccl_cfg.get("low_lat_fallback_accelerator", "ccu_sched"))
        record_size = str(hccl_cfg.get("low_lat_record_size", begin_sz))
        algo_desc = f"unset HCCL_ALGO,-a {accel}"

    bin_name = op if op.endswith("_test") else f"{op}_test"
    master = combo.nodes[0]
    master_iface = worker_info[master].get("default_iface", "enp39s0f3")
    if_base_port = hccl_base_port + slot_idx * 16
    total_ranks = len(combo.nodes) * npus_per_node

    def _exec_with_accel(use_accel: str) -> Tuple[int, str, str, Dict[str, Any], str]:
        hf_path = f"/tmp/hf_{combo.combo_id}_{mode}_{op}.txt"
        hf_lines = "\n".join(f"{n} slots={npus_per_node}" for n in combo.nodes)
        algo_export = f"export HCCL_ALGO={shlex.quote(algo_env)}; " if algo_env else "unset HCCL_ALGO; "
        algo_mpi = f"-x HCCL_ALGO={shlex.quote(algo_env)} " if algo_env else ""
        if len(combo.nodes) == 1:
            host_opts = ""
            host_disp = ""
        else:
            host_opts = (
                f"-hostfile {hf_path} "
                f"--mca plm_rsh_args {shlex.quote(f'-p {ssh_port} -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null')} "
                f"--mca btl_tcp_if_include {master_iface} "
            )
            host_disp = f"-hostfile {','.join(combo.nodes)} --mca btl_tcp_if_include {master_iface} "
        mpi_body = (
            f"mpirun --allow-run-as-root --prefix /usr/local/openmpi/ "
            f"{host_opts}"
            f"-x HCCL_BUFFSIZE={buffsize} "
            f"-x HCCL_CONNECT_TIMEOUT={connect_timeout} "
            f"-x HCCL_EXEC_TIMEOUT={exec_timeout} "
            f"-x HCCL_IF_BASE_PORT={if_base_port} "
            f"-x HCCL_SOCKET_IFNAME={master_iface} "
            f"-x HCCL_SOCKET_FAMILY=AF_INET "
            f"-x INSTALL_DIR=/usr/local/Ascend/ascend-toolkit/latest "
            f"-x LD_LIBRARY_PATH "
            f"{algo_mpi}"
            f"-n {total_ranks} "
            f"{HCCL_DIR}/bin/{bin_name} "
            f"-p {npus_per_node} -b {begin_sz} -e {end_sz} -f 2 -d {dtype} -n {iters} -w {warmup} -c {check} -a {use_accel}"
        )
        disp_cmd = (
            f"{algo_export}"
            f"mpirun --allow-run-as-root --prefix /usr/local/openmpi/ "
            f"{host_disp}"
            f"-x HCCL_BUFFSIZE={buffsize} -x HCCL_IF_BASE_PORT={if_base_port} "
            f"-x HCCL_SOCKET_IFNAME={master_iface} {algo_mpi}"
            f"-n {total_ranks} {HCCL_DIR}/bin/{bin_name} "
            f"-p {npus_per_node} -b {begin_sz} -e {end_sz} -f 2 -d {dtype} -n {iters} -w {warmup} -c {check} -a {use_accel}"
        )
        cmd = (
            f"cat > {hf_path} <<'EOF'\n{hf_lines}\nEOF\n"
            f"{algo_export}"
            f"cd {HCCL_DIR} && "
            f"{mpi_body}"
        )
        rc, out, err = run_ssh(master, cmd, ssh_port, key_path, timeout=cmd_timeout)
        parsed = parse_hccl_output(out + "\n" + err, target_size_str=record_size)
        return rc, out, err, parsed, disp_cmd

    log(f"HCCL START {combo.combo_id} | {mode} | {op} | nodes={len(combo.nodes)} | {algo_desc} | record={record_size}")
    t0 = time.monotonic()
    rc, out, err, parsed, disp_cmd = _exec_with_accel(accel)
    used_note = ""
    if (
        (rc != 0 or not parsed["ok"])
        and mode == "low_lat"
        and fallback_accel
        and fallback_accel != accel
    ):
        log(f"HCCL RETRY {combo.combo_id} | {mode} | {op} with fallback -a {fallback_accel}")
        save_log(raw_dir, f"hccl/{combo.combo_id}_{mode}_{op}_{accel}_fail.log", f"RC={rc}\n---STDOUT---\n{out}\n---STDERR---\n{err}")
        rc, out, err, parsed, disp_cmd = _exec_with_accel(fallback_accel)
        algo_desc = f"unset HCCL_ALGO,-a {fallback_accel} (fallback from {accel})"
        used_note = f"fallback:{accel}->{fallback_accel}"

    elapsed_s = round(time.monotonic() - t0, 2)
    save_log(raw_dir, f"hccl/{combo.combo_id}_{mode}_{op}.log", f"RC={rc}\nCMD={disp_cmd}\n---STDOUT---\n{out}\n---STDERR---\n{err}")
    ok = (rc == 0 and parsed["ok"])
    status = "PASS" if ok else "FAIL"
    log(
        f"HCCL {status} {combo.combo_id} | {mode} | {op} | "
        f"size={record_size} | bw={parsed.get('alg_bandwidth_gbps')} GB/s | us={parsed.get('avg_time_us')} | "
        f"steps={len(parsed.get('all_rows', []))} | check={parsed.get('check_result')} | {elapsed_s}s"
    )
    return {
        "group_id": combo.group_id,
        "combo_id": combo.combo_id,
        "scale": combo.scale,
        "scope": combo.scope,
        "display_nodes": combo.display_nodes,
        "nodes": list(combo.nodes),
        "node_ips": ",".join(combo.nodes),
        "mode": mode,
        "op": op,
        "algo_desc": algo_desc,
        "record_size": record_size,
        "bytes": parsed.get("bytes"),
        "avg_time_us": parsed.get("avg_time_us"),
        "alg_bandwidth_gbps": parsed.get("alg_bandwidth_gbps"),
        "check_result": parsed.get("check_result"),
        "status": status,
        "note": used_note or ("" if ok else f"rc={rc}"),
        "command": disp_cmd,
        "all_rows": parsed.get("all_rows", []),
        "elapsed_s": elapsed_s,
    }


def _fmt_bytes_arg(n: int) -> str:
    if n >= 1024 ** 3 and n % (1024 ** 3) == 0:
        return f"{n // (1024 ** 3)}G"
    if n >= 1024 ** 2 and n % (1024 ** 2) == 0:
        return f"{n // (1024 ** 2)}M"
    if n >= 1024 and n % 1024 == 0:
        return f"{n // 1024}K"
    return str(n)


def _fmt_bytes_gib_label(n: int) -> str:
    if n >= 1024 ** 3 and n % (1024 ** 3) == 0:
        return f"{n // (1024 ** 3)}GiB"
    if n >= 1024 ** 2 and n % (1024 ** 2) == 0:
        return f"{n // (1024 ** 2)}MiB"
    if n >= 1024 and n % 1024 == 0:
        return f"{n // 1024}KiB"
    return f"{n}B"


def run_single_hixl_case(
    hc: HixlCase,
    cfg: Dict[str, Any],
    worker_info: Dict[str, Dict[str, Any]],
    ssh_port: int,
    key_path: str,
    raw_dir: str,
) -> Dict[str, Any]:
    hixl_cfg = cfg["hixl"]
    transport = str(hixl_cfg.get("transport", "ub"))
    block_sizes_raw = str(hixl_cfg.get("block_sizes", "16K,128K,512K,1M,4M,16M,64M,1G"))
    bs_parsed = [(b.strip(), parse_size_bytes(b.strip())) for b in block_sizes_raw.split(",") if b.strip()]
    bs_desc = ",".join(lbl for lbl, _ in bs_parsed)
    loops = int(hixl_cfg.get("loops", 3))
    transfer_size = str(hixl_cfg.get("transfer_size", "1G"))
    buffer_size = str(hixl_cfg.get("buffer_size", "2G"))
    case_timeout = int(hixl_cfg.get("case_timeout", 300))

    base_ts_bytes = parse_size_bytes(transfer_size)
    base_buf_bytes = parse_size_bytes(buffer_size)
    max_bs = max(b for _, b in bs_parsed)
    use_async = (hc.sync_mode == "async")
    batch_num = max(1, int(hc.async_batch_num))

    # Build single invocation whenever possible (satisfies hixl_comm_bench ValidateAsyncConfig:
    #   transfer_size % async_batch_num == 0 AND (transfer_size / async_batch_num) % block_size == 0)
    # Fall back to 2 sub-batches only if custom non-divisible block sizes are provided.
    sub_batches: List[Tuple[str, int, int]] = []  # (block_sizes_csv, ts_bytes, buf_bytes)
    if (not use_async) or batch_num <= 1:
        ts_bytes = max(base_ts_bytes, max_bs)
        buf_bytes = max(base_buf_bytes, ts_bytes)
        sub_batches.append((bs_desc, ts_bytes, buf_bytes))
        effective_ts_desc = _fmt_bytes_gib_label(ts_bytes)
    else:
        single_ts = max(base_ts_bytes, max_bs * batch_num)
        if single_ts % batch_num != 0:
            single_ts = ((single_ts + batch_num - 1) // batch_num) * batch_num
        per_req = single_ts // batch_num
        if all((per_req % b == 0) for _, b in bs_parsed):
            buf_bytes = max(base_buf_bytes, single_ts)
            sub_batches.append((bs_desc, single_ts, buf_bytes))
            effective_ts_desc = _fmt_bytes_gib_label(single_ts)
        else:
            normal_bs = [
                lbl for lbl, b in bs_parsed
                if (base_ts_bytes % batch_num == 0) and ((base_ts_bytes // batch_num) % b == 0)
            ]
            large_bs = [(lbl, b) for lbl, b in bs_parsed if lbl not in normal_bs]
            if normal_bs:
                buf_bytes = max(base_buf_bytes, base_ts_bytes)
                sub_batches.append((",".join(normal_bs), base_ts_bytes, buf_bytes))
            if large_bs:
                max_l = max(b for _, b in large_bs)
                ts2 = max_l * batch_num
                buf2 = max(base_buf_bytes, ts2)
                sub_batches.append((",".join(lbl for lbl, _ in large_bs), ts2, buf2))
            if len(sub_batches) == 1:
                effective_ts_desc = _fmt_bytes_gib_label(sub_batches[0][1])
            else:
                extra_lbls = ",".join(lbl for lbl, _ in large_bs)
                effective_ts_desc = f"{_fmt_bytes_gib_label(base_ts_bytes)} ({extra_lbls}块:{_fmt_bytes_gib_label(sub_batches[-1][1])})"

    cpu_bind = bool(hixl_cfg.get("cpu_bind", True))
    t_bind = resolve_hixl_bind_prefix(hc.target_dev, worker_info[hc.target_node], cpu_bind)
    i_bind = resolve_hixl_bind_prefix(hc.init_dev, worker_info[hc.init_node], cpu_bind)
    t_exec = f"{t_bind} {HIXL_BIN}" if t_bind else HIXL_BIN
    i_exec = f"{i_bind} {HIXL_BIN}" if i_bind else HIXL_BIN
    t_ip = hc.target_node
    i_ip = hc.init_node
    same_node = (t_ip == i_ip)

    log(f"HIXL START {hc.case_id} | {hc.direction} | {hc.sync_label} | bind={cpu_bind} | {hc.client_label} -> {hc.server_label}")
    t0 = time.monotonic()
    bws: Dict[str, float] = {}
    all_ok = True
    log_sections: List[str] = []
    cmd_displays: List[str] = []

    for sb_idx, (sub_bs_csv, ts_bytes, buf_bytes) in enumerate(sub_batches):
        t_port, i_port = alloc_hixl_ports(2)
        slot_tag = f"{t_port}_{i_port}"
        eng_t = f"127.0.0.1:{t_port}" if same_node else f"{t_ip}:{t_port}"
        eng_i = f"127.0.0.1:{i_port}" if same_node else f"{i_ip}:{i_port}"
        ts_arg = _fmt_bytes_arg(ts_bytes)
        buf_arg = _fmt_bytes_arg(buf_bytes)
        out_sub = f"/tmp/hixl_out_{slot_tag}_{hc.direction}_{sb_idx}"

        t_disp = (
            f"{t_exec} --role=target --device_id={hc.target_dev} "
            f"--local_engine={eng_t} --memory={hc.target_mem} --peer_count=1 "
            f"--peer_wait_s=120 --transport={transport} --buffer_size={buf_arg}"
        )
        i_disp = (
            f"{i_exec} --role=initiator --device_id={hc.init_dev} "
            f"--local_engine={eng_i} --remote_engine={eng_t} "
            f"--memory={hc.initiator_mem} --remote_memory={hc.target_mem} --op={hc.op} "
            f"--transport={transport} --transfer_size={ts_arg} "
            f"--buffer_size={buf_arg} --block_sizes={sub_bs_csv} "
            f"--use_async={'true' if use_async else 'false'} --async_batch_num={batch_num} "
            f"--loops={loops}"
        )
        cmd_displays.append(f"[Target@{t_ip}] {t_disp}\n[Initiator@{i_ip}] {i_disp}")

        coord_port = t_port + 10000
        target_cmd = (
            f"rm -rf {out_sub}; mkdir -p {out_sub}; "
            f"nohup {t_disp} "
            f"< /dev/null > {out_sub}/target.log 2>&1 & TPID=$!; echo $TPID > {out_sub}/target.pid; "
            f"for _i in $(seq 1 30); do "
            f"  if ! kill -0 $TPID 2>/dev/null; then break; fi; "
            f"  if ss -tln 2>/dev/null | grep -qE ':{coord_port}\\b'; then break; fi; "
            f"  sleep 0.3; "
            f"done; "
            f"if ! ss -tln 2>/dev/null | grep -qE ':{coord_port}\\b'; then sleep 1; fi"
        )
        init_cmd = (
            f"rm -rf {out_sub}_init; mkdir -p {out_sub}_init; "
            f"{i_disp} --output_dir={out_sub}_init"
        )
        cleanup_cmd = (
            f"if [ -f {out_sub}/target.pid ]; then "
            f"  TPID=$(cat {out_sub}/target.pid); "
            f"  if kill -0 $TPID 2>/dev/null; then "
            f"    kill $TPID 2>/dev/null || true; sleep 0.2; "
            f"    kill -9 $TPID 2>/dev/null || true; "
            f"  fi; "
            f"fi; "
            f"cat {out_sub}/target.log 2>/dev/null || true; rm -rf {out_sub}"
        )

        trc, tout, terr = run_ssh(t_ip, target_cmd, ssh_port, key_path, timeout=60)
        if trc != 0:
            all_ok = False
            log_sections.append(f"=== SUB_BATCH {sb_idx} ({sub_bs_csv}, ts={ts_arg}, buf={buf_arg}) TARGET_START_FAIL rc={trc} ===\n{tout}\n{terr}")
            continue

        irc, iout, ierr = run_ssh(i_ip, init_cmd, ssh_port, key_path, timeout=case_timeout)
        _, csv_out, _ = run_ssh(i_ip, f"cat {out_sub}_init/*.csv 2>/dev/null || true; rm -rf {out_sub}_init", ssh_port, key_path, timeout=30)
        _, tlog, _ = run_ssh(t_ip, cleanup_cmd, ssh_port, key_path, timeout=30)

        sb_bws = parse_hixl_output(iout, csv_out)
        bws.update(sb_bws)
        if irc != 0 or len(sb_bws) == 0:
            all_ok = False
        log_sections.append(
            f"=== SUB_BATCH {sb_idx} ({sub_bs_csv}, ts={ts_arg}, buf={buf_arg}) INIT_RC={irc} ===\n"
            f"---INIT_STDOUT---\n{iout}\n---INIT_STDERR---\n{ierr}\n---CSV---\n{csv_out}\n---TARGET_LOG---\n{tlog}"
        )

    elapsed_s = round(time.monotonic() - t0, 2)
    expected_cnt = len(bs_parsed)
    ok = all_ok and (len(bws) >= expected_cnt)
    status = "PASS" if ok else "FAIL"
    save_log(
        raw_dir,
        f"hixl/{hc.case_id}_{hc.direction}.log",
        "\n\n".join(log_sections),
    )
    log(f"HIXL {status} {hc.case_id} | {hc.direction} | {hc.sync_label} | parsed_sizes={len(bws)}/{expected_cnt} | {elapsed_s}s")
    return {
        "group_id": hc.group_id,
        "subset": hc.subset,
        "subclass": hc.subclass,
        "pattern_idx": hc.pattern_idx,
        "pair_idx": hc.pair_idx,
        "direction": hc.direction,
        "transport": transport,
        "initiator_mem": hc.initiator_mem,
        "target_mem": hc.target_mem,
        "op": hc.op,
        "sync_mode": hc.sync_mode,
        "async_batch_num": batch_num,
        "sync_label": hc.sync_label,
        "meaning": hc.meaning,
        "client_label": hc.client_label,
        "server_label": hc.server_label,
        "client_ip": hc.init_node,
        "server_ip": hc.target_node,
        "display_name": hc.display_name,
        "block_sizes_desc": bs_desc,
        "transfer_size_desc": effective_ts_desc,
        "status": status,
        "bandwidths": bws,
        "command": "\n---\n".join(cmd_displays),
        "elapsed_s": elapsed_s,
    }


def run_bus_suite(
    group: GroupSpec,
    cfg: Dict[str, Any],
    worker_info: Dict[str, Dict[str, Any]],
    ssh_port: int,
    key_path: str,
    raw_dir: str,
) -> List[Dict[str, Any]]:
    cases = build_bus_cases(group)
    results: List[Dict[str, Any]] = []
    dmi_cache: Optional[Dict[str, Optional[float]]] = None
    transport = str(cfg.get("hixl", {}).get("transport", "ub"))
    transfer_size = str(cfg.get("bus", {}).get("transfer_size", "1G"))
    buffer_size = str(cfg.get("bus", {}).get("buffer_size", "2G"))
    loops = int(cfg.get("bus", {}).get("loops", 3))

    for bc in cases:
        if bc.op in ("D2H", "H2D"):
            log(f"BUS START {bc.group_id} ascend-dmi --bw -t {bc.op.lower()} -d 0 on {bc.node_a}")
            cmd = (
                f"source /opt/ascend_dmi_env.sh >/dev/null 2>&1 || true; "
                f"printf 'Y\\n' | ascend-dmi --bw -t {bc.op.lower()} -d 0 --fmt json"
            )
            rc, out, err = run_ssh(bc.node_a, cmd, ssh_port, key_path, timeout=180)
            save_log(raw_dir, f"bus/{bc.group_id}_ascend_dmi_{bc.op.lower()}.log", f"RC={rc}\n{out}\n{err}")
            parsed_dmi = parse_ascend_dmi_bandwidth(out, default_direction=bc.op)
            val = parsed_dmi.get(bc.op)
            results.append(
                {
                    "group_id": bc.group_id,
                    "category": bc.category,
                    "op": bc.op,
                    "scene": bc.scene,
                    "node_ips": bc.node_a,
                    "bandwidth_gbps": val,
                    "status": "PASS" if (rc == 0 and val is not None) else "FAIL",
                    "remark": bc.remark,
                    "command": f"[{bc.node_a}] {cmd}",
                }
            )
            log(f"BUS {'PASS' if (rc == 0 and val is not None) else 'FAIL'} {bc.op} {bc.scene} -> {val} GB/s")
            continue

        # D2D pairwise concurrent bandwidth via hixl_comm_bench (both directions simultaneously per pair)
        log(f"BUS START {bc.case_id} | {bc.scene} | pairs={bc.pairs}")
        same_node = (bc.node_a == bc.node_b)
        ports = alloc_hixl_ports(len(bc.pairs) * 2)
        pids_a: List[Tuple[str, int]] = []
        pids_b: List[Tuple[str, int]] = []
        tag = bc.case_id
        # Launch targets on both nodes for every pair (bidirectional D2D)
        t_cmds_a, t_cmds_b = [], []
        i_cmds_a, i_cmds_b = [], []
        for idx, (da, db) in enumerate(bc.pairs):
            pa, pb = ports[idx * 2], ports[idx * 2 + 1]
            ea = f"127.0.0.1:{pa}" if same_node else f"{bc.node_a}:{pa}"
            eb = f"127.0.0.1:{pb}" if same_node else f"{bc.node_b}:{pb}"
            # Target on node_b dev db listening on eb; Target on node_a dev da listening on ea
            t_cmds_b.append(
                f"nohup {HIXL_BIN} --role=target --device_id={db} --local_engine={eb} "
                f"--memory=device --peer_count=1 --peer_wait_s=90 --transport={transport} --buffer_size={buffer_size} "
                f"< /dev/null > /tmp/{tag}_tb_{idx}.log 2>&1 & echo $! > /tmp/{tag}_tb_{idx}.pid"
            )
            i_cmds_a.append(
                f"{HIXL_BIN} --role=initiator --device_id={da} --local_engine={ea} --remote_engine={eb} "
                f"--memory=device --remote_memory=device --op=write --transport={transport} "
                f"--transfer_size={transfer_size} --buffer_size={buffer_size} --block_sizes=16M --loops={loops} "
                f"> /tmp/{tag}_ia_{idx}.log 2>&1"
            )

        run_ssh(bc.node_b, "; ".join(t_cmds_b) + "; sleep 2", ssh_port, key_path, timeout=60)
        run_cmd_a = " & ".join(f"({c})" for c in i_cmds_a) + " & wait"
        irc, iout, ierr = run_ssh(bc.node_a, run_cmd_a, ssh_port, key_path, timeout=300)
        _, logs_a, _ = run_ssh(
            bc.node_a,
            f"cat /tmp/{tag}_ia_*.log 2>/dev/null || true; rm -f /tmp/{tag}_ia_*.log",
            ssh_port, key_path, timeout=30,
        )
        run_ssh(
            bc.node_b,
            f"for f in /tmp/{tag}_tb_*.pid; do [ -f \"$f\" ] && kill $(cat \"$f\") 2>/dev/null || true; done; rm -f /tmp/{tag}_tb_*.pid /tmp/{tag}_tb_*.log",
            ssh_port, key_path, timeout=30,
        )
        save_log(raw_dir, f"bus/{bc.case_id}.log", f"RC={irc}\n{logs_a}\n{ierr}")

        # Sum aggregate bandwidth across concurrent pairs
        total_bw = 0.0
        ok_pairs = 0
        for block in logs_a.split("[RESULT] throughput summary"):
            if "=" not in block:
                continue
            parsed = parse_hixl_output("[RESULT] throughput summary" + block)
            if parsed:
                total_bw += max(parsed.values())
                ok_pairs += 1
        agg_bw = round(total_bw, 2) if ok_pairs > 0 else None
        status = "PASS" if (ok_pairs == len(bc.pairs)) else "FAIL"
        bus_node_ips = bc.node_a if same_node else f"{bc.node_a},{bc.node_b}"
        bus_cmd_disp = (
            f"[Target@{bc.node_b}] " + " ; ".join(t_cmds_b)
            + f"\n[Initiator@{bc.node_a}] " + " & ".join(i_cmds_a)
        )
        results.append(
            {
                "group_id": bc.group_id,
                "category": bc.category,
                "op": bc.op,
                "scene": bc.scene,
                "node_ips": bus_node_ips,
                "bandwidth_gbps": agg_bw,
                "status": status,
                "remark": f"{bc.remark} (pairs={ok_pairs}/{len(bc.pairs)})",
                "command": bus_cmd_disp,
            }
        )
        log(f"BUS {status} {bc.op} {bc.scene} -> {agg_bw} GB/s ({ok_pairs}/{len(bc.pairs)})")

    return results


def run_group(
    group: GroupSpec,
    group_idx: int,
    cfg: Dict[str, Any],
    worker_info: Dict[str, Dict[str, Any]],
    ssh_port: int,
    key_path: str,
    raw_dir: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[Tuple[str, str], float]]:
    suites = set(cfg.get("suites", ["hccl", "hixl"]))
    hccl_res: List[Dict[str, Any]] = []
    hixl_res: List[Dict[str, Any]] = []
    bus_res: List[Dict[str, Any]] = []
    group_timings: Dict[Tuple[str, str], float] = defaultdict(float)
    hccl_base_port = 60000 + group_idx * 400

    # 1. HCCL 2-cabinet suite (per-combo pipelined concurrency within each disjoint wave)
    if "hccl" in suites:
        hccl_cfg = cfg["hccl"]
        scales = hccl_cfg.get("scales", [1, 2, 4, 8, 16])
        modes = hccl_cfg.get("modes", ["high_bw", "low_lat"])
        ops = hccl_cfg.get("operators", ["alltoall", "all_gather", "all_reduce", "broadcast", "reduce_scatter", "alltoallv", "sendrecv"])
        inter_parallel = bool(hccl_cfg.get("inter_cabinet_parallel", True))

        def _run_combo_all_ops(s_i: int, combo: HcclCombo) -> List[Dict[str, Any]]:
            out_list: List[Dict[str, Any]] = []
            for mode in modes:
                for op in ops:
                    out_list.append(
                        run_single_hccl_case(
                            combo, mode, op, cfg, worker_info,
                            ssh_port, key_path, raw_dir, s_i, hccl_base_port,
                        )
                    )
            return out_list

        waves = build_hccl_waves(group, scales)
        for wave_name, is_inter, combos in waves:
            max_w = len(combos) if (not is_inter or inter_parallel) else 1
            log(f"[{group.group_id}] HCCL wave={wave_name} combos={len(combos)} max_workers={max_w} (pipelined {len(modes)*len(ops)} ops/slot)")
            wave_scale = combos[0].scale
            t_w = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_w) as ex:
                futs = [ex.submit(_run_combo_all_ops, s_i, combo) for s_i, combo in enumerate(combos)]
                for fut in concurrent.futures.as_completed(futs):
                    hccl_res.extend(fut.result())
            group_timings[("HCCL", f"每次选{wave_scale}个节点")] += time.monotonic() - t_w

    # 2. HIXL suite (v3: per-slot pipelined concurrency within each subset, no per-pattern barriers)
    if "hixl" in suites:
        hixl_cfg = cfg["hixl"]
        subsets = hixl_cfg.get("subsets", ["1node", "2node_intra", "2node_inter"])
        directions = hixl_cfg.get("directions", list(DIRECTION_MAP.keys()))
        sync_modes = hixl_cfg.get("sync_modes", ["sync", "async"])
        async_batch_nums = [int(x) for x in hixl_cfg.get("async_batch_nums", [1, 2, 4])]
        inter_parallel = bool(hixl_cfg.get("inter_cabinet_parallel", True))

        hwaves = build_hixl_waves(
            group,
            subsets,
            directions=directions,
            sync_modes=sync_modes,
            async_batch_nums=async_batch_nums,
        )
        subset_buckets: Dict[Tuple[str, bool], Dict[int, List[HixlCase]]] = {}
        subset_order_keys: List[Tuple[str, bool]] = []
        for _wave_name, is_inter, cases in hwaves:
            if not cases:
                continue
            bkey = (cases[0].subset, is_inter)
            if bkey not in subset_buckets:
                subset_buckets[bkey] = defaultdict(list)
                subset_order_keys.append(bkey)
            for hc in cases:
                subset_buckets[bkey][hc.pair_idx].append(hc)

        def _run_hixl_slot(slot_cases: List[HixlCase]) -> List[Dict[str, Any]]:
            return [
                run_single_hixl_case(hc, cfg, worker_info, ssh_port, key_path, raw_dir)
                for hc in slot_cases
            ]

        for bkey in subset_order_keys:
            subset_name, is_inter = bkey
            slots_map = subset_buckets[bkey]
            slot_keys = sorted(slots_map.keys())
            subclass_lbl = slots_map[slot_keys[0]][0].subclass
            max_w = len(slot_keys) if (not is_inter or inter_parallel) else 1
            total_cases = sum(len(v) for v in slots_map.values())
            log(f"[{group.group_id}] HIXL subset={subset_name} ({subclass_lbl}) slots={len(slot_keys)} total_cases={total_cases} max_workers={max_w} (pipelined)")
            t_w = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_w) as ex:
                futs = [ex.submit(_run_hixl_slot, slots_map[sk]) for sk in slot_keys]
                for fut in concurrent.futures.as_completed(futs):
                    hixl_res.extend(fut.result())
            group_timings[("HIXL", subclass_lbl)] += time.monotonic() - t_w

    # 3. Bus suite (optional)
    if "bus" in suites:
        t_b = time.monotonic()
        bus_res.extend(run_bus_suite(group, cfg, worker_info, ssh_port, key_path, raw_dir))
        group_timings[("Bus", "灵衢总线带宽")] += time.monotonic() - t_b

    return hccl_res, hixl_res, bus_res, dict(group_timings)


def main() -> int:
    cfg_path = os.environ.get("BENCH_CONFIG_PATH", "/etc/bench-config/config.yaml")
    with open(cfg_path, "r", encoding="utf-8") as f:
        user_cfg = yaml.safe_load(f) or {}
    cfg = _deep_merge(DEFAULT_CONFIG, user_cfg)

    start_dt = datetime.datetime.now()
    run_id = cfg.get("run_id") or start_dt.strftime("run-%Y%m%d-%H%M%S")
    namespace = cfg.get("namespace", "default")
    image = cfg["image"]
    image_pull_secret = cfg.get("image_pull_secret", "default-secret")
    ssh_port = int(cfg.get("ssh_port", 38987))
    output_root = cfg.get("output_dir", "/mnt/sfs_turbo/yace-reports")
    run_dir = os.path.join(output_root, run_id)
    raw_dir = os.path.join(run_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    suites = set(cfg.get("suites", ["hccl", "hixl"]))

    standalone_cfg = cfg.get("standalone", {}) or {}
    standalone = bool(standalone_cfg.get("enabled", False))
    k8s: Optional[K8sClient] = None
    node_meta: Dict[str, Any] = {}
    if standalone:
        raw_cabs = standalone_cfg.get("cabinets")
        if raw_cabs:
            cabinets = {k: list(v) for k, v in raw_cabs.items()}
        else:
            cabinets = {"cab-00": resolve_input_nodes(cfg, cfg_path)}
        if not any(cabinets.values()):
            raise RuntimeError("standalone mode requires standalone.cabinets, nodes_file, or nodes")
        groups = split_into_2cab_groups(cabinets)
        all_nodes = [n for g in groups for n in g.all_nodes]
        l2_domains = {"standalone": list(all_nodes)}
        hc_domains = {"standalone": list(all_nodes)}
    else:
        k8s = K8sClient(namespace=namespace)
        topo_res = discover_topology(k8s, cfg, cfg_path)
        groups = topo_res["groups"]
        cabinets = topo_res["cabinets"]
        node_meta = topo_res["node_meta"]
        l2_domains = topo_res["l2_domains"]
        hc_domains = topo_res["hc_domains"]
        all_nodes = [n for g in groups for n in g.all_nodes]

    log(f"Run {run_id} (standalone={standalone}): {len(hc_domains)} hypercluster(s), {len(l2_domains)} L2 group(s), {len(cabinets)} L1 cabinet(s), {len(all_nodes)} nodes, {len(groups)} 2-cab group(s)")
    for g in groups:
        log(
            f"  {g.group_id}: hc={g.hypercluster or '-'} L2={g.hyperinstance_group or '-'} "
            f"cabA={g.cab_a_id} ({len(g.cab_a_nodes)}) cabB={g.cab_b_id} ({len(g.cab_b_nodes)})"
        )

    # Prepare SSH keypair
    tmpdir = tempfile.mkdtemp(prefix="bench_ssh_")
    if standalone and standalone_cfg.get("ssh_key_path"):
        key_path = str(standalone_cfg["ssh_key_path"])
        priv_bytes = b""
        pub_bytes = b""
    else:
        key_path = os.path.join(tmpdir, "id_rsa")
        subprocess.run(["ssh-keygen", "-t", "rsa", "-b", "2048", "-N", "", "-f", key_path, "-q"], check=True)
        with open(key_path, "rb") as f:
            priv_bytes = f.read()
        with open(key_path + ".pub", "rb") as f:
            pub_bytes = f.read()

    ssh_secret_name = f"bench-ssh-{run_id}"
    scripts_cm_name = cfg.get("scripts_configmap_name", "ascend950dt-bench-scripts")
    labels = {"app": "ascend950dt-stress-bench", "run-id": run_id}
    created_pods: List[str] = []
    node_to_pod: Dict[str, str] = {}
    worker_info: Dict[str, Dict[str, Any]] = {}

    hccl_results: List[Dict[str, Any]] = []
    cluster_hccl_results: List[Dict[str, Any]] = []
    hixl_results: List[Dict[str, Any]] = []
    bus_results: List[Dict[str, Any]] = []
    timing_map: Dict[Tuple[str, str], float] = {}
    any_failure = False

    try:
        if not standalone and k8s is not None:
            k8s.create_or_replace_secret(
                ssh_secret_name,
                {"id_rsa": priv_bytes, "id_rsa.pub": pub_bytes},
                labels,
            )
            npu_res = cfg.get("topology", {}).get("npu_resource_name", "huawei.com/ascend-1980")
            ub_res = cfg.get("topology", {}).get("ub_resource_name", "huawei.com/ub_rdma")
            npus_per_node = int(cfg.get("npus_per_node", 8))
            roce_switch = bool(cfg.get("hccl", {}).get("roce_switch", False))
            build_hccl = ("hccl" in suites) or ("cluster_hccl" in suites)
            build_hixl = ("hixl" in suites) or ("bus" in suites)

            # Launch persistent worker pods in parallel
            for idx, node_name in enumerate(all_nodes):
                safe_ip = node_name.replace(".", "-")
                pname = f"yace-w-{run_id[-6:]}-{idx:02d}-{safe_ip}"[:63]
                spec = build_worker_pod_spec(
                    pod_name=pname,
                    node_name=node_name,
                    namespace=namespace,
                    image=image,
                    image_pull_secret=image_pull_secret,
                    ssh_secret_name=ssh_secret_name,
                    scripts_cm_name=scripts_cm_name,
                    ssh_port=ssh_port,
                    build_hccl=build_hccl,
                    build_hixl=build_hixl,
                    roce_switch=roce_switch,
                    output_host_path=output_root,
                    npu_resource_name=npu_res,
                    ub_resource_name=ub_res,
                    npus_per_node=npus_per_node,
                    run_id=run_id,
                )
                k8s.create_pod(spec)
                created_pods.append(pname)
                node_to_pod[node_name] = pname
            log(f"Created {len(created_pods)} worker pods; waiting for Running...")
            k8s.wait_pods_running(created_pods, timeout_s=int(cfg.get("worker_start_timeout", 600)))

        # Wait until /tmp/worker_ready appears on every worker (compilation done)
        ready_timeout = int(cfg.get("worker_ready_timeout", 900))
        deadline = time.time() + ready_timeout
        pending = set(all_nodes)
        while pending and time.time() < deadline:
            for node_name in sorted(list(pending)):
                if not standalone and k8s is not None and node_name in node_to_pod:
                    pname = node_to_pod[node_name]
                    pod = k8s.get_pod(pname)
                    phase = pod.get("status", {}).get("phase", "") if pod else ""
                    if phase in ("Failed", "Succeeded"):
                        logs = k8s.get_pod_logs(pname, tail_lines=100)
                        raise RuntimeError(
                            f"Worker Pod {pname} on {node_name} terminated unexpectedly in phase={phase}\n---WORKER LOGS---\n{logs}"
                        )
                rc, out, _ = run_ssh(node_name, "cat /tmp/worker_ready 2>/dev/null", ssh_port, key_path, timeout=20)
                if rc == 0 and out.strip().startswith("{"):
                    try:
                        worker_info[node_name] = json.loads(out.strip())
                        pending.remove(node_name)
                        log(f"Worker READY {node_name}: {worker_info[node_name]}")
                    except json.JSONDecodeError:
                        pass
            if pending:
                log(f"Waiting for {len(pending)} workers to finish build & sshd init...")
                time.sleep(10)
        if pending:
            raise RuntimeError(f"Workers failed to become ready within {ready_timeout}s: {sorted(pending)}")

        if "hixl" in suites:
            hixl_cpu_bind = bool(cfg.get("hixl", {}).get("cpu_bind", True))
            log(f"HIXL cpu_bind={hixl_cpu_bind}")
            if hixl_cpu_bind:
                ensure_worker_npu_topo(all_nodes, worker_info, ssh_port, key_path)

        # Phase 1: Run all 2-cabinet groups in parallel
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(groups))) as ex:
            futs = [
                ex.submit(run_group, g, gi, cfg, worker_info, ssh_port, key_path, raw_dir)
                for gi, g in enumerate(groups)
            ]
            for fut in concurrent.futures.as_completed(futs):
                gr_h, gr_x, gr_b, gr_t = fut.result()
                hccl_results.extend(gr_h)
                hixl_results.extend(gr_x)
                bus_results.extend(gr_b)
                for k, v in gr_t.items():
                    timing_map[k] = max(timing_map.get(k, 0.0), v)

        # Phase 1.5 & Phase 2: Respect network domains (UB -> L2 hyperinstance-group; RoCE -> hypercluster)
        roce_mode = bool(cfg.get("hccl", {}).get("roce_switch", False))
        scale_domains = hc_domains if roce_mode else l2_domains
        domain_label = "hypercluster" if roce_mode else "L2(hyperinstance-group)"
        cl_cfg = cfg.get("cluster_hccl", {})
        hccl_modes = cfg.get("hccl", {}).get("modes", ["high_bw", "low_lat"])
        hccl_ops = cfg.get("hccl", {}).get("operators", ["alltoall", "all_gather", "all_reduce", "broadcast", "reduce_scatter", "alltoallv", "sendrecv"])
        extra_scales = cfg.get("hccl", {}).get("extra_scales", [])

        for dom_idx, (dom_id, dom_nodes) in enumerate(scale_domains.items()):
            extra_combos: List[HcclCombo] = []
            if "hccl" in suites:
                extra_combos = build_extra_hccl_combos(dom_nodes, extra_scales)
                for ec in extra_combos:
                    ec.group_id = f"cluster-{dom_idx:02d}" if len(scale_domains) > 1 else "cluster"
                    log(f"Phase 1.5 Extra HCCL [{domain_label}={dom_id}] scale={ec.scale}: ops={hccl_ops}, modes={hccl_modes}")
                    t_e = time.monotonic()
                    for mode in hccl_modes:
                        for op in hccl_ops:
                            cluster_hccl_results.append(
                                run_single_hccl_case(
                                    ec, mode, op, cfg, worker_info,
                                    ssh_port, key_path, raw_dir, slot_idx=0, hccl_base_port=63000 + dom_idx * 50 + ec.scale * 10,
                                )
                            )
                    timing_map[("HCCL", f"每次选{ec.scale}个节点")] = max(
                        timing_map.get(("HCCL", f"每次选{ec.scale}个节点"), 0.0), time.monotonic() - t_e
                    )

            if ("hccl" in suites) or ("cluster_hccl" in suites):
                dom_cabs = {g.cab_a_id for g in groups if (g.hypercluster if roce_mode else g.hyperinstance_group) == dom_id}
                dom_cabs |= {g.cab_b_id for g in groups if g.cab_b_id and (g.hypercluster if roce_mode else g.hyperinstance_group) == dom_id}
                cl_combo = build_cluster_hccl_combo(
                    dom_nodes,
                    num_cabinets=len(dom_cabs) if dom_cabs else len(cabinets),
                    force=bool(cl_cfg.get("force", False)),
                    already_covered_scales=[ec.scale for ec in extra_combos],
                )
                if cl_combo and (cl_cfg.get("enabled", True)):
                    cl_combo.group_id = f"cluster-{dom_idx:02d}" if len(scale_domains) > 1 else "cluster"
                    cl_ops = cl_cfg.get("operators", hccl_ops)
                    cl_modes = cl_cfg.get("modes", hccl_modes)
                    log(f"Phase 2 Cluster HCCL [{domain_label}={dom_id}]: {cl_combo.display_nodes}, ops={cl_ops}, modes={cl_modes}")
                    t_c = time.monotonic()
                    for mode in cl_modes:
                        for op in cl_ops:
                            cluster_hccl_results.append(
                                run_single_hccl_case(
                                    cl_combo, mode, op, cfg, worker_info,
                                    ssh_port, key_path, raw_dir, slot_idx=0, hccl_base_port=64000 + dom_idx * 50,
                                )
                            )
                    timing_map[("HCCL", f"每次选{cl_combo.scale}个节点")] = max(
                        timing_map.get(("HCCL", f"每次选{cl_combo.scale}个节点"), 0.0), time.monotonic() - t_c
                    )

        all_recs = hccl_results + cluster_hccl_results + hixl_results + bus_results
        any_failure = any(r.get("status") != "PASS" for r in all_recs)

    except Exception as exc:
        any_failure = True
        log(f"FATAL: {exc}\n{traceback.format_exc()}")
    finally:
        end_dt = datetime.datetime.now()
        hccl_cfg_m = cfg.get("hccl", {})
        b_sz = str(hccl_cfg_m.get("begin_size", "1K"))
        e_sz = str(hccl_cfg_m.get("end_size", "8G"))
        size_label = str(hccl_cfg_m.get("size_label") or (f"{b_sz}~{e_sz}" if b_sz != e_sz else e_sz))

        # Build ordered timing_records with PASS/TOTAL counts
        case_stats: Dict[Tuple[str, str], List[int]] = defaultdict(lambda: [0, 0])
        for r in hccl_results + cluster_hccl_results:
            key = ("HCCL", f"每次选{int(r.get('scale', 0))}个节点")
            case_stats[key][1] += 1
            if r.get("status") == "PASS":
                case_stats[key][0] += 1
        for hr in hixl_results:
            key = ("HIXL", hr.get("subclass", hr.get("subset", "")))
            case_stats[key][1] += 1
            if hr.get("status") == "PASS":
                case_stats[key][0] += 1
        for br in bus_results:
            key = ("Bus", "灵衢总线带宽")
            case_stats[key][1] += 1
            if br.get("status") == "PASS":
                case_stats[key][0] += 1

        def _timing_sort_key(item: Tuple[Tuple[str, str], float]):
            ttype, cname = item[0]
            if ttype == "HCCL":
                digits = "".join(ch for ch in cname if ch.isdigit())
                return (0, int(digits) if digits else 999, cname)
            if ttype == "HIXL":
                order = {"单机双卡": 0, "同柜跨节点": 1, "跨柜跨节点": 2}
                return (1, order.get(cname, 9), cname)
            return (2, 0, cname)

        all_timing_keys = set(timing_map.keys()) | set(case_stats.keys())
        timing_records = []
        for (ttype, cname), sec in sorted(
            [((k), timing_map.get(k, 0.0)) for k in all_timing_keys],
            key=_timing_sort_key,
        ):
            passed_c, total_c = case_stats.get((ttype, cname), [0, 0])
            timing_records.append(
                {
                    "test_type": ttype,
                    "case_name": cname,
                    "elapsed_seconds": round(sec, 2),
                    "elapsed_minutes": round(sec / 60.0, 2),
                    "passed": passed_c,
                    "total": total_c,
                }
            )

        meta = {
            "run_id": run_id,
            "start_time": start_dt.isoformat(timespec="seconds"),
            "end_time": end_dt.isoformat(timespec="seconds"),
            "duration_seconds": round((end_dt - start_dt).total_seconds(), 2),
            "total_cabinets": len(cabinets),
            "total_nodes": len(all_nodes),
            "hccl_size_label": size_label,
            "hccl_high_bw_record_size": str(hccl_cfg_m.get("high_bw_record_size", e_sz)),
            "hccl_low_lat_record_size": str(hccl_cfg_m.get("low_lat_record_size", b_sz)),
            "groups": [
                {
                    "group_id": g.group_id,
                    "hypercluster": g.hypercluster,
                    "hyperinstance_group": g.hyperinstance_group,
                    "cab_a": g.cab_a_id,
                    "cab_b": g.cab_b_id,
                    "cab_a_nodes": list(g.cab_a_nodes),
                    "cab_b_nodes": list(g.cab_b_nodes),
                    "nodes": g.all_nodes,
                }
                for g in groups
            ],
            "node_topology": node_meta,
            "workers": {
                ip: {
                    "hostname": w.get("hostname", ""),
                    "ip": w.get("ip", ip),
                    "default_iface": w.get("default_iface", ""),
                    "hixl_so_replaced": w.get("hixl_so_replaced", False),
                    "hixl_so_ldd": w.get("hixl_so_ldd", ""),
                }
                for ip, w in sorted(worker_info.items())
            },
            "config": cfg,
        }
        try:
            paths = generate_reports(
                output_dir=run_dir,
                meta=meta,
                hccl_results=hccl_results,
                cluster_hccl_results=cluster_hccl_results,
                hixl_results=hixl_results,
                bus_results=bus_results,
                hccl_ops=cfg.get("hccl", {}).get("operators"),
                hixl_block_sizes=[b.strip() for b in str(cfg.get("hixl", {}).get("block_sizes", "")).split(",") if b.strip()],
                hixl_directions=cfg.get("hixl", {}).get("directions"),
                timing_records=timing_records,
            )
            log(f"Reports generated: {paths}")
        except Exception as rexc:
            log(f"ERROR generating reports: {rexc}\n{traceback.format_exc()}")

        keep_on_fail = bool(cfg.get("keep_workers_on_failure", False))
        if not standalone and k8s is not None:
            if not (keep_on_fail and any_failure):
                log(f"Cleaning up {len(created_pods)} worker pods and secret {ssh_secret_name}...")
                for pname in created_pods:
                    k8s.delete_pod(pname, grace_period=0)
                k8s.delete_secret(ssh_secret_name)
            else:
                log("keep_workers_on_failure=true; leaving worker pods alive for debugging.")

    return 1 if any_failure else 0


if __name__ == "__main__":
    sys.exit(main())
