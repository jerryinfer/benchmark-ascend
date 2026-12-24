#!/usr/bin/env python3
"""Read-only preview of K8s 3-level Volcano label grouping and test case counts.

Pure Python stdlib (no PyYAML or requests required on the host node).
"""
import argparse
import json
import os
import re
import subprocess
import sys
from typing import Any, Dict, List

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from matrix import (
    build_bus_cases,
    build_cluster_hccl_combo,
    build_extra_hccl_combos,
    build_hccl_waves,
    build_hixl_waves,
    group_k8s_nodes_by_labels,
)
from parsers import load_nodes_file, parse_nodes_text

DEFAULT_CONFIG: Dict[str, Any] = {
    "run_id": "",
    "namespace": "default",
    "output_dir": "/mnt/sfs_turbo/yace-reports",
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
        "roce_switch": False,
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
    },
}


def _strip_comment(line: str) -> str:
    in_sq = False
    in_dq = False
    for i, ch in enumerate(line):
        if ch == "'" and not in_dq:
            in_sq = not in_sq
        elif ch == '"' and not in_sq:
            in_dq = not in_dq
        elif ch == "#" and not in_sq and not in_dq:
            return line[:i]
    return line


def _parse_scalar(val: str) -> Any:
    s = val.strip()
    if s == "":
        return None
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        return s[1:-1]
    sl = s.lower()
    if sl == "true":
        return True
    if sl == "false":
        return False
    if sl in ("null", "none", "~"):
        return None
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part) for part in inner.split(",")]
    if s == "{}":
        return {}
    if re.match(r"^-?\d+$", s):
        return int(s)
    if re.match(r"^-?\d+\.\d+$", s):
        return float(s)
    return s


def _load_yaml_simple(path: str) -> Dict[str, Any]:
    try:
        import yaml  # type: ignore
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except ImportError:
        pass

    root: Dict[str, Any] = {}
    stack: List[Any] = [(-1, root)]  # list of (indent, container)
    raw_lines = open(path, "r", encoding="utf-8").read().splitlines()
    tokens = []
    for raw in raw_lines:
        cleaned = _strip_comment(raw).rstrip()
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        tokens.append((indent, cleaned.strip()))

    for idx, (indent, text) in enumerate(tokens):
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if text.startswith("- "):
            item = _parse_scalar(text[2:])
            if isinstance(parent, list):
                parent.append(item)
            continue
        m = re.match(r"^([^:]+):\s*(.*)$", text)
        if not m:
            continue
        key = m.group(1).strip().strip("'\"")
        val_str = m.group(2).strip()
        if val_str == "":
            # Peek next line to decide dict vs list
            nxt = tokens[idx + 1] if idx + 1 < len(tokens) else None
            if nxt and nxt[0] > indent and nxt[1].startswith("- "):
                container: Any = []
            else:
                container = {}
            if isinstance(parent, dict):
                parent[key] = container
            stack.append((indent, container))
        else:
            if isinstance(parent, dict):
                parent[key] = _parse_scalar(val_str)
    return root


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _resolve_input_nodes(cfg: Dict[str, Any], cfg_path: str) -> List[str]:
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


def _kubectl_json(args: List[str], kubeconfig: str) -> dict:
    cmd = ["kubectl"]
    if kubeconfig:
        cmd += ["--kubeconfig", kubeconfig]
    cmd += args
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({' '.join(cmd)}): {proc.stderr.strip()}")
    return json.loads(proc.stdout)


def main() -> int:
    ap = argparse.ArgumentParser(description="Preview Ascend 950DT K8s topology grouping (read-only).")
    ap.add_argument("-c", "--config", default=os.path.join(REPO_ROOT, "config", "bench-config.yaml"))
    ap.add_argument("-n", "--nodes", default="", help="Override 1-column node list file")
    ap.add_argument("--kubeconfig", default="")
    ap.add_argument("--ignore-busy", action="store_true", help="Do not fail preview if requested nodes have NPU pods")
    args = ap.parse_args()

    user_cfg = _load_yaml_simple(args.config)
    cfg = _deep_merge(DEFAULT_CONFIG, user_cfg)
    topo_cfg = dict(cfg.get("topology") or {})
    if args.ignore_busy:
        topo_cfg["only_free_nodes"] = False

    requested = load_nodes_file(args.nodes) if args.nodes else _resolve_input_nodes(cfg, args.config)
    print(f"Config: {args.config}")
    print(f"Requested nodes: {len(requested)}" + (f" (from {args.nodes or cfg.get('nodes_file') or 'inline'})" if requested else " (auto-discover)"))
    print(f"Suites: {cfg.get('suites')} | hixl.cpu_bind={cfg.get('hixl', {}).get('cpu_bind')} | output_dir={cfg.get('output_dir')}")

    nodes_data = _kubectl_json(["get", "nodes", "-o", "json"], args.kubeconfig).get("items", [])
    pods_data = _kubectl_json(["get", "pods", "-A", "-o", "json"], args.kubeconfig).get("items", [])
    npu_res = topo_cfg.get("npu_resource_name", "huawei.com/ascend-1980")
    busy_nodes = set()
    for p in pods_data:
        if p.get("status", {}).get("phase") not in ("Running", "Pending"):
            continue
        nn = p.get("spec", {}).get("nodeName")
        if not nn:
            continue
        for c in p.get("spec", {}).get("containers", []):
            if int(c.get("resources", {}).get("limits", {}).get(npu_res, 0)) > 0:
                busy_nodes.add(nn)
                break

    res = group_k8s_nodes_by_labels(nodes_data, requested_nodes=requested or None, topo_cfg=topo_cfg, busy_nodes=busy_nodes)
    groups = res["groups"]
    node_meta = res["node_meta"]
    print(
        f"\nGrouped: {len(res['hc_domains'])} hypercluster(s) | "
        f"{len(res['l2_domains'])} L2(hyperinstance-group) | "
        f"{len(res['cabinets'])} L1(hypernode) | "
        f"{len(node_meta)} node(s) | {len(groups)} 2-cab group(s)"
    )

    suites = set(cfg.get("suites", ["hccl", "hixl"]))
    hccl_cfg = cfg.get("hccl", {})
    hixl_cfg = cfg.get("hixl", {})
    total_hccl = 0
    total_hixl = 0
    total_bus = 0

    for g in groups:
        print(f"\n[{g.group_id}]")
        print(f"  hypercluster (RoCE)        : {g.hypercluster}")
        print(f"  hyperinstance-group (L2 UB): {g.hyperinstance_group}")
        print(f"  cabA (L1={g.cab_a_id}, {len(g.cab_a_nodes)}): {', '.join(g.cab_a_nodes)}")
        if g.cab_b_id:
            print(f"  cabB (L1={g.cab_b_id}, {len(g.cab_b_nodes)}): {', '.join(g.cab_b_nodes)}")
        for n in g.all_nodes:
            if node_meta[n]["busy"]:
                print(f"  [BUSY] {n} has active NPU workload")

        if "hccl" in suites:
            waves = build_hccl_waves(g, hccl_cfg.get("scales", [1, 2, 4, 8, 16]))
            n_combos = sum(len(c) for _, _, c in waves)
            n_cases = n_combos * len(hccl_cfg.get("modes", [])) * len(hccl_cfg.get("operators", []))
            total_hccl += n_cases
            print(f"  HCCL: {n_combos} combos x {len(hccl_cfg.get('modes', []))} modes x {len(hccl_cfg.get('operators', []))} ops = {n_cases} cases")
        if "hixl" in suites:
            hwaves = build_hixl_waves(
                g,
                hixl_cfg.get("subsets", ["1node", "2node_intra", "2node_inter"]),
                directions=hixl_cfg.get("directions"),
                sync_modes=hixl_cfg.get("sync_modes"),
                async_batch_nums=hixl_cfg.get("async_batch_nums"),
            )
            n_x = sum(len(cs) for _, _, cs in hwaves)
            total_hixl += n_x
            print(f"  HIXL: {n_x} cases")
        if "bus" in suites:
            n_b = len(build_bus_cases(g))
            total_bus += n_b
            print(f"  Bus: {n_b} cases")

    roce_mode = bool(hccl_cfg.get("roce_switch", False))
    domains = res["hc_domains"] if roce_mode else res["l2_domains"]
    npus_per_node = int(cfg.get("npus_per_node", 8))
    for dom_id, dom_nodes in domains.items():
        extras = build_extra_hccl_combos(dom_nodes, hccl_cfg.get("extra_scales", [])) if "hccl" in suites else []
        for ec in extras:
            cnt = len(hccl_cfg.get("modes", [])) * len(hccl_cfg.get("operators", []))
            total_hccl += cnt
            print(f"\n[Extra HCCL] domain={dom_id} scale={ec.scale} cases={cnt}")
        if ("hccl" in suites) or ("cluster_hccl" in suites):
            cl_cfg = cfg.get("cluster_hccl", {})
            dom_cabs = {g.cab_a_id for g in groups if (g.hypercluster if roce_mode else g.hyperinstance_group) == dom_id}
            dom_cabs |= {g.cab_b_id for g in groups if g.cab_b_id and (g.hypercluster if roce_mode else g.hyperinstance_group) == dom_id}
            cl = build_cluster_hccl_combo(dom_nodes, len(dom_cabs), force=bool(cl_cfg.get("force", False)), already_covered_scales=[e.scale for e in extras])
            if cl and cl_cfg.get("enabled", True):
                cl_ops = cl_cfg.get("operators", hccl_cfg.get("operators", [
                    "alltoall", "all_gather", "all_reduce", "broadcast",
                    "reduce_scatter", "alltoallv", "sendrecv",
                ]))
                cl_modes = cl_cfg.get("modes", hccl_cfg.get("modes", []))
                cnt = len(cl_modes) * len(cl_ops)
                total_hccl += cnt
                print(
                    f"\n[Cluster HCCL] domain={dom_id} scale={cl.scale} "
                    f"({cl.scale} nodes x {npus_per_node} = {cl.scale * npus_per_node} NPUs) "
                    f"ops={cl_ops} modes={cl_modes} cases={cnt}"
                )

    print(f"\nTOTAL PLANNED CASES: HCCL={total_hccl} + HIXL={total_hixl} + Bus={total_bus} = {total_hccl + total_hixl + total_bus}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
