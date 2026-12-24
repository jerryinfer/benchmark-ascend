#!/usr/bin/env python3
"""Topology grouping and test-matrix builders for Ascend 950DT stress benchmarks."""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class GroupSpec:
    group_id: str
    cab_a_id: str
    cab_a_nodes: List[str]
    cab_b_id: str = ""
    cab_b_nodes: List[str] = field(default_factory=list)
    group_idx: int = 0
    hypercluster: str = ""
    hyperinstance_group: str = ""

    @property
    def all_nodes(self) -> List[str]:
        return list(self.cab_a_nodes) + list(self.cab_b_nodes)

    def node_label(self, ip: str) -> str:
        try:
            idx = self.all_nodes.index(ip)
            return f"节点{idx}"
        except ValueError:
            return ip

    def node_display(self, ip: str) -> str:
        try:
            idx = self.all_nodes.index(ip)
            return f"节点{idx}({ip})"
        except ValueError:
            return ip

    def cab_node_label(self, ip: str) -> str:
        if ip in self.cab_a_nodes:
            return f"柜{self.group_idx * 2}-节点{self.cab_a_nodes.index(ip)}"
        if ip in self.cab_b_nodes:
            return f"柜{self.group_idx * 2 + 1}-节点{self.cab_b_nodes.index(ip)}"
        return ip

    def cab_node_display(self, ip: str) -> str:
        if ip in self.cab_a_nodes:
            return f"柜{self.group_idx * 2}-节点{self.cab_a_nodes.index(ip)}({ip})"
        if ip in self.cab_b_nodes:
            return f"柜{self.group_idx * 2 + 1}-节点{self.cab_b_nodes.index(ip)}({ip})"
        return ip


@dataclass
class HcclCombo:
    combo_id: str
    group_id: str
    scale: int
    wave_name: str
    scope: str  # intra | inter | single | extra | cluster
    nodes: List[str]
    display_nodes: str


HIXL_DIRECTION_META: Dict[str, Tuple[str, str, str, str]] = {
    "D2rD": ("device", "device", "write", "Device 写往远程 Device"),
    "rD2D": ("device", "device", "read", "从远程 Device 读回 Device"),
    "D2rH": ("device", "host", "write", "Device 写往远程 Host"),
    "rH2D": ("device", "host", "read", "从远程 Host 读回 Device"),
    "H2rH": ("host", "host", "write", "Host 写往远程 Host"),
    "rH2H": ("host", "host", "read", "从远程 Host 读回 Host"),
    "H2rD": ("host", "device", "write", "Host 写往远程 Device"),
    "rD2H": ("host", "device", "read", "从远程 Device 读回 Host"),
}

def _cpu_for_npu(dev: int) -> int:
    return 0 if int(dev) < 4 else 1


# v3-1 NPU pair sets for D2rD / rD2D full-8-card coverage
SINGLE_CROSS_NPU_PAIRS: List[Tuple[int, int]] = [(0, 4), (1, 5), (2, 6), (3, 7)]
SINGLE_SAME_NPU_PAIRS: List[Tuple[int, int]] = [(0, 1), (2, 3), (4, 5), (6, 7)]
DUAL_SAME_NPU_PAIRS: List[Tuple[int, int]] = [(i, i) for i in range(8)]
DUAL_CROSS_NPU_PAIRS: List[Tuple[int, int]] = [(0, 4), (1, 5), (2, 6), (3, 7), (4, 0), (5, 1), (6, 2), (7, 3)]

# Host-involved representative patterns (10 each):
# (direction, client_ep_label, server_ep_label, init_dev, init_cpu, target_dev, target_cpu)
SINGLE_HOST_PATTERNS: List[Tuple[str, str, str, int, int, int, int]] = [
    ("D2rH", "NPU0", "CPU0", 0, 0, 1, 0),
    ("D2rH", "NPU4", "CPU0", 4, 1, 0, 0),
    ("rH2D", "NPU0", "CPU0", 0, 0, 1, 0),
    ("rH2D", "NPU4", "CPU0", 4, 1, 0, 0),
    ("H2rH", "CPU0", "CPU1", 0, 0, 4, 1),
    ("rH2H", "CPU0", "CPU1", 0, 0, 4, 1),
    ("H2rD", "CPU0", "NPU0", 1, 0, 0, 0),
    ("H2rD", "CPU0", "NPU4", 0, 0, 4, 1),
    ("rD2H", "CPU0", "NPU0", 1, 0, 0, 0),
    ("rD2H", "CPU0", "NPU4", 0, 0, 4, 1),
]

DUAL_HOST_PATTERNS: List[Tuple[str, str, str, int, int, int, int]] = [
    ("D2rH", "NPU0", "CPU0", 0, 0, 0, 0),
    ("D2rH", "NPU4", "CPU0", 4, 1, 0, 0),
    ("rH2D", "NPU0", "CPU0", 0, 0, 0, 0),
    ("rH2D", "NPU4", "CPU0", 4, 1, 0, 0),
    ("H2rH", "CPU0", "CPU0", 0, 0, 0, 0),
    ("rH2H", "CPU0", "CPU0", 0, 0, 0, 0),
    ("H2rD", "CPU0", "NPU0", 0, 0, 0, 0),
    ("H2rD", "CPU0", "NPU4", 0, 0, 4, 1),
    ("rD2H", "CPU0", "NPU0", 0, 0, 0, 0),
    ("rD2H", "CPU0", "NPU4", 0, 0, 4, 1),
]


def _build_single_patterns(npu_pairs: List[Tuple[int, int]]) -> List[Tuple[str, str, str, int, int, int, int]]:
    pats: List[Tuple[str, str, str, int, int, int, int]] = []
    for d in ("D2rD", "rD2D"):
        for d1, d2 in npu_pairs:
            pats.append((d, f"NPU{d1}", f"NPU{d2}", d1, _cpu_for_npu(d1), d2, _cpu_for_npu(d2)))
    pats.extend(SINGLE_HOST_PATTERNS)
    return pats


def _build_dual_patterns(npu_pairs: List[Tuple[int, int]]) -> List[Tuple[str, str, str, int, int, int, int]]:
    pats: List[Tuple[str, str, str, int, int, int, int]] = []
    for d in ("D2rD", "rD2D"):
        for d1, d2 in npu_pairs:
            pats.append((d, f"NPU{d1}", f"NPU{d2}", d1, _cpu_for_npu(d1), d2, _cpu_for_npu(d2)))
    pats.extend(DUAL_HOST_PATTERNS)
    return pats


# Legacy aliases (kept for compatibility if imported externally)
SINGLE_NODE_PATTERNS = _build_single_patterns(SINGLE_CROSS_NPU_PAIRS)
DUAL_NODE_PATTERNS = _build_dual_patterns(DUAL_SAME_NPU_PAIRS)


@dataclass
class HixlCase:
    case_id: str
    group_id: str
    subset: str  # 1node | 2node_intra | 2node_inter
    subclass: str  # 单机双卡 | 同柜跨节点 | 跨柜跨节点
    wave_name: str
    scope: str  # single | intra | inter
    pattern_idx: int
    pair_idx: int
    direction: str
    initiator_mem: str
    target_mem: str
    op: str
    meaning: str
    sync_mode: str  # sync | async
    async_batch_num: int  # 1 | 2 | 4
    sync_label: str  # 同步 | 异步(1) | 异步(2) | 异步(4)
    client_label: str
    server_label: str
    display_name: str
    target_node: str
    target_dev: int
    target_cpu: int
    init_node: str
    init_dev: int
    init_cpu: int


@dataclass
class BusCase:
    case_id: str
    group_id: str
    category: str
    op: str  # D2H | H2D | D2D
    scene: str
    node_a: str
    node_b: str
    pairs: List[Tuple[int, int]]  # [(init_dev, target_dev), ...]
    remark: str


def split_into_2cab_groups(cabinets_map: Dict[str, List[str]]) -> List[GroupSpec]:
    """Pair cabinets 2-by-2 (preserving sorted cabinet ID order) into GroupSpec list."""
    cab_ids = sorted(cabinets_map.keys())
    groups: List[GroupSpec] = []
    idx = 0
    g_num = 0
    while idx < len(cab_ids):
        cab_a = cab_ids[idx]
        nodes_a = list(cabinets_map[cab_a])
        if idx + 1 < len(cab_ids):
            cab_b = cab_ids[idx + 1]
            nodes_b = list(cabinets_map[cab_b])
            groups.append(
                GroupSpec(
                    group_id=f"group-{g_num:02d}",
                    cab_a_id=cab_a,
                    cab_a_nodes=nodes_a,
                    cab_b_id=cab_b,
                    cab_b_nodes=nodes_b,
                    group_idx=g_num,
                )
            )
            idx += 2
        else:
            groups.append(
                GroupSpec(
                    group_id=f"group-{g_num:02d}",
                    cab_a_id=cab_a,
                    cab_a_nodes=nodes_a,
                    group_idx=g_num,
                )
            )
            idx += 1
        g_num += 1
    return groups


def group_k8s_nodes_by_labels(
    k8s_nodes: List[Dict],
    requested_nodes: Optional[List[str]] = None,
    topo_cfg: Optional[Dict] = None,
    busy_nodes: Optional[set] = None,
) -> Dict:
    """
    Group Kubernetes nodes by 3-level Volcano topology labels:
      1. volcano.sh/hypercluster         (same parameter-plane RoCE network)
      2. volcano.sh/hyperinstance-group  (same L2 supernode/hyper-plane UB domain)
      3. volcano.sh/hypernode            (same L1 cabinet / 8-node domain)

    2-cabinet GroupSpec pairs are formed STRICTLY within the same L2 domain
    (volcano.sh/hyperinstance-group) so UB tests never cross L2 boundaries.
    """
    cfg = topo_cfg or {}
    hc_label = cfg.get("hypercluster_label", "volcano.sh/hypercluster")
    l2_label = cfg.get("hyperinstance_group_label", "volcano.sh/hyperinstance-group")
    l2_fallback = cfg.get("hyperinstance_group_fallback_label", cfg.get("superpod_label", "network.scitix.ai/pod"))
    l1_label = cfg.get("cabinet_label", "volcano.sh/hypernode")
    l1_fallback = cfg.get("cabinet_fallback_label", "network.scitix.ai/unit")
    chip_label = cfg.get("chip_label", "node.kubernetes.io/npu.chip.name")
    chip_value = cfg.get("chip_value", "Ascend950DT")
    only_free = bool(cfg.get("only_free_nodes", True))
    busy = set(busy_nodes or ())

    filter_hc = str(cfg.get("hypercluster", "") or "").strip()
    filter_l2 = str(cfg.get("hyperinstance_group", "") or cfg.get("superpod_id", "") or "").strip()
    filter_cabs = set(cfg.get("cabinets", []) or [])
    max_cabinets = int(cfg.get("max_cabinets", 0) or 0)

    by_name: Dict[str, Dict] = {}
    by_ip: Dict[str, Dict] = {}
    for n in k8s_nodes:
        name = n["metadata"]["name"]
        by_name[name] = n
        for addr in n.get("status", {}).get("addresses", []):
            if addr.get("type") == "InternalIP" and addr.get("address"):
                by_ip[addr["address"]] = n

    def _node_ip(n: Dict) -> str:
        for addr in n.get("status", {}).get("addresses", []):
            if addr.get("type") == "InternalIP" and addr.get("address"):
                return addr["address"]
        return n["metadata"]["name"]

    def _is_ready(n: Dict) -> bool:
        conds = {c["type"]: c["status"] for c in n.get("status", {}).get("conditions", [])}
        return conds.get("Ready") == "True"

    selected: List[Dict] = []
    if requested_nodes:
        missing: List[str] = []
        not_ready: List[str] = []
        busy_hit: List[str] = []
        seen_names = set()
        for entry in requested_nodes:
            key = str(entry).strip()
            if not key:
                continue
            n = by_name.get(key) or by_ip.get(key)
            if not n:
                missing.append(key)
                continue
            nname = n["metadata"]["name"]
            if nname in seen_names:
                continue
            seen_names.add(nname)
            if not _is_ready(n):
                not_ready.append(nname)
            if only_free and nname in busy:
                busy_hit.append(nname)
            selected.append(n)
        if missing:
            raise RuntimeError(f"Requested node(s) not found in Kubernetes cluster: {missing}")
        if not_ready:
            raise RuntimeError(f"Requested node(s) are not Ready: {not_ready}")
        if busy_hit:
            raise RuntimeError(
                f"Requested node(s) have active NPU workloads (set topology.only_free_nodes=false to bypass): {busy_hit}"
            )
    else:
        for name in sorted(by_name.keys()):
            n = by_name[name]
            lbls = n.get("metadata", {}).get("labels", {})
            if chip_label and chip_value and lbls.get(chip_label) != chip_value:
                continue
            if not _is_ready(n):
                continue
            if only_free and name in busy:
                continue
            hc_val = lbls.get(hc_label) or ""
            l2_val = lbls.get(l2_label) or lbls.get(l2_fallback) or ""
            l1_val = lbls.get(l1_label) or lbls.get(l1_fallback) or ""
            if filter_hc and hc_val != filter_hc:
                continue
            if filter_l2 and l2_val != filter_l2:
                continue
            if filter_cabs and l1_val not in filter_cabs:
                continue
            if not l1_val:
                continue
            selected.append(n)

    if not selected:
        raise RuntimeError("No eligible Ascend950DT nodes found matching node list / topology filters.")

    # Preserve input ordering within each cabinet when requested_nodes is given
    preserve_order = bool(requested_nodes)
    hierarchy: Dict[str, Dict[str, Dict[str, List[str]]]] = {}
    node_meta: Dict[str, Dict] = {}
    hc_domains: Dict[str, List[str]] = {}
    l2_domains: Dict[str, List[str]] = {}
    cabinets: Dict[str, List[str]] = {}

    for n in selected:
        name = n["metadata"]["name"]
        lbls = n.get("metadata", {}).get("labels", {})
        hc_id = lbls.get(hc_label) or "default-hc"
        l2_id = lbls.get(l2_label) or lbls.get(l2_fallback) or "default-l2"
        l1_id = lbls.get(l1_label) or lbls.get(l1_fallback) or "default-l1"
        node_meta[name] = {
            "node_name": name,
            "ip": _node_ip(n),
            "hypercluster": hc_id,
            "hyperinstance_group": l2_id,
            "hypernode": l1_id,
            "ready": _is_ready(n),
            "busy": name in busy,
        }
        hierarchy.setdefault(hc_id, {}).setdefault(l2_id, {}).setdefault(l1_id, []).append(name)

    # Apply max_cabinets across sorted (hc, l2, l1) cabinet slots when auto-discovering
    cab_order: List[Tuple[str, str, str]] = []
    for hc_id in sorted(hierarchy.keys()):
        for l2_id in sorted(hierarchy[hc_id].keys()):
            l1_keys = list(hierarchy[hc_id][l2_id].keys()) if preserve_order else sorted(hierarchy[hc_id][l2_id].keys())
            for l1_id in l1_keys:
                cab_order.append((hc_id, l2_id, l1_id))
    if not preserve_order and max_cabinets > 0:
        cab_order = cab_order[:max_cabinets]

    kept_cabs = set(cab_order)
    groups: List[GroupSpec] = []
    g_num = 0
    # Pair L1 cabinets 2-by-2 STRICTLY within each (hypercluster, hyperinstance-group) domain
    grouped_l2_cabs: Dict[Tuple[str, str], List[Tuple[str, List[str]]]] = {}
    for hc_id, l2_id, l1_id in cab_order:
        if (hc_id, l2_id, l1_id) not in kept_cabs:
            continue
        ns = list(hierarchy[hc_id][l2_id][l1_id])
        if not preserve_order:
            ns.sort()
        cabinets[l1_id] = ns
        hc_domains.setdefault(hc_id, []).extend(ns)
        l2_domains.setdefault(l2_id, []).extend(ns)
        grouped_l2_cabs.setdefault((hc_id, l2_id), []).append((l1_id, ns))

    for (hc_id, l2_id), l1_list in grouped_l2_cabs.items():
        idx = 0
        while idx < len(l1_list):
            cab_a, nodes_a = l1_list[idx]
            if idx + 1 < len(l1_list):
                cab_b, nodes_b = l1_list[idx + 1]
                groups.append(
                    GroupSpec(
                        group_id=f"group-{g_num:02d}",
                        cab_a_id=cab_a,
                        cab_a_nodes=nodes_a,
                        cab_b_id=cab_b,
                        cab_b_nodes=nodes_b,
                        group_idx=g_num,
                        hypercluster=hc_id,
                        hyperinstance_group=l2_id,
                    )
                )
                idx += 2
            else:
                groups.append(
                    GroupSpec(
                        group_id=f"group-{g_num:02d}",
                        cab_a_id=cab_a,
                        cab_a_nodes=nodes_a,
                        group_idx=g_num,
                        hypercluster=hc_id,
                        hyperinstance_group=l2_id,
                    )
                )
                idx += 1
            g_num += 1

    return {
        "groups": groups,
        "node_meta": node_meta,
        "hc_domains": hc_domains,
        "l2_domains": l2_domains,
        "cabinets": cabinets,
    }


def _fmt_nodes(group: GroupSpec, nodes: List[str]) -> str:
    return "、".join(group.node_display(n) for n in nodes)


def build_hccl_waves(group: GroupSpec, scales: List[int]) -> List[Tuple[str, bool, List[HcclCombo]]]:
    """
    Build disjoint parallel waves for HCCL inside a 2-cabinet (up to 16-node) group.
    Returns list of (wave_name, is_inter_cabinet, [HcclCombo, ...]).

    Rules for 2 cabinets (A: 0..7, B: 8..15):
      - 1 node:  16 combos (0..15)
      - 2 nodes: intra (0,1)(2,3)(4,5)(6,7)(8,9)(10,11)(12,13)(14,15)
                 inter (0,8)(1,9)...(7,15)
      - 4 nodes: intra (0..3)(4..7)(8..11)(12..15)
                 inter (0,1,8,9)(2,3,10,11)(4,5,12,13)(6,7,14,15)
      - 8 nodes: intra (0..7)(8..15)
                 inter (0..3,8..11)(4..7,12..15)
      - 16 nodes: inter (0..15)
    """
    a = group.cab_a_nodes
    b = group.cab_b_nodes
    waves: List[Tuple[str, bool, List[HcclCombo]]] = []

    for scale in sorted(set(int(s) for s in scales)):
        if scale == 1:
            combos = []
            for n in group.all_nodes:
                combos.append(
                    HcclCombo(
                        combo_id=f"{group.group_id}_1n_{group.node_label(n)}",
                        group_id=group.group_id,
                        scale=1,
                        wave_name="1node",
                        scope="single",
                        nodes=[n],
                        display_nodes=_fmt_nodes(group, [n]),
                    )
                )
            if combos:
                waves.append(("1node", False, combos))
        elif scale in (2, 4, 8):
            half = scale // 2
            intra_combos: List[HcclCombo] = []
            for cab_nodes in (a, b):
                for i in range(0, len(cab_nodes) - scale + 1, scale):
                    sub = cab_nodes[i : i + scale]
                    intra_combos.append(
                        HcclCombo(
                            combo_id=f"{group.group_id}_{scale}n_intra_{len(intra_combos)}",
                            group_id=group.group_id,
                            scale=scale,
                            wave_name=f"{scale}node_intra",
                            scope="intra",
                            nodes=sub,
                            display_nodes=_fmt_nodes(group, sub),
                        )
                    )
            if intra_combos:
                waves.append((f"{scale}node_intra", False, intra_combos))

            inter_combos: List[HcclCombo] = []
            min_len = min(len(a), len(b))
            for i in range(0, min_len - half + 1, half):
                sub = a[i : i + half] + b[i : i + half]
                inter_combos.append(
                    HcclCombo(
                        combo_id=f"{group.group_id}_{scale}n_inter_{len(inter_combos)}",
                        group_id=group.group_id,
                        scale=scale,
                        wave_name=f"{scale}node_inter",
                        scope="inter",
                        nodes=sub,
                        display_nodes=_fmt_nodes(group, sub),
                    )
                )
            if inter_combos:
                waves.append((f"{scale}node_inter", True, inter_combos))
        elif scale == 16:
            if len(group.all_nodes) >= 16:
                sub = group.all_nodes[:16]
                waves.append(
                    (
                        "16node",
                        True,
                        [
                            HcclCombo(
                                combo_id=f"{group.group_id}_16n_all",
                                group_id=group.group_id,
                                scale=16,
                                wave_name="16node",
                                scope="inter",
                                nodes=sub,
                                display_nodes=_fmt_nodes(group, sub),
                            )
                        ],
                    )
                )
    return waves


def build_extra_hccl_combos(
    all_nodes: List[str],
    extra_scales: List[int],
) -> List[HcclCombo]:
    """Build extra full-op HCCL combos (e.g. 24-node, 32-node) when cluster has enough nodes."""
    combos: List[HcclCombo] = []
    for scale in sorted(set(int(s) for s in (extra_scales or []))):
        if scale >= 2 and len(all_nodes) >= scale:
            sub = list(all_nodes[:scale])
            display_nodes = "、".join(f"节点{i}({ip})" for i, ip in enumerate(sub))
            combos.append(
                HcclCombo(
                    combo_id=f"extra_{scale}n_all",
                    group_id="cluster",
                    scale=scale,
                    wave_name=f"{scale}node",
                    scope="extra",
                    nodes=sub,
                    display_nodes=display_nodes,
                )
            )
    return combos


def build_cluster_hccl_combo(
    all_nodes: List[str],
    num_cabinets: int,
    force: bool = False,
    already_covered_scales: Optional[List[int]] = None,
) -> Optional[HcclCombo]:
    """Return full-cluster HCCL combo when total cabinets > 2 (or forced with >= 2 nodes)."""
    n = len(all_nodes)
    if not force and already_covered_scales and n in set(int(s) for s in already_covered_scales):
        return None
    if (num_cabinets > 2 or force) and n >= 2:
        display_nodes = (
            "、".join(f"节点{i}({ip})" for i, ip in enumerate(all_nodes))
            if n <= 32
            else f"全集群{n}节点({num_cabinets}柜: {all_nodes[0]}..{all_nodes[-1]})"
        )
        return HcclCombo(
            combo_id=f"cluster_{n}n_all",
            group_id="cluster",
            scale=n,
            wave_name=f"cluster_{n}node",
            scope="cluster",
            nodes=list(all_nodes),
            display_nodes=display_nodes,
        )
    return None


def build_hixl_waves(
    group: GroupSpec,
    subsets: List[str],
    directions: Optional[List[str]] = None,
    sync_modes: Optional[List[str]] = None,
    async_batch_nums: Optional[List[int]] = None,
) -> List[Tuple[str, bool, List[HixlCase]]]:
    """
    Build HIXL point-to-point bandwidth waves matching D:\\昇腾950DT 灵衢带宽测试 v3-1.xlsx:
      - 1node (单机双卡):       D2rD/rD2D cover all 8 NPUs (4 pairs/node: cabA cross-socket, cabB same-socket)
                                + 10 host patterns = 18 patterns x 4 modes = 72/node (1,152 per 2-cab group)
      - 2node_intra (同柜跨节点): D2rD/rD2D cover all 8 NPUs (8 pairs/node-pair: cabA same-NPU, cabB cross-socket)
                                + 10 host patterns = 26 patterns x 4 modes = 104/pair (832 per 2-cab group)
      - 2node_inter (跨柜跨节点): first half pairs same-NPU, second half pairs cross-socket
                                = 26 patterns x 4 modes = 104/pair (832 per 2-cab group)
      Total for 2-cabinet (16-node) group: 2,816 cases.
    """
    waves: List[Tuple[str, bool, List[HixlCase]]] = []
    a = group.cab_a_nodes
    b = group.cab_b_nodes
    dir_filter = set(directions) if directions else None
    s_modes = sync_modes if sync_modes is not None else ["sync", "async"]
    b_nums = [int(x) for x in (async_batch_nums if async_batch_nums is not None else [1, 2, 4])]

    mode_variants: List[Tuple[str, int, str]] = []
    if "sync" in s_modes:
        mode_variants.append(("sync", 1, "同步"))
    if "async" in s_modes:
        for bn in b_nums:
            mode_variants.append(("async", bn, f"异步({bn})"))
    if not mode_variants:
        return waves

    single_cross = _build_single_patterns(SINGLE_CROSS_NPU_PAIRS)
    single_same = _build_single_patterns(SINGLE_SAME_NPU_PAIRS)
    dual_same = _build_dual_patterns(DUAL_SAME_NPU_PAIRS)
    dual_cross = _build_dual_patterns(DUAL_CROSS_NPU_PAIRS)

    if "1node" in subsets and group.all_nodes:
        per_node_entries = [(n, single_cross) for n in a] + [(n, single_same) for n in b]
        max_pats = len(single_cross)
        for p_idx in range(max_pats):
            for smode, bnum, slabel in mode_variants:
                cases: List[HixlCase] = []
                for pair_idx, (n, pat_list) in enumerate(per_node_entries):
                    direction, c_ep, s_ep, i_dev, i_cpu, t_dev, t_cpu = pat_list[p_idx]
                    if dir_filter and direction not in dir_filter:
                        continue
                    init_mem, tgt_mem, op_type, meaning = HIXL_DIRECTION_META[direction]
                    cab_lbl = group.cab_node_display(n)
                    c_lbl = f"{cab_lbl}-{c_ep}"
                    s_lbl = f"{cab_lbl}-{s_ep}"
                    cases.append(
                        HixlCase(
                            case_id=f"{group.group_id}_hixl_1node_n{pair_idx:02d}_p{p_idx:02d}_{smode}{bnum}",
                            group_id=group.group_id,
                            subset="1node",
                            subclass="单机双卡",
                            wave_name=f"hixl_1node_p{p_idx:02d}_{smode}{bnum}",
                            scope="single",
                            pattern_idx=p_idx,
                            pair_idx=pair_idx,
                            direction=direction,
                            initiator_mem=init_mem,
                            target_mem=tgt_mem,
                            op=op_type,
                            meaning=meaning,
                            sync_mode=smode,
                            async_batch_num=bnum,
                            sync_label=slabel,
                            client_label=c_lbl,
                            server_label=s_lbl,
                            display_name=f"{c_lbl} -> {s_lbl}",
                            target_node=n,
                            target_dev=t_dev,
                            target_cpu=t_cpu,
                            init_node=n,
                            init_dev=i_dev,
                            init_cpu=i_cpu,
                        )
                    )
                if cases:
                    waves.append((f"hixl_1node_p{p_idx:02d}_{smode}{bnum}", False, cases))

    def _emit_dual_subset(
        subset_key: str,
        subclass_name: str,
        scope_name: str,
        is_inter: bool,
        pair_entries: List[Tuple[str, str, List[Tuple[str, str, str, int, int, int, int]]]],
    ) -> None:
        if not pair_entries:
            return
        max_pats = len(dual_same)
        for p_idx in range(max_pats):
            for smode, bnum, slabel in mode_variants:
                cases: List[HixlCase] = []
                for pair_idx, (n1, n2, pat_list) in enumerate(pair_entries):
                    direction, c_ep, s_ep, i_dev, i_cpu, t_dev, t_cpu = pat_list[p_idx]
                    if dir_filter and direction not in dir_filter:
                        continue
                    init_mem, tgt_mem, op_type, meaning = HIXL_DIRECTION_META[direction]
                    c_lbl = f"{group.cab_node_display(n1)}-{c_ep}"
                    s_lbl = f"{group.cab_node_display(n2)}-{s_ep}"
                    cases.append(
                        HixlCase(
                            case_id=f"{group.group_id}_hixl_{subset_key}_n{pair_idx:02d}_p{p_idx:02d}_{smode}{bnum}",
                            group_id=group.group_id,
                            subset=subset_key,
                            subclass=subclass_name,
                            wave_name=f"hixl_{subset_key}_p{p_idx:02d}_{smode}{bnum}",
                            scope=scope_name,
                            pattern_idx=p_idx,
                            pair_idx=pair_idx,
                            direction=direction,
                            initiator_mem=init_mem,
                            target_mem=tgt_mem,
                            op=op_type,
                            meaning=meaning,
                            sync_mode=smode,
                            async_batch_num=bnum,
                            sync_label=slabel,
                            client_label=c_lbl,
                            server_label=s_lbl,
                            display_name=f"{c_lbl} -> {s_lbl}",
                            target_node=n2,
                            target_dev=t_dev,
                            target_cpu=t_cpu,
                            init_node=n1,
                            init_dev=i_dev,
                            init_cpu=i_cpu,
                        )
                    )
                if cases:
                    waves.append((f"hixl_{subset_key}_p{p_idx:02d}_{smode}{bnum}", is_inter, cases))

    if "2node_intra" in subsets:
        intra_entries: List[Tuple[str, str, List[Tuple[str, str, str, int, int, int, int]]]] = []
        for i in range(0, len(a) - 1, 2):
            intra_entries.append((a[i], a[i + 1], dual_same))
        for i in range(0, len(b) - 1, 2):
            intra_entries.append((b[i], b[i + 1], dual_cross))
        _emit_dual_subset("2node_intra", "同柜跨节点", "intra", False, intra_entries)

    if "2node_inter" in subsets:
        inter_pairs = [(a[i], b[i]) for i in range(min(len(a), len(b)))]
        half = (len(inter_pairs) + 1) // 2
        inter_entries = [
            (n1, n2, dual_same if idx < half else dual_cross)
            for idx, (n1, n2) in enumerate(inter_pairs)
        ]
        _emit_dual_subset("2node_inter", "跨柜跨节点", "inter", True, inter_entries)

    return waves


def build_bus_cases(group: GroupSpec) -> List[BusCase]:
    """Build Sheet1 bus bandwidth cases (D2H, H2D, single/dual-node D2D)."""
    cases: List[BusCase] = []
    if not group.all_nodes:
        return cases
    n0 = group.all_nodes[0]
    cases.extend(
        [
            BusCase(
                case_id=f"{group.group_id}_bus_d2h_1npu",
                group_id=group.group_id,
                category="灵衢总线带宽",
                op="D2H",
                scene="单机1个NPU",
                node_a=n0,
                node_b=n0,
                pairs=[(0, 0)],
                remark="同一个NPU节点内选1个NPU，NPU0-->CPU",
            ),
            BusCase(
                case_id=f"{group.group_id}_bus_h2d_1npu",
                group_id=group.group_id,
                category="灵衢总线带宽",
                op="H2D",
                scene="单机1个NPU",
                node_a=n0,
                node_b=n0,
                pairs=[(0, 0)],
                remark="同一个NPU节点内选1个NPU，CPU-->NPU0",
            ),
            BusCase(
                case_id=f"{group.group_id}_bus_d2d_1n_2npu",
                group_id=group.group_id,
                category="灵衢总线带宽",
                op="D2D",
                scene="单机2个NPU",
                node_a=n0,
                node_b=n0,
                pairs=[(0, 1)],
                remark="同一个NPU节点内选2个NPU，NPU0-->NPU1互打",
            ),
            BusCase(
                case_id=f"{group.group_id}_bus_d2d_1n_4npu",
                group_id=group.group_id,
                category="灵衢总线带宽",
                op="D2D",
                scene="单机4个NPU",
                node_a=n0,
                node_b=n0,
                pairs=[(0, 1), (2, 3)],
                remark="同一个NPU节点内选4个NPU，NPU0-->NPU1互打、NPU2-->NPU3互打",
            ),
            BusCase(
                case_id=f"{group.group_id}_bus_d2d_1n_8npu",
                group_id=group.group_id,
                category="灵衢总线带宽",
                op="D2D",
                scene="单机8个NPU",
                node_a=n0,
                node_b=n0,
                pairs=[(0, 1), (2, 3), (4, 5), (6, 7)],
                remark="同一个NPU节点内选8个NPU，0<->1,2<->3,4<->5,6<->7互打",
            ),
        ]
    )

    if len(group.cab_a_nodes) >= 2:
        na, nb = group.cab_a_nodes[0], group.cab_a_nodes[1]
        cases.extend(
            [
                BusCase(
                    case_id=f"{group.group_id}_bus_d2d_2n_2npu",
                    group_id=group.group_id,
                    category="灵衢总线带宽",
                    op="D2D",
                    scene="双机2个NPU",
                    node_a=na,
                    node_b=nb,
                    pairs=[(0, 0)],
                    remark="同柜选2个节点，每节点选1个NPU，节点0 NPU0-->节点1 NPU0互打",
                ),
                BusCase(
                    case_id=f"{group.group_id}_bus_d2d_2n_4npu",
                    group_id=group.group_id,
                    category="灵衢总线带宽",
                    op="D2D",
                    scene="双机4个NPU",
                    node_a=na,
                    node_b=nb,
                    pairs=[(i, i) for i in range(4)],
                    remark="同柜选2个节点，每节点选4个NPU，NPU0~3对偶互打",
                ),
                BusCase(
                    case_id=f"{group.group_id}_bus_d2d_2n_8npu",
                    group_id=group.group_id,
                    category="灵衢总线带宽",
                    op="D2D",
                    scene="双机8个NPU",
                    node_a=na,
                    node_b=nb,
                    pairs=[(i, i) for i in range(8)],
                    remark="同柜选2个节点，每节点选8个NPU，NPU0~7对偶互打",
                ),
            ]
        )
    return cases
