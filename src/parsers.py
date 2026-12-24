#!/usr/bin/env python3
"""Output parsers for hccl_test, hixl_comm_bench, and ascend-dmi."""
import json
import re
from typing import Any, Dict, List, Optional

_HCCL_ROW_RE = re.compile(
    r"^\s*(\d+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*([a-zA-Z0-9_\-]+)\s*$"
)

_HIXL_SUMMARY_RE = re.compile(
    r"\[RESULT\]\s+throughput summary[^:]*:\s*(.+)$", re.MULTILINE
)
_HIXL_PAIR_RE = re.compile(r"([0-9]+)\s*([KMGT])(?:i?B)?\s*=\s*([0-9.]+)\s*GB/s", re.IGNORECASE)

_HIXL_UNIT_MAP = {
    "16384": "16K",
    "131072": "128K",
    "524288": "512K",
    "1048576": "1M",
    "4194304": "4M",
    "16777216": "16M",
    "67108864": "64M",
    "1073741824": "1G",
}


def parse_size_bytes(size_str: str) -> int:
    s = str(size_str).strip().upper()
    mult = 1
    if s.endswith("K") or s.endswith("KB"):
        mult = 1024
        s = re.sub(r"KB?$", "", s)
    elif s.endswith("M") or s.endswith("MB"):
        mult = 1024 ** 2
        s = re.sub(r"MB?$", "", s)
    elif s.endswith("G") or s.endswith("GB"):
        mult = 1024 ** 3
        s = re.sub(r"GB?$", "", s)
    elif s.endswith("T") or s.endswith("TB"):
        mult = 1024 ** 4
        s = re.sub(r"TB?$", "", s)
    elif s.endswith("B"):
        s = s[:-1]
    return int(float(s) * mult)


def format_size_label(num_bytes: int) -> str:
    key = str(num_bytes)
    if key in _HIXL_UNIT_MAP:
        return _HIXL_UNIT_MAP[key]
    for unit, div in (("T", 1024 ** 4), ("G", 1024 ** 3), ("M", 1024 ** 2), ("K", 1024)):
        if num_bytes >= div and num_bytes % div == 0:
            return f"{num_bytes // div}{unit}"
    return f"{num_bytes}B"


def parse_hccl_output(stdout: str, target_size_str: str = "8G") -> Dict[str, Any]:
    """Parse hccl_test stdout table and pick row closest to target_size_str (or last row)."""
    rows: List[Dict[str, Any]] = []
    for line in stdout.splitlines():
        m = _HCCL_ROW_RE.match(line)
        if m:
            rows.append(
                {
                    "bytes": int(m.group(1)),
                    "avg_time_us": float(m.group(2)),
                    "alg_bandwidth_gbps": float(m.group(3)),
                    "check_result": m.group(4),
                }
            )
    if not rows:
        return {
            "ok": False,
            "bytes": None,
            "avg_time_us": None,
            "alg_bandwidth_gbps": None,
            "check_result": "NO_DATA",
            "all_rows": [],
        }

    target_bytes = parse_size_bytes(target_size_str)
    # Pick exact match if present, else closest row to target_bytes
    chosen = min(rows, key=lambda r: abs(r["bytes"] - target_bytes))
    return {
        "ok": True,
        "bytes": chosen["bytes"],
        "avg_time_us": chosen["avg_time_us"],
        "alg_bandwidth_gbps": chosen["alg_bandwidth_gbps"],
        "check_result": chosen["check_result"],
        "all_rows": rows,
    }


def parse_hixl_output(stdout: str, csv_text: str = "") -> Dict[str, float]:
    """
    Parse hixl_comm_bench output into {block_size_label: bandwidth_gbps}.
    Prefers stdout '[RESULT] throughput summary' and supplements/falls back to CSV.
    """
    results: Dict[str, float] = {}

    if csv_text.strip():
        lines = [ln.strip() for ln in csv_text.splitlines() if ln.strip()]
        if len(lines) >= 2:
            headers = [h.strip() for h in lines[0].split(",")]
            try:
                bs_idx = headers.index("block_size")
                bw_idx = headers.index("bandwidth_gbps")
            except ValueError:
                bs_idx, bw_idx = -1, -1
            if bs_idx >= 0 and bw_idx >= 0:
                buckets: Dict[str, List[float]] = {}
                for ln in lines[1:]:
                    parts = [p.strip() for p in ln.split(",")]
                    if len(parts) <= max(bs_idx, bw_idx):
                        continue
                    try:
                        bs_val = int(float(parts[bs_idx]))
                        bw_val = float(parts[bw_idx])
                    except ValueError:
                        continue
                    label = format_size_label(bs_val).upper()
                    buckets.setdefault(label, []).append(bw_val)
                for lbl, vals in buckets.items():
                    results[lbl] = round(sum(vals) / len(vals), 3)

    for m in _HIXL_SUMMARY_RE.finditer(stdout):
        summary_str = m.group(1)
        for pm in _HIXL_PAIR_RE.finditer(summary_str):
            label = f"{pm.group(1)}{pm.group(2).upper()}"
            results[label] = round(float(pm.group(3)), 3)

    return results


def parse_ascend_dmi_bandwidth(stdout: str, default_direction: Optional[str] = None) -> Dict[str, Optional[float]]:
    """Extract H2D and D2H bandwidth (GB/s) for device 0 from ascend-dmi JSON/text output."""
    out: Dict[str, Optional[float]] = {"H2D": None, "D2H": None}
    start = stdout.find("{")
    end = stdout.rfind("}")
    if start < 0 or end <= start:
        return out
    try:
        data = json.loads(stdout[start : end + 1])
    except json.JSONDecodeError:
        return out

    numeric_bws: List[float] = []

    def _to_float(v: Any) -> Optional[float]:
        if isinstance(v, (int, float)):
            return float(v)
        if isinstance(v, str):
            nm = re.search(r"([0-9]+(?:\.[0-9]+)?)", v)
            if nm:
                return float(nm.group(1))
        return None

    def _walk(obj: Any) -> None:
        if isinstance(obj, dict):
            item_name = str(obj.get("item_name") or obj.get("name") or obj.get("direction") or obj.get("type") or "").upper()
            for bk in ("bandwidth", "band_width", "max_bandwidth", "avg_bandwidth", "speed", "value", "result"):
                if bk in obj:
                    fv = _to_float(obj[bk])
                    if fv is not None:
                        if "H2D" in item_name and out["H2D"] is None:
                            out["H2D"] = round(fv, 3)
                        elif "D2H" in item_name and out["D2H"] is None:
                            out["D2H"] = round(fv, 3)
                        elif bk in ("bandwidth", "band_width", "max_bandwidth", "avg_bandwidth"):
                            numeric_bws.append(fv)
            for k, v in obj.items():
                ku = str(k).upper()
                if "H2D" in ku or "D2H" in ku:
                    fv = _to_float(v)
                    target = "H2D" if "H2D" in ku else "D2H"
                    if fv is not None and out[target] is None:
                        out[target] = round(fv, 3)
                else:
                    _walk(v)
        elif isinstance(obj, list):
            for el in obj:
                _walk(el)

    _walk(data)
    if default_direction in ("H2D", "D2H") and out[default_direction] is None and numeric_bws:
        out[default_direction] = round(max(numeric_bws), 3)
    return out


_CPU_SPEC_RE = re.compile(r"^[0-9][0-9,\-]*$")
_NPU_TOPO_ROW_RE = re.compile(r"^NPU(\d+)\s+", re.IGNORECASE)
_NUMA_HW_RE = re.compile(r"^node\s+(\d+)\s+cpus:\s*(.*)$", re.IGNORECASE)
_SYS_NODE_RE = re.compile(r"^node(\d+)\s*:\s*(.*)$", re.IGNORECASE)


def expand_cpu_list(spec: str) -> set:
    """Expand CPU list strings like '144-191', '0-23,48-71', or '0 1 2' into a set of ints."""
    cpus = set()
    s = str(spec or "").strip()
    if not s or s.upper() == "NA":
        return cpus
    for tok in re.split(r"[\s,]+", s):
        if not tok:
            continue
        if "-" in tok:
            parts = tok.split("-", 1)
            try:
                lo, hi = int(parts[0]), int(parts[1])
            except ValueError:
                continue
            if lo <= hi:
                cpus.update(range(lo, hi + 1))
        else:
            try:
                cpus.add(int(tok))
            except ValueError:
                continue
    return cpus


def parse_npu_topo_affinity(topo_text: str, numa_text: str = "") -> Dict[str, Dict[str, str]]:
    """
    Parse `npu-smi info -t topo` and optional `numactl --hardware` (or sysfs `nodeN:cpulist`)
    into {dev_id_str: {"cpu_affinity": "144-191", "numa_nodes": "3"}}.
    """
    numa_map: Dict[int, set] = {}
    for raw_line in (numa_text or "").splitlines():
        line = raw_line.strip()
        m = _NUMA_HW_RE.match(line) or _SYS_NODE_RE.match(line)
        if not m:
            continue
        nid = int(m.group(1))
        ncpus = expand_cpu_list(m.group(2))
        if ncpus:
            numa_map[nid] = ncpus

    result: Dict[str, Dict[str, str]] = {}
    for raw_line in (topo_text or "").splitlines():
        line = raw_line.strip()
        m = _NPU_TOPO_ROW_RE.match(line)
        if not m:
            continue
        dev_id = str(int(m.group(1)))
        tokens = line.split()
        if len(tokens) < 2:
            continue
        cpu_aff = tokens[-1].strip()
        if not _CPU_SPEC_RE.match(cpu_aff):
            continue
        aff_cpus = expand_cpu_list(cpu_aff)
        if not aff_cpus:
            continue
        matched_numa = [str(nid) for nid in sorted(numa_map.keys()) if aff_cpus & numa_map[nid]]
        result[dev_id] = {
            "cpu_affinity": cpu_aff,
            "numa_nodes": ",".join(matched_numa),
        }
    return result


def parse_nodes_text(text: str) -> List[str]:
    """Parse a 1-column node IP/name list (supports '#' comments, commas, whitespace)."""
    seen = set()
    out: List[str] = []
    for raw_line in (text or "").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        for tok in re.split(r"[\s,;]+", line):
            t = tok.strip()
            if t and t not in seen:
                seen.add(t)
                out.append(t)
    return out


def load_nodes_file(path: str) -> List[str]:
    """Load and deduplicate node IPs/names from a text file."""
    with open(path, "r", encoding="utf-8") as f:
        return parse_nodes_text(f.read())
