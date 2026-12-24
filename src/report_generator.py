#!/usr/bin/env python3
"""Generate Excel (.xlsx matching 昇腾950DT 灵衢带宽测试 v3-1.xlsx), CSV, Markdown, and JSON reports."""
import csv
import json
import os
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from parsers import format_size_label

HCCL_OPS = ["alltoall", "all_gather", "all_reduce", "broadcast", "reduce_scatter", "alltoallv", "sendrecv"]
HIXL_DIRECTIONS = ["D2rD", "rD2D", "D2rH", "rH2D", "H2rH", "rH2H", "H2rD", "rD2H"]
HIXL_BLOCK_SIZES = ["16K", "128K", "512K", "1M", "4M", "16M", "64M", "1G"]

_HDR_FILL = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
_SUB_FILL = PatternFill(start_color="EDF2F8", end_color="EDF2F8", fill_type="solid")
_SUB2_FILL = PatternFill(start_color="F7F9FC", end_color="F7F9FC", fill_type="solid")
_TOT_FILL = PatternFill(start_color="F2F2F2", end_color="F2F2F2", fill_type="solid")
_OK_FILL = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")
_ERR_FILL = PatternFill(start_color="FCE4D6", end_color="FCE4D6", fill_type="solid")
_THIN = Side(border_style="thin", color="808080")
_BORDER = Border(left=_THIN, right=_THIN, top=_THIN, bottom=_THIN)
_BOLD = Font(bold=True)
_CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)
_LEFT = Alignment(horizontal="left", vertical="center", wrap_text=True)

_SUBCLASS_BY_SUBSET = {
    "1node": "单机双卡",
    "2node_intra": "同柜跨节点",
    "2node_inter": "跨柜跨节点",
}
_SUBSET_ORDER = {"1node": 0, "2node_intra": 1, "2node_inter": 2}
_SYNC_ORDER = {"同步": 0, "异步(1)": 1, "异步(2)": 2, "异步(4)": 3}
_SCOPE_ORDER = {"single": 0, "intra": 1, "inter": 2, "extra": 3, "cluster": 4}


def _style_cell(cell, font=None, fill=None, alignment=_CENTER):
    cell.border = _BORDER
    cell.alignment = alignment
    if font:
        cell.font = font
    if fill:
        cell.fill = fill


def _node_nums_key(text: str) -> Tuple[int, ...]:
    node_nums = [int(x) for x in re.findall(r"节点(\d+)", text or "")]
    if node_nums:
        return tuple(node_nums)
    nums = [int(x) for x in re.findall(r"\d+", text or "")]
    return tuple(nums) if nums else (999999,)


def _build_node_mapping_rows(meta: Dict[str, Any]) -> List[Tuple[str, str, str, str, str, str, str, str]]:
    """Build (group_id, hypercluster, l2_group, l1_cab, logic_label, cab_node_label, node_ip, hostname) rows."""
    workers = meta.get("workers") or {}
    topo_map = meta.get("node_topology") or {}
    rows: List[Tuple[str, str, str, str, str, str, str, str]] = []
    for g_idx, g in enumerate(meta.get("groups") or []):
        gid = g.get("group_id", f"group-{g_idx:02d}")
        g_hc = g.get("hypercluster") or ""
        g_l2 = g.get("hyperinstance_group") or ""
        cab_a = g.get("cab_a", "")
        cab_b = g.get("cab_b", "")
        all_nodes = list(g.get("nodes") or [])
        cab_a_nodes = list(g.get("cab_a_nodes") or [])
        cab_b_nodes = list(g.get("cab_b_nodes") or [])
        if not cab_a_nodes and not cab_b_nodes and all_nodes:
            if cab_b:
                mid = (len(all_nodes) + 1) // 2
                cab_a_nodes = all_nodes[:mid]
                cab_b_nodes = all_nodes[mid:]
            else:
                cab_a_nodes = list(all_nodes)
        logic_idx = 0
        for cab_offset, cab_name, c_nodes in ((0, cab_a, cab_a_nodes), (1, cab_b, cab_b_nodes)):
            for c_i, node_key in enumerate(c_nodes):
                w = workers.get(node_key) or {}
                tm = topo_map.get(node_key) or {}
                hc_val = tm.get("hypercluster") or g_hc or "-"
                l2_val = tm.get("hyperinstance_group") or g_l2 or "-"
                ip_val = tm.get("ip") or w.get("ip") or node_key
                rows.append((
                    gid,
                    hc_val,
                    l2_val,
                    cab_name or "-",
                    f"节点{logic_idx}",
                    f"柜{g_idx * 2 + cab_offset}-节点{c_i}",
                    ip_val,
                    str(w.get("hostname", "")),
                ))
                logic_idx += 1
    return rows


def _merge_vertical_same(ws, col: int, start_row: int, end_row: int, keys: List[Any]) -> None:
    if end_row < start_row or not keys:
        return
    run_start = 0
    for i in range(1, len(keys) + 1):
        if i == len(keys) or keys[i] != keys[run_start]:
            r1 = start_row + run_start
            r2 = start_row + i - 1
            if r2 > r1:
                ws.merge_cells(start_row=r1, start_column=col, end_row=r2, end_column=col)
            run_start = i


def _fmt_bw(val: Any) -> Any:
    if val is None:
        return ""
    fv = float(val)
    return round(fv, 4 if abs(fv) < 1.0 else 2)


def _fmt_lat(val: Any) -> Any:
    if val is None:
        return ""
    return round(float(val), 2)


def _build_hccl_combo_cmd(cell_map: Dict[tuple, Dict[str, Any]], ops: List[str]) -> str:
    parts: List[str] = []
    for mode_key, mode_lbl in (("high_bw", "高带宽"), ("low_lat", "低时延")):
        mode_recs = [(op, cell_map[(mode_key, op)]) for op in ops if (mode_key, op) in cell_map and cell_map[(mode_key, op)].get("command")]
        if not mode_recs:
            continue
        if len(mode_recs) == 1:
            parts.append(f"[{mode_lbl}] {mode_recs[0][1]['command']}")
        else:
            op0, rec0 = mode_recs[0]
            bin0 = op0 if op0.endswith("_test") else f"{op0}_test"
            cmd_tmpl = str(rec0["command"]).replace(f"/bin/{bin0} ", "/bin/{op}_test ")
            parts.append(f"[{mode_lbl}] {cmd_tmpl}")
    return "\n".join(parts)


def generate_reports(
    output_dir: str,
    meta: Dict[str, Any],
    hccl_results: List[Dict[str, Any]],
    cluster_hccl_results: List[Dict[str, Any]],
    hixl_results: List[Dict[str, Any]],
    bus_results: List[Dict[str, Any]],
    hccl_ops: List[str] = None,
    hixl_block_sizes: List[str] = None,
    hixl_directions: List[str] = None,
    timing_records: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, str]:
    os.makedirs(output_dir, exist_ok=True)
    ops = hccl_ops or HCCL_OPS
    bs_list = [b.upper() for b in (hixl_block_sizes or HIXL_BLOCK_SIZES)]
    dirs = hixl_directions or HIXL_DIRECTIONS

    wb = openpyxl.Workbook()

    # ---------- Sheet 1: HCCL (v3-1: 3-row header, dual BW+Latency cols per op, plus 执行命令 col) ----------
    ws_hccl = wb.active
    ws_hccl.title = "HCCL"
    combined_hccl = list(hccl_results) + list(cluster_hccl_results)
    group_ids_non_cluster = {r.get("group_id", "") for r in hccl_results if not str(r.get("group_id", "")).startswith("cluster")}
    multi_group = len(group_ids_non_cluster) > 1

    size_lbl = meta.get("hccl_size_label", "1K~8GiB")
    hb_sz = meta.get("hccl_high_bw_record_size", "8G")
    ll_sz = meta.get("hccl_low_lat_record_size", "1K")
    base_col = 4 if multi_group else 3

    if multi_group:
        for ci, lbl in ((1, "分组"), (2, "用例集"), (3, "节点组合")):
            ws_hccl.cell(row=1, column=ci, value=lbl)
            ws_hccl.merge_cells(start_row=1, start_column=ci, end_row=3, end_column=ci)
    else:
        for ci, lbl in ((1, "用例集"), (2, "节点组合")):
            ws_hccl.cell(row=1, column=ci, value=lbl)
            ws_hccl.merge_cells(start_row=1, start_column=ci, end_row=3, end_column=ci)

    span = len(ops) * 2
    ll_start = base_col + span
    cmd_col = ll_start + span

    ws_hccl.cell(row=1, column=base_col, value=f"高带宽模式\n（{size_lbl}数据量，取{hb_sz}）")
    ws_hccl.merge_cells(start_row=1, start_column=base_col, end_row=1, end_column=base_col + span - 1)
    ws_hccl.cell(row=1, column=ll_start, value=f"低延时模式\n（{size_lbl}数据量，取{ll_sz}）")
    ws_hccl.merge_cells(start_row=1, start_column=ll_start, end_row=1, end_column=ll_start + span - 1)

    for idx, op in enumerate(ops):
        for m_start in (base_col, ll_start):
            c_bw = m_start + idx * 2
            c_lat = c_bw + 1
            ws_hccl.cell(row=2, column=c_bw, value=op)
            ws_hccl.merge_cells(start_row=2, start_column=c_bw, end_row=2, end_column=c_lat)
            ws_hccl.cell(row=3, column=c_bw, value="带宽(GB/s)")
            ws_hccl.cell(row=3, column=c_lat, value="时延(us)")

    ws_hccl.cell(row=1, column=cmd_col, value="执行命令")
    ws_hccl.merge_cells(start_row=1, start_column=cmd_col, end_row=3, end_column=cmd_col)

    for r_i in (1, 2, 3):
        fill = _HDR_FILL if r_i == 1 else (_SUB_FILL if r_i == 2 else _SUB2_FILL)
        for c_i in range(1, cmd_col + 1):
            _style_cell(ws_hccl.cell(row=r_i, column=c_i), font=_BOLD, fill=fill)
    ws_hccl.row_dimensions[1].height = 34
    ws_hccl.row_dimensions[2].height = 20
    ws_hccl.row_dimensions[3].height = 20

    hccl_rows: Dict[tuple, Dict[tuple, Dict[str, Any]]] = {}
    for r in combined_hccl:
        rk = (r.get("group_id", ""), int(r.get("scale", 1)), r.get("scope", ""), r.get("display_nodes", ""))
        hccl_rows.setdefault(rk, {})[(r["mode"], r["op"])] = r

    def _hccl_sort_key(rk):
        gid, scale, scope, dnodes = rk
        is_cluster = 1 if str(gid).startswith("cluster") else 0
        return (is_cluster, gid, scale, _SCOPE_ORDER.get(scope, 9), _node_nums_key(dnodes))

    sorted_hccl_keys = sorted(hccl_rows.keys(), key=_hccl_sort_key)
    cur_row = 4
    case_set_merge_keys: List[Tuple[str, int]] = []
    group_merge_keys: List[str] = []

    for rk in sorted_hccl_keys:
        gid, scale, scope, dnodes = rk
        case_set_name = f"每次选{scale}个节点"
        case_set_merge_keys.append((gid, scale))
        group_merge_keys.append(gid)
        if multi_group:
            ws_hccl.cell(row=cur_row, column=1, value=gid)
            ws_hccl.cell(row=cur_row, column=2, value=case_set_name)
            ws_hccl.cell(row=cur_row, column=3, value=dnodes)
            for ci in range(1, 4):
                _style_cell(ws_hccl.cell(row=cur_row, column=ci), alignment=_LEFT if ci == 3 else _CENTER)
        else:
            ws_hccl.cell(row=cur_row, column=1, value=case_set_name)
            ws_hccl.cell(row=cur_row, column=2, value=dnodes)
            _style_cell(ws_hccl.cell(row=cur_row, column=1))
            _style_cell(ws_hccl.cell(row=cur_row, column=2), alignment=_LEFT)

        cell_map = hccl_rows[rk]
        for m_name, m_start in (("high_bw", base_col), ("low_lat", ll_start)):
            for o_idx, op in enumerate(ops):
                rec = cell_map.get((m_name, op))
                c_bw = ws_hccl.cell(row=cur_row, column=m_start + o_idx * 2)
                c_lat = ws_hccl.cell(row=cur_row, column=m_start + o_idx * 2 + 1)
                if not rec:
                    c_bw.value = ""
                    c_lat.value = ""
                    _style_cell(c_bw)
                    _style_cell(c_lat)
                elif rec.get("status") == "PASS" and rec.get("alg_bandwidth_gbps") is not None:
                    c_bw.value = _fmt_bw(rec.get("alg_bandwidth_gbps"))
                    c_lat.value = _fmt_lat(rec.get("avg_time_us"))
                    _style_cell(c_bw, fill=_OK_FILL)
                    _style_cell(c_lat, fill=_OK_FILL)
                else:
                    st = rec.get("status", "FAIL")
                    c_bw.value = st
                    c_lat.value = st
                    _style_cell(c_bw, fill=_ERR_FILL)
                    _style_cell(c_lat, fill=_ERR_FILL)

        cmd_cell = ws_hccl.cell(row=cur_row, column=cmd_col, value=_build_hccl_combo_cmd(cell_map, ops))
        _style_cell(cmd_cell, alignment=_LEFT)
        cur_row += 1

    if sorted_hccl_keys:
        if multi_group:
            _merge_vertical_same(ws_hccl, 1, 4, cur_row - 1, group_merge_keys)
            _merge_vertical_same(ws_hccl, 2, 4, cur_row - 1, case_set_merge_keys)
            ws_hccl.column_dimensions["A"].width = 14
            ws_hccl.column_dimensions["B"].width = 18
            ws_hccl.column_dimensions["C"].width = 48
        else:
            _merge_vertical_same(ws_hccl, 1, 4, cur_row - 1, case_set_merge_keys)
            ws_hccl.column_dimensions["A"].width = 18
            ws_hccl.column_dimensions["B"].width = 48
    else:
        ws_hccl.column_dimensions["A"].width = 18
        ws_hccl.column_dimensions["B"].width = 48
    for c_i in range(base_col, cmd_col):
        ws_hccl.column_dimensions[get_column_letter(c_i)].width = 11.5
    ws_hccl.column_dimensions[get_column_letter(cmd_col)].width = 64

    # ---------- Sheet 2: HIXL (v3-1: A-L meta + M-T 16K..1G + U 状态 + V 执行命令) ----------
    ws_hixl = wb.create_sheet(title="HIXL")
    hixl_headers = [
        "子类",
        "direction方向",
        "transport传输路径",
        "Initiator 本地",
        "Target 远端",
        "操作",
        "同步/异步（1,2,4）",
        "含义",
        "client",
        "server",
        "block_sizes块列表",
        "transfer_size（每个 block-size 档位的总传输量）",
    ] + bs_list + ["状态", "执行命令"]

    for c_i, h in enumerate(hixl_headers, start=1):
        _style_cell(ws_hixl.cell(row=1, column=c_i, value=h), font=_BOLD, fill=_HDR_FILL)
    ws_hixl.row_dimensions[1].height = 36

    def _hixl_sort_key(hr: Dict[str, Any]):
        subset = hr.get("subset", "")
        slabel = hr.get("sync_label", "同步")
        return (
            _SUBSET_ORDER.get(subset, 9),
            hr.get("group_id", ""),
            int(hr.get("pair_idx", 0)),
            int(hr.get("pattern_idx", 0)),
            _SYNC_ORDER.get(slabel, 9),
            hr.get("direction", ""),
            hr.get("client_label", hr.get("display_name", "")),
        )

    sorted_hixl = sorted(hixl_results, key=_hixl_sort_key)
    cur_row = 2
    subclass_merge_keys: List[str] = []
    for hr in sorted_hixl:
        subclass = hr.get("subclass") or _SUBCLASS_BY_SUBSET.get(hr.get("subset", ""), hr.get("subset", ""))
        subclass_merge_keys.append(subclass)
        bws = hr.get("bandwidths", {})
        status = hr.get("status", "FAIL")
        meta_vals = [
            subclass,
            hr.get("direction", ""),
            hr.get("transport", "ub"),
            hr.get("initiator_mem", ""),
            hr.get("target_mem", ""),
            hr.get("op", ""),
            hr.get("sync_label", "同步"),
            hr.get("meaning", ""),
            hr.get("client_label", hr.get("display_name", "")),
            hr.get("server_label", ""),
            hr.get("block_sizes_desc", ",".join(bs_list)),
            hr.get("transfer_size_desc", "1GiB"),
        ]
        for ci, v in enumerate(meta_vals, start=1):
            _style_cell(ws_hixl.cell(row=cur_row, column=ci, value=v), alignment=_LEFT if ci in (8, 9, 10, 11) else _CENTER)

        c_ptr = len(meta_vals) + 1
        for bs in bs_list:
            val = bws.get(bs)
            cell = ws_hixl.cell(row=cur_row, column=c_ptr)
            if status == "PASS" and val is not None:
                cell.value = val
                _style_cell(cell, fill=_OK_FILL)
            elif val is not None:
                cell.value = val
                _style_cell(cell, fill=_ERR_FILL)
            else:
                cell.value = ""
                _style_cell(cell, fill=_ERR_FILL if status != "PASS" else None)
            c_ptr += 1

        st_cell = ws_hixl.cell(row=cur_row, column=c_ptr, value=status)
        _style_cell(st_cell, fill=_OK_FILL if status == "PASS" else _ERR_FILL)
        cmd_cell = ws_hixl.cell(row=cur_row, column=c_ptr + 1, value=hr.get("command", ""))
        _style_cell(cmd_cell, alignment=_LEFT)
        cur_row += 1

    if sorted_hixl:
        _merge_vertical_same(ws_hixl, 1, 2, cur_row - 1, subclass_merge_keys)

    hixl_widths = [14, 14, 15, 13, 12, 8, 16, 24, 34, 34, 26, 24] + [10] * len(bs_list) + [10, 68]
    for ci, w in enumerate(hixl_widths, start=1):
        ws_hixl.column_dimensions[get_column_letter(ci)].width = w

    # ---------- Sheet 3: 耗时 ----------
    ws_time = wb.create_sheet(title="耗时")
    time_headers = ["测试类型", "测试用例", "实测耗时(分钟)", "用例统计(PASS/TOTAL)"]
    for ci, h in enumerate(time_headers, start=1):
        _style_cell(ws_time.cell(row=1, column=ci, value=h), font=_BOLD, fill=_HDR_FILL)

    eff_timings: List[Dict[str, Any]] = list(timing_records) if timing_records else []
    if not eff_timings:
        derived_stats: Dict[Tuple[str, str], List[int]] = defaultdict(lambda: [0, 0])
        for r in combined_hccl:
            k = ("HCCL", f"每次选{int(r.get('scale', 0))}个节点")
            derived_stats[k][1] += 1
            if r.get("status") == "PASS":
                derived_stats[k][0] += 1
        for hr in hixl_results:
            sc = hr.get("subclass") or _SUBCLASS_BY_SUBSET.get(hr.get("subset", ""), hr.get("subset", ""))
            k = ("HIXL", sc)
            derived_stats[k][1] += 1
            if hr.get("status") == "PASS":
                derived_stats[k][0] += 1
        for br in bus_results:
            k = ("Bus", "灵衢总线带宽")
            derived_stats[k][1] += 1
            if br.get("status") == "PASS":
                derived_stats[k][0] += 1
        for (tt, cn), (pc, tc) in derived_stats.items():
            eff_timings.append(
                {"test_type": tt, "case_name": cn, "elapsed_minutes": 0.0, "passed": pc, "total": tc}
            )

    t_row = 2
    total_pass = 0
    total_cnt = 0
    for tr in eff_timings:
        pc = int(tr.get("passed", 0))
        tc = int(tr.get("total", 0))
        total_pass += pc
        total_cnt += tc
        ws_time.cell(row=t_row, column=1, value=tr.get("test_type", ""))
        ws_time.cell(row=t_row, column=2, value=tr.get("case_name", ""))
        ws_time.cell(row=t_row, column=3, value=round(float(tr.get("elapsed_minutes", 0.0)), 2))
        ws_time.cell(row=t_row, column=4, value=f"{pc}/{tc}")
        for ci in range(1, 5):
            _style_cell(ws_time.cell(row=t_row, column=ci), alignment=_LEFT if ci == 2 else _CENTER)
        t_row += 1

    last_data_row = t_row - 1
    ws_time.cell(row=t_row, column=1, value="总计")
    ws_time.cell(row=t_row, column=2, value="")
    ws_time.cell(row=t_row, column=3, value=f"=SUM(C2:C{last_data_row})" if last_data_row >= 2 else 0)
    ws_time.cell(row=t_row, column=4, value=f"{total_pass}/{total_cnt}")
    for ci in range(1, 5):
        _style_cell(ws_time.cell(row=t_row, column=ci), font=_BOLD, fill=_TOT_FILL)
    for ci, w in zip(range(1, 5), (14, 28, 18, 22)):
        ws_time.column_dimensions[get_column_letter(ci)].width = w

    # ---------- Sheet 4: Meta_Summary ----------
    ws_meta = wb.create_sheet(title="Meta_Summary")
    _style_cell(ws_meta.cell(row=1, column=1, value="Item"), font=_BOLD, fill=_HDR_FILL)
    _style_cell(ws_meta.cell(row=1, column=2, value="Value"), font=_BOLD, fill=_HDR_FILL)
    all_recs = hccl_results + cluster_hccl_results + hixl_results + bus_results
    pass_cnt = sum(1 for r in all_recs if r.get("status") == "PASS")
    fail_cnt = sum(1 for r in all_recs if r.get("status") == "FAIL")
    skip_cnt = sum(1 for r in all_recs if r.get("status") == "SKIP")
    meta_rows = [
        ("run_id", meta.get("run_id", "")),
        ("start_time", meta.get("start_time", "")),
        ("end_time", meta.get("end_time", "")),
        ("duration_seconds", meta.get("duration_seconds", "")),
        ("total_cabinets", meta.get("total_cabinets", "")),
        ("total_nodes", meta.get("total_nodes", "")),
        ("groups", json.dumps(meta.get("groups", []), ensure_ascii=False)),
        ("total_cases", len(all_recs)),
        ("passed", pass_cnt),
        ("failed", fail_cnt),
        ("skipped", skip_cnt),
        ("config_snapshot", json.dumps(meta.get("config", {}), ensure_ascii=False)),
    ]
    for r_i, (k, v) in enumerate(meta_rows, start=2):
        _style_cell(ws_meta.cell(row=r_i, column=1, value=k), font=_BOLD, alignment=_LEFT)
        _style_cell(ws_meta.cell(row=r_i, column=2, value=str(v)), alignment=_LEFT)

    node_map_rows = _build_node_mapping_rows(meta)
    if node_map_rows:
        nm_start = len(meta_rows) + 3
        ws_meta.cell(row=nm_start, column=1, value="节点清单 (Node Mapping)")
        ws_meta.merge_cells(start_row=nm_start, start_column=1, end_row=nm_start, end_column=8)
        for ci in range(1, 9):
            _style_cell(ws_meta.cell(row=nm_start, column=ci), font=_BOLD, fill=_HDR_FILL)
        hdr_row = nm_start + 1
        nm_headers = ("分组", "参数面(hypercluster)", "超平面L2(hyperinstance-group)", "机柜L1(hypernode)", "逻辑编号", "机柜节点标识", "节点IP", "主机名")
        for ci, h in enumerate(nm_headers, start=1):
            _style_cell(ws_meta.cell(row=hdr_row, column=ci, value=h), font=_BOLD, fill=_SUB_FILL)
        for offset, nrow in enumerate(node_map_rows, start=1):
            rr = hdr_row + offset
            for ci, val in enumerate(nrow, start=1):
                _style_cell(ws_meta.cell(row=rr, column=ci, value=val), alignment=_CENTER)
        ws_meta.column_dimensions["C"].width = 40
        ws_meta.column_dimensions["D"].width = 40
        ws_meta.column_dimensions["E"].width = 12
        ws_meta.column_dimensions["F"].width = 16
        ws_meta.column_dimensions["G"].width = 18
        ws_meta.column_dimensions["H"].width = 30

    ws_meta.column_dimensions["A"].width = 24
    ws_meta.column_dimensions["B"].width = 100

    # ---------- Sheet 5: Bus ----------
    if bus_results:
        ws_bus = wb.create_sheet(title="Bus")
        b_headers = ["分组", "分类", "算子", "场景", "节点IP", "实测带宽(GB/s)", "状态", "备注说明", "执行命令"]
        for c_i, h in enumerate(b_headers, start=1):
            _style_cell(ws_bus.cell(row=1, column=c_i, value=h), font=_BOLD, fill=_HDR_FILL)
        for r_i, br in enumerate(bus_results, start=2):
            bw = br.get("bandwidth_gbps")
            st = br.get("status", "SKIP")
            vals = [
                br.get("group_id", ""),
                br.get("category", "灵衢总线带宽"),
                br.get("op", ""),
                br.get("scene", ""),
                br.get("node_ips", ""),
                bw,
                st,
                br.get("remark", ""),
                br.get("command", ""),
            ]
            for c_i, v in enumerate(vals, start=1):
                fill = (_OK_FILL if st == "PASS" else _ERR_FILL) if c_i == 7 else None
                _style_cell(ws_bus.cell(row=r_i, column=c_i, value=v), fill=fill, alignment=_LEFT if c_i in (8, 9) else _CENTER)
        for ci, w in zip(range(1, 10), (12, 16, 10, 16, 28, 16, 10, 42, 68)):
            ws_bus.column_dimensions[get_column_letter(ci)].width = w

    xlsx_path = os.path.join(output_dir, f"ascend950dt_report_{meta.get('run_id', 'latest')}.xlsx")
    wb.save(xlsx_path)

    # ---------- Flat CSVs ----------
    hccl_csv = os.path.join(output_dir, "hccl_results.csv")
    with open(hccl_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "group_id", "scale", "scope", "display_nodes", "node_ips", "mode", "op",
                "algo_desc", "record_size", "bytes", "avg_time_us", "alg_bandwidth_gbps",
                "check_result", "status", "note", "command",
            ],
            extrasaction="ignore",
        )
        w.writeheader()
        for r in combined_hccl:
            w.writerow(r)

    hccl_full_csv = os.path.join(output_dir, "hccl_full_ladder.csv")
    with open(hccl_full_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "group_id", "scale", "scope", "display_nodes", "node_ips", "mode", "op",
            "algo_desc", "bytes", "size_label", "avg_time_us",
            "alg_bandwidth_gbps", "check_result", "status",
        ])
        for r in combined_hccl:
            for lr in (r.get("all_rows") or []):
                bval = int(lr.get("bytes", 0))
                w.writerow([
                    r.get("group_id"), r.get("scale"), r.get("scope"), r.get("display_nodes"),
                    r.get("node_ips", ""),
                    r.get("mode"), r.get("op"), r.get("algo_desc"),
                    bval, format_size_label(bval), lr.get("avg_time_us"),
                    lr.get("alg_bandwidth_gbps"), lr.get("check_result"), r.get("status"),
                ])

    hixl_csv = os.path.join(output_dir, "hixl_results.csv")
    with open(hixl_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "group_id", "subclass", "direction", "transport", "initiator_mem", "target_mem",
            "op", "sync_mode", "async_batch_num", "sync_label", "client", "server",
            "client_ip", "server_ip", "transfer_size", "status",
        ] + bs_list + ["command"])
        for hr in sorted_hixl:
            bws = hr.get("bandwidths", {})
            subclass = hr.get("subclass") or _SUBCLASS_BY_SUBSET.get(hr.get("subset", ""), hr.get("subset", ""))
            w.writerow([
                hr.get("group_id", ""), subclass, hr.get("direction", ""), hr.get("transport", "ub"),
                hr.get("initiator_mem", ""), hr.get("target_mem", ""), hr.get("op", ""),
                hr.get("sync_mode", "sync"), hr.get("async_batch_num", 1), hr.get("sync_label", "同步"),
                hr.get("client_label", hr.get("display_name", "")), hr.get("server_label", ""),
                hr.get("client_ip", ""), hr.get("server_ip", ""),
                hr.get("transfer_size_desc", "1GiB"), hr.get("status", ""),
            ] + [bws.get(bs, "") for bs in bs_list] + [hr.get("command", "")])

    bus_csv = os.path.join(output_dir, "bus_results.csv")
    with open(bus_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["group_id", "category", "op", "scene", "node_ips", "bandwidth_gbps", "status", "remark", "command"],
            extrasaction="ignore",
        )
        w.writeheader()
        for br in bus_results:
            w.writerow(br)

    # ---------- Markdown Summary ----------
    md_path = os.path.join(output_dir, "summary.md")
    lines = [
        f"# 昇腾 950DT 压测报告 (`{meta.get('run_id', '')}`)",
        "",
        f"- **开始时间**: {meta.get('start_time', '')}",
        f"- **结束时间**: {meta.get('end_time', '')}",
        f"- **总耗时(秒)**: {meta.get('duration_seconds', '')}",
        f"- **规模**: {meta.get('total_cabinets', 0)} 柜 / {meta.get('total_nodes', 0)} 节点",
        f"- **用例统计**: 总计 {len(all_recs)} | PASS {pass_cnt} | FAIL {fail_cnt} | SKIP {skip_cnt}",
        "",
        f"- **Excel 报告 (v3-1 格式)**: `{xlsx_path}`",
        f"- **HCCL 摘要 CSV (高带宽取{hb_sz} / 低时延取{ll_sz})**: `{hccl_csv}`",
        f"- **HCCL 全梯度 CSV ({size_lbl})**: `{hccl_full_csv}`",
        f"- **HIXL 明细 CSV**: `{hixl_csv}`",
    ]
    if bus_results:
        lines.append(f"- **Bus CSV**: `{bus_csv}`")
    lines.append("")

    if node_map_rows:
        lines += [
            "## 节点清单",
            "",
            "| 分组 | 参数面(hypercluster) | 超平面L2(hyperinstance-group) | 机柜L1(hypernode) | 逻辑编号 | 机柜节点标识 | 节点IP | 主机名 |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for gid, hc_v, l2_v, l1_v, l_lbl, c_lbl, ip, hname in node_map_rows:
            lines.append(f"| {gid} | {hc_v} | {l2_v} | {l1_v} | {l_lbl} | {c_lbl} | {ip} | {hname} |")
        lines.append("")

    if eff_timings:
        lines += ["## 耗时汇总", "", "| 测试类型 | 测试用例 | 实测耗时(分钟) | 用例统计(PASS/TOTAL) |", "|---|---|---:|---|"]
        for tr in eff_timings:
            lines.append(f"| {tr.get('test_type')} | {tr.get('case_name')} | {round(float(tr.get('elapsed_minutes', 0.0)), 2)} | {tr.get('passed', 0)}/{tr.get('total', 0)} |")
        lines.append("")

    if combined_hccl:
        lines += [f"## HCCL 结果摘要（高带宽取 {hb_sz} / 低时延取 {ll_sz}）", "", "| 分组 | 规模 | 节点组合 | 模式 | 算子 | 记录档位 | 梯度数 | 带宽(GB/s) | 时延(us) | 状态 |", "|---|---:|---|---|---|---:|---:|---:|---:|---|"]
        for r in combined_hccl:
            lines.append(
                f"| {r.get('group_id')} | {r.get('scale')} | {r.get('display_nodes')} | {r.get('mode')} | {r.get('op')} | {r.get('record_size', '')} | {len(r.get('all_rows') or [])} | {r.get('alg_bandwidth_gbps', '')} | {r.get('avg_time_us', '')} | {r.get('status')} |"
            )
        lines.append("")

    if hixl_results:
        h_pass = sum(1 for hr in hixl_results if hr.get("status") == "PASS")
        lines += [
            "## HIXL 结果摘要",
            "",
            f"- 总计 **{len(hixl_results)}** 行，PASS **{h_pass}**，FAIL **{len(hixl_results) - h_pass}**（完整明细与执行命令见 Excel `HIXL` Sheet 与 `hixl_results.csv`）。",
            "",
        ]

    if bus_results:
        lines += ["## 灵衢总线带宽摘要", "", "| 算子 | 场景 | 带宽(GB/s) | 状态 |", "|---|---|---:|---|"]
        for br in bus_results:
            lines.append(f"| {br.get('op')} | {br.get('scene')} | {br.get('bandwidth_gbps', '')} | {br.get('status')} |")
        lines.append("")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # ---------- JSON Index ----------
    idx_path = os.path.join(output_dir, "results_index.json")
    with open(idx_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "meta": meta,
                "timing_records": eff_timings,
                "hccl_results": hccl_results,
                "cluster_hccl_results": cluster_hccl_results,
                "hixl_results": hixl_results,
                "bus_results": bus_results,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    return {
        "xlsx": xlsx_path,
        "hccl_csv": hccl_csv,
        "hccl_full_csv": hccl_full_csv,
        "hixl_csv": hixl_csv,
        "bus_csv": bus_csv,
        "md": md_path,
        "json": idx_path,
    }
