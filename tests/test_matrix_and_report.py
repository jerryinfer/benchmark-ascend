#!/usr/bin/env python3
"""Unit tests for v3-1 matrix generation, parsers, and Excel report generation."""
import csv
import os
import sys
import tempfile
import unittest

import openpyxl

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from matrix import (
    build_bus_cases,
    build_cluster_hccl_combo,
    build_extra_hccl_combos,
    build_hccl_waves,
    build_hixl_waves,
    group_k8s_nodes_by_labels,
    split_into_2cab_groups,
)
from parsers import parse_ascend_dmi_bandwidth, parse_hccl_output, parse_hixl_output, parse_nodes_text, parse_npu_topo_affinity
from coordinator import DEFAULT_CONFIG, resolve_hixl_bind_prefix, resolve_input_nodes
from report_generator import _node_nums_key, generate_reports


def _make_cabs(n_cabs: int):
    return {f"cab-{c:02d}": [f"10.0.{c}.{i}" for i in range(8)] for c in range(n_cabs)}


class TestMatrix(unittest.TestCase):
    def test_2cab_hccl_waves(self):
        groups = split_into_2cab_groups(_make_cabs(2))
        self.assertEqual(len(groups), 1)
        waves = build_hccl_waves(groups[0], [1, 2, 4, 8, 16])
        wave_map = {name: (is_inter, combos) for name, is_inter, combos in waves}
        self.assertEqual(len(wave_map["1node"][1]), 16)
        self.assertEqual(len(wave_map["2node_intra"][1]), 8)
        self.assertEqual(len(wave_map["2node_inter"][1]), 8)
        self.assertEqual(len(wave_map["4node_intra"][1]), 4)
        self.assertEqual(len(wave_map["4node_inter"][1]), 4)
        self.assertEqual(len(wave_map["8node_intra"][1]), 2)
        self.assertEqual(len(wave_map["8node_inter"][1]), 2)
        self.assertEqual(len(wave_map["16node"][1]), 1)
        self.assertEqual(sum(len(c) for _, _, c in waves), 45)
        for wname, _, combos in waves:
            seen = [n for cb in combos for n in cb.nodes]
            self.assertEqual(len(seen), len(set(seen)), f"Overlap in wave {wname}")
            for cb in combos:
                self.assertNotIn("(", cb.combo_id)
                self.assertNotIn(")", cb.combo_id)
                for ip in cb.nodes:
                    self.assertIn(ip, cb.display_nodes)

    def test_extra_scales_and_cluster_hccl(self):
        self.assertEqual(DEFAULT_CONFIG["hccl"]["extra_scales"], [])
        cabs2 = _make_cabs(2)
        all2 = [n for g in split_into_2cab_groups(cabs2) for n in g.all_nodes]
        self.assertEqual(build_extra_hccl_combos(all2, DEFAULT_CONFIG["hccl"]["extra_scales"]), [])
        self.assertIsNone(build_cluster_hccl_combo(all2, len(cabs2), already_covered_scales=[]))

        cabs4 = _make_cabs(4)
        all4 = [n for g in split_into_2cab_groups(cabs4) for n in g.all_nodes]
        ext4_def = build_extra_hccl_combos(all4, DEFAULT_CONFIG["hccl"]["extra_scales"])
        self.assertEqual(ext4_def, [])
        cl4_def = build_cluster_hccl_combo(all4, len(cabs4), already_covered_scales=[e.scale for e in ext4_def])
        self.assertIsNotNone(cl4_def)
        self.assertEqual(len(cl4_def.nodes), 32)

        ext4 = build_extra_hccl_combos(all4, [24, 32])
        self.assertEqual([e.scale for e in ext4], [24, 32])
        self.assertIsNone(build_cluster_hccl_combo(all4, len(cabs4), already_covered_scales=[24, 32]))

        cabs8 = _make_cabs(8)
        all8 = [n for g in split_into_2cab_groups(cabs8) for n in g.all_nodes]
        ext8_def = build_extra_hccl_combos(all8, DEFAULT_CONFIG["hccl"]["extra_scales"])
        self.assertEqual(ext8_def, [])
        cl8_def = build_cluster_hccl_combo(all8, len(cabs8), already_covered_scales=[e.scale for e in ext8_def])
        self.assertIsNotNone(cl8_def)
        self.assertEqual(len(cl8_def.nodes), 64)

        cl8 = build_cluster_hccl_combo(all8, len(cabs8), already_covered_scales=[24, 32])
        self.assertIsNotNone(cl8)
        self.assertEqual(len(cl8.nodes), 64)

    def test_v3_1_hixl_matrix(self):
        groups = split_into_2cab_groups(_make_cabs(2))
        waves = build_hixl_waves(groups[0], ["1node", "2node_intra", "2node_inter"])
        counts = {"1node": 0, "2node_intra": 0, "2node_inter": 0}
        cab0_1n_d2rd = set()
        cab1_1n_d2rd = set()
        cab0_intra_d2rd = set()
        cab1_intra_d2rd = set()
        inter_p0_d2rd = set()
        inter_p4_d2rd = set()
        for _, _, cases in waves:
            for c in cases:
                counts[c.subset] += 1
                if c.subset == "1node":
                    self.assertNotEqual(c.init_dev, c.target_dev)
                    if c.direction == "D2rD" and c.pair_idx == 0:
                        cab0_1n_d2rd.add((c.init_dev, c.target_dev))
                    if c.direction == "D2rD" and c.pair_idx == 8:
                        cab1_1n_d2rd.add((c.init_dev, c.target_dev))
                elif c.subset == "2node_intra" and c.direction == "D2rD":
                    if c.pair_idx == 0:
                        cab0_intra_d2rd.add((c.init_dev, c.target_dev))
                    if c.pair_idx == 4:
                        cab1_intra_d2rd.add((c.init_dev, c.target_dev))
                elif c.subset == "2node_inter" and c.direction == "D2rD":
                    if c.pair_idx == 0:
                        inter_p0_d2rd.add((c.init_dev, c.target_dev))
                    if c.pair_idx == 4:
                        inter_p4_d2rd.add((c.init_dev, c.target_dev))

        self.assertEqual(counts["1node"], 1152)       # 18 patterns x 4 modes x 16 nodes
        self.assertEqual(counts["2node_intra"], 832)  # 26 patterns x 4 modes x 8 pairs
        self.assertEqual(counts["2node_inter"], 832)  # 26 patterns x 4 modes x 8 pairs
        self.assertEqual(sum(counts.values()), 2816)
        sample_case = waves[0][2][0]
        self.assertIn(sample_case.init_node, sample_case.client_label)
        self.assertIn(sample_case.target_node, sample_case.server_label)

        self.assertEqual(cab0_1n_d2rd, {(0, 4), (1, 5), (2, 6), (3, 7)})
        self.assertEqual(cab1_1n_d2rd, {(0, 1), (2, 3), (4, 5), (6, 7)})
        self.assertEqual(cab0_intra_d2rd, {(i, i) for i in range(8)})
        self.assertEqual(cab1_intra_d2rd, {(0, 4), (1, 5), (2, 6), (3, 7), (4, 0), (5, 1), (6, 2), (7, 3)})
        self.assertEqual(inter_p0_d2rd, {(i, i) for i in range(8)})
        self.assertEqual(inter_p4_d2rd, {(0, 4), (1, 5), (2, 6), (3, 7), (4, 0), (5, 1), (6, 2), (7, 3)})

    def test_bus_cases(self):
        groups = split_into_2cab_groups(_make_cabs(2))
        self.assertEqual(len(build_bus_cases(groups[0])), 8)
        self.assertEqual(DEFAULT_CONFIG["suites"], ["hccl", "hixl"])
        self.assertEqual(len(DEFAULT_CONFIG["cluster_hccl"]["operators"]), 7)

    def test_parse_nodes_and_3label_grouping(self):
        raw = """
        # Cabinet A
        10.223.32.215
        10.223.33.207, 10.223.32.215  # duplicate ignored
        10.223.37.100
        """
        self.assertEqual(parse_nodes_text(raw), ["10.223.32.215", "10.223.33.207", "10.223.37.100"])

        def _mk_node(ip, hc, l2, l1, ready="True"):
            return {
                "metadata": {
                    "name": ip,
                    "labels": {
                        "node.kubernetes.io/npu.chip.name": "Ascend950DT",
                        "volcano.sh/hypercluster": hc,
                        "volcano.sh/hyperinstance-group": l2,
                        "volcano.sh/hypernode": l1,
                    },
                },
                "status": {
                    "addresses": [{"type": "InternalIP", "address": ip}],
                    "conditions": [{"type": "Ready", "status": ready}],
                },
            }

        # Multi-L2 isolation: cab-a1 (L2-A) and cab-b1 (L2-B) must NOT be paired together!
        nodes = [
            _mk_node("10.0.0.1", "hc-1", "l2-A", "cab-a1"),
            _mk_node("10.0.0.2", "hc-1", "l2-A", "cab-a2"),
            _mk_node("10.0.0.3", "hc-1", "l2-B", "cab-b1"),
            _mk_node("10.0.0.4", "hc-1", "l2-B", "cab-b2"),
            _mk_node("10.0.0.5", "hc-1", "l2-B", "cab-b3"),
        ]
        res = group_k8s_nodes_by_labels(nodes, requested_nodes=[n["metadata"]["name"] for n in nodes], topo_cfg={"only_free_nodes": True})
        self.assertEqual(len(res["groups"]), 3)
        self.assertEqual((res["groups"][0].cab_a_id, res["groups"][0].cab_b_id, res["groups"][0].hyperinstance_group), ("cab-a1", "cab-a2", "l2-A"))
        self.assertEqual((res["groups"][1].cab_a_id, res["groups"][1].cab_b_id, res["groups"][1].hyperinstance_group), ("cab-b1", "cab-b2", "l2-B"))
        self.assertEqual((res["groups"][2].cab_a_id, res["groups"][2].cab_b_id, res["groups"][2].hyperinstance_group), ("cab-b3", "", "l2-B"))

        # Missing / NotReady node checks
        with self.assertRaises(RuntimeError):
            group_k8s_nodes_by_labels(nodes, requested_nodes=["10.9.9.9"])
        nodes_nr = [_mk_node("10.0.0.9", "hc-1", "l2-A", "cab-a1", ready="False")]
        with self.assertRaises(RuntimeError):
            group_k8s_nodes_by_labels(nodes_nr, requested_nodes=["10.0.0.9"])

        # resolve_input_nodes from temp nodes_file + inline merge
        with tempfile.TemporaryDirectory() as td:
            nf = os.path.join(td, "nodes.txt")
            with open(nf, "w", encoding="utf-8") as f:
                f.write("# list\n10.0.0.1\n10.0.0.2\n")
            cfg_path = os.path.join(td, "bench-config.yaml")
            got = resolve_input_nodes({"nodes_file": "nodes.txt", "nodes": ["10.0.0.2", "10.0.0.3"]}, cfg_path)
            self.assertEqual(got, ["10.0.0.1", "10.0.0.2", "10.0.0.3"])


class TestParsersAndReport(unittest.TestCase):
    def test_parse_hccl_8g_and_1k(self):
        sample = """
data_size(Bytes): | aveg_time(us): | alg_bandwidth(GB/s): | check_result:
1024              | 1.25           | 0.8192               | success
1048576           | 12.34          | 84.97                | success
8589934592        | 31234.56       | 275.01               | success
"""
        res_8g = parse_hccl_output(sample, "8G")
        self.assertEqual(res_8g["bytes"], 8589934592)
        self.assertAlmostEqual(res_8g["alg_bandwidth_gbps"], 275.01)
        self.assertAlmostEqual(res_8g["avg_time_us"], 31234.56)

        res_1k = parse_hccl_output(sample, "1K")
        self.assertEqual(res_1k["bytes"], 1024)
        self.assertAlmostEqual(res_1k["alg_bandwidth_gbps"], 0.8192)
        self.assertAlmostEqual(res_1k["avg_time_us"], 1.25)
        self.assertEqual(len(res_1k["all_rows"]), 3)

    def test_parse_hixl(self):
        sample = "[RESULT] throughput summary: 16K=1.234 GB/s, 1M=45.678 GB/s, 1G=309.645 GB/s\n"
        parsed = parse_hixl_output(sample)
        self.assertAlmostEqual(parsed["16K"], 1.234)
        self.assertAlmostEqual(parsed["1G"], 309.645)

    def test_parse_ascend_dmi(self):
        sample = '{"device_id": 0, "items": [{"name": "H2D", "bandwidth": "52.3 GB/s"}, {"name": "D2H", "bandwidth": 51.8}]}'
        parsed = parse_ascend_dmi_bandwidth(sample)
        self.assertAlmostEqual(parsed["H2D"], 52.3)
        self.assertAlmostEqual(parsed["D2H"], 51.8)

    def test_parse_npu_topo_affinity_and_bind_prefix(self):
        numa_hw = """available: 4 nodes (0-3)
node 0 cpus: 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47
node 1 cpus: 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63 64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81 82 83 84 85 86 87 88 89 90 91 92 93 94 95
node 2 cpus: 96 97 98 99 100 101 102 103 104 105 106 107 108 109 110 111 112 113 114 115 116 117 118 119 120 121 122 123 124 125 126 127 128 129 130 131 132 133 134 135 136 137 138 139 140 141 142 143
node 3 cpus: 144 145 146 147 148 149 150 151 152 153 154 155 156 157 158 159 160 161 162 163 164 165 166 167 168 169 170 171 172 173 174 175 176 177 178 179 180 181 182 183 184 185 186 187 188 189 190 191
"""
        topo_23 = """\t   NPU0       NPU1       NPU2       NPU3       NPU4       NPU5       NPU6       NPU7       NIC0       NIC1       CPU Affinity
NPU0       X          UB         UB         UB         UB         UB         UB         UB         UB         UB         144-191
NPU1       UB         X          UB         UB         UB         UB         UB         UB         UB         UB         144-191
NPU2       UB         UB         X          UB         UB         UB         UB         UB         UB         UB         48-95
NPU3       UB         UB         UB         X          UB         UB         UB         UB         UB         UB         48-95
NPU4       UB         UB         UB         UB         X          UB         UB         UB         UB         UB         48-95
NPU5       UB         UB         UB         UB         UB         X          UB         UB         UB         UB         48-95
NPU6       UB         UB         UB         UB         UB         UB         X          UB         UB         UB         144-191
NPU7       UB         UB         UB         UB         UB         UB         UB         X          UB         UB         144-191
NIC0       UB         UB         UB         UB         UB         UB         UB         UB         X          NA
"""
        topo_226 = """\t   NPU0       NPU1       NPU2       NPU3       NPU4       NPU5       NPU6       NPU7       NIC0       NIC1       CPU Affinity
NPU0       X          UB         UB         UB         UB         UB         UB         UB         UB         UB         48-95
NPU1       UB         X          UB         UB         UB         UB         UB         UB         UB         UB         144-191
NPU2       UB         UB         X          UB         UB         UB         UB         UB         UB         UB         144-191
NPU3       UB         UB         UB         X          UB         UB         UB         UB         UB         UB         48-95
NPU4       UB         UB         UB         UB         X          UB         UB         UB         UB         UB         48-95
NPU5       UB         UB         UB         UB         UB         X          UB         UB         UB         UB         48-95
NPU6       UB         UB         UB         UB         UB         UB         X          UB         UB         UB         144-191
NPU7       UB         UB         UB         UB         UB         UB         UB         X          UB         UB         144-191
"""
        m23 = parse_npu_topo_affinity(topo_23, numa_hw)
        self.assertEqual(m23["0"], {"cpu_affinity": "144-191", "numa_nodes": "3"})
        self.assertEqual(m23["4"], {"cpu_affinity": "48-95", "numa_nodes": "1"})
        self.assertEqual(len(m23), 8)

        m226 = parse_npu_topo_affinity(topo_226, numa_hw)
        self.assertEqual(m226["0"], {"cpu_affinity": "48-95", "numa_nodes": "1"})
        self.assertEqual(m226["1"], {"cpu_affinity": "144-191", "numa_nodes": "3"})

        # sysfs cpulist fallback + NA handling
        topo_na = "NPU0 X UB 48-95\nNPU1 UB X NA\n"
        sysfs_numa = "node0:0-47\nnode1:48-95\n"
        mna = parse_npu_topo_affinity(topo_na, sysfs_numa)
        self.assertEqual(mna, {"0": {"cpu_affinity": "48-95", "numa_nodes": "1"}})

        # resolve_hixl_bind_prefix branches
        wi_numactl = {"numactl": True, "npu_topo": m23}
        self.assertEqual(resolve_hixl_bind_prefix(0, wi_numactl, False), "")
        self.assertEqual(resolve_hixl_bind_prefix(0, wi_numactl, True), "numactl --physcpubind=144-191 --membind=3")
        self.assertEqual(resolve_hixl_bind_prefix(4, wi_numactl, True), "numactl --physcpubind=48-95 --membind=1")
        wi_no_numa = {"numactl": True, "npu_topo": {"0": {"cpu_affinity": "144-191", "numa_nodes": ""}}}
        self.assertEqual(resolve_hixl_bind_prefix(0, wi_no_numa, True), "numactl --physcpubind=144-191")
        wi_taskset = {"numactl": False, "npu_topo": m226}
        self.assertEqual(resolve_hixl_bind_prefix(0, wi_taskset, True), "taskset -c 48-95")
        self.assertEqual(resolve_hixl_bind_prefix(9, wi_numactl, True), "")

    def test_generate_v3_1_reports(self):
        with tempfile.TemporaryDirectory() as td:
            ladder = [
                {"bytes": 1024, "avg_time_us": 2.1, "alg_bandwidth_gbps": 0.4876, "check_result": "success"},
                {"bytes": 8589934592, "avg_time_us": 30000.0, "alg_bandwidth_gbps": 286.33, "check_result": "success"},
            ]
            hccl = [
                {
                    "group_id": "group-00",
                    "scale": 1,
                    "scope": "single",
                    "display_nodes": "节点0(10.223.5.226)",
                    "node_ips": "10.223.5.226",
                    "mode": "high_bw",
                    "op": "alltoall",
                    "algo_desc": "HCCL_ALGO=meshconcur,-a default",
                    "record_size": "8G",
                    "bytes": 8589934592,
                    "avg_time_us": 28093.81,
                    "alg_bandwidth_gbps": 305.76,
                    "check_result": "success",
                    "status": "PASS",
                    "note": "",
                    "command": "export HCCL_ALGO=meshconcur; mpirun -n 8 /path/bin/alltoall_test -b 1K -e 8G -a default",
                    "all_rows": ladder,
                },
                {
                    "group_id": "group-00",
                    "scale": 1,
                    "scope": "single",
                    "display_nodes": "节点0(10.223.5.226)",
                    "node_ips": "10.223.5.226",
                    "mode": "low_lat",
                    "op": "alltoall",
                    "algo_desc": "unset HCCL_ALGO,-a ccu_ms",
                    "record_size": "1K",
                    "bytes": 1024,
                    "avg_time_us": 45.2,
                    "alg_bandwidth_gbps": 0.0226,
                    "check_result": "success",
                    "status": "PASS",
                    "note": "",
                    "command": "unset HCCL_ALGO; mpirun -n 8 /path/bin/alltoall_test -b 1K -e 8G -a ccu_ms",
                    "all_rows": ladder,
                },
            ]
            hixl = [
                {
                    "group_id": "group-00",
                    "subset": "1node",
                    "subclass": "单机双卡",
                    "pattern_idx": 0,
                    "pair_idx": 0,
                    "direction": "D2rD",
                    "transport": "ub",
                    "initiator_mem": "device",
                    "target_mem": "device",
                    "op": "write",
                    "sync_mode": "sync",
                    "async_batch_num": 1,
                    "sync_label": "同步",
                    "meaning": "Device 写往远程 Device",
                    "client_label": "柜0-节点0(10.223.5.226)-NPU0",
                    "server_label": "柜0-节点0(10.223.5.226)-NPU4",
                    "client_ip": "10.223.5.226",
                    "server_ip": "10.223.5.226",
                    "display_name": "柜0-节点0(10.223.5.226)-NPU0 -> 柜0-节点0(10.223.5.226)-NPU4",
                    "block_sizes_desc": "16K,128K,512K,1M,4M,16M,64M,1G",
                    "transfer_size_desc": "1GiB",
                    "status": "PASS",
                    "bandwidths": {"16K": 30.1, "128K": 199.9, "512K": 283.2, "1M": 295.4, "4M": 298.8, "16M": 305.6, "64M": 304.3, "1G": 309.6},
                    "command": "[Target@10.223.5.226] hixl_comm_bench --role=target\n[Initiator@10.223.5.226] hixl_comm_bench --role=initiator",
                }
            ]
            # Verify logical node sort ignores embedded IP octets
            self.assertLess(_node_nums_key("节点0(10.223.5.226)"), _node_nums_key("节点1(10.0.0.1)"))
            self.assertLess(_node_nums_key("节点2(10.0.0.2)"), _node_nums_key("节点10(10.0.0.10)"))

            cluster_hccl = [
                {
                    "group_id": "cluster",
                    "scale": 64,
                    "scope": "cluster",
                    "display_nodes": "全集群64节点(8柜: 10.223.32.1..10.223.39.64)",
                    "node_ips": "10.223.32.1,10.223.39.64",
                    "mode": "high_bw",
                    "op": "alltoall",
                    "algo_desc": "HCCL_ALGO=meshconcur,-a default",
                    "record_size": "8G",
                    "bytes": 8589934592,
                    "avg_time_us": 45000.0,
                    "alg_bandwidth_gbps": 190.89,
                    "check_result": "success",
                    "status": "PASS",
                    "note": "",
                    "command": "export HCCL_ALGO=meshconcur; mpirun -n 512 /path/bin/alltoall_test -b 1K -e 8G -a default",
                    "all_rows": ladder,
                },
                {
                    "group_id": "cluster",
                    "scale": 64,
                    "scope": "cluster",
                    "display_nodes": "全集群64节点(8柜: 10.223.32.1..10.223.39.64)",
                    "node_ips": "10.223.32.1,10.223.39.64",
                    "mode": "low_lat",
                    "op": "alltoall",
                    "algo_desc": "unset HCCL_ALGO,-a ccu_ms",
                    "record_size": "1K",
                    "bytes": 1024,
                    "avg_time_us": 120.5,
                    "alg_bandwidth_gbps": 0.0085,
                    "check_result": "success",
                    "status": "PASS",
                    "note": "",
                    "command": "unset HCCL_ALGO; mpirun -n 512 /path/bin/alltoall_test -b 1K -e 8G -a ccu_ms",
                    "all_rows": ladder,
                },
            ]

            paths = generate_reports(
                td,
                {
                    "run_id": "utv3_1",
                    "total_cabinets": 1,
                    "total_nodes": 1,
                    "hccl_size_label": "1K~8GiB",
                    "hccl_high_bw_record_size": "8G",
                    "hccl_low_lat_record_size": "1K",
                    "groups": [{"group_id": "group-00", "cab_a": "cab-00", "cab_b": "", "cab_a_nodes": ["10.223.5.226"], "cab_b_nodes": [], "nodes": ["10.223.5.226"]}],
                    "workers": {"10.223.5.226": {"hostname": "hyperinstance-4s7v7-00007"}},
                },
                hccl,
                cluster_hccl,
                hixl,
                [],
            )
            wb = openpyxl.load_workbook(paths["xlsx"])
            self.assertEqual(wb.sheetnames, ["HCCL", "HIXL", "耗时", "Meta_Summary"])

            ws_hccl = wb["HCCL"]
            self.assertEqual(ws_hccl.max_column, 31)  # A..B + 14*2 + cmd
            self.assertEqual(ws_hccl["B4"].value, "节点0(10.223.5.226)")
            self.assertEqual(ws_hccl["C3"].value, "带宽(GB/s)")
            self.assertEqual(ws_hccl["D3"].value, "时延(us)")
            self.assertAlmostEqual(ws_hccl["C4"].value, 305.76)
            self.assertAlmostEqual(ws_hccl["D4"].value, 28093.81)
            self.assertAlmostEqual(ws_hccl["Q4"].value, 0.0226)
            self.assertAlmostEqual(ws_hccl["R4"].value, 45.2)
            self.assertEqual(ws_hccl["AE1"].value, "执行命令")
            self.assertIn("meshconcur", ws_hccl["AE4"].value)
            # Full-cluster 64-node row appended at bottom with identical BW/Lat/cmd columns
            self.assertEqual(ws_hccl["A5"].value, "每次选64个节点")
            self.assertAlmostEqual(ws_hccl["C5"].value, 190.89)
            self.assertAlmostEqual(ws_hccl["D5"].value, 45000.0)
            self.assertAlmostEqual(ws_hccl["Q5"].value, 0.0085)
            self.assertAlmostEqual(ws_hccl["R5"].value, 120.5)
            self.assertIn("-n 512", ws_hccl["AE5"].value)

            ws_hixl = wb["HIXL"]
            self.assertEqual(ws_hixl.max_column, 22)
            self.assertIn("10.223.5.226", ws_hixl["I2"].value)
            self.assertIn("10.223.5.226", ws_hixl["J2"].value)
            self.assertEqual(ws_hixl["V1"].value, "执行命令")
            self.assertIn("hixl_comm_bench", ws_hixl["V2"].value)

            ws_meta = wb["Meta_Summary"]
            meta_vals = [ws_meta.cell(r, c).value for r in range(1, ws_meta.max_row + 1) for c in range(1, ws_meta.max_column + 1)]
            self.assertIn("参数面(hypercluster)", meta_vals)
            self.assertIn("超平面L2(hyperinstance-group)", meta_vals)
            self.assertIn("10.223.5.226", meta_vals)
            self.assertIn("hyperinstance-4s7v7-00007", meta_vals)

            with open(paths["hccl_csv"], encoding="utf-8") as f:
                h_rows = list(csv.DictReader(f))
            self.assertIn("command", h_rows[0])
            self.assertEqual(h_rows[0]["node_ips"], "10.223.5.226")
            self.assertEqual(h_rows[0]["record_size"], "8G")
            self.assertEqual(h_rows[1]["record_size"], "1K")

            with open(paths["hccl_full_csv"], encoding="utf-8") as f:
                hf_rows = list(csv.DictReader(f))
            self.assertEqual(hf_rows[0]["node_ips"], "10.223.5.226")

            with open(paths["hixl_csv"], encoding="utf-8") as f:
                x_rows = list(csv.DictReader(f))
            self.assertIn("command", x_rows[0])
            self.assertEqual(x_rows[0]["client_ip"], "10.223.5.226")
            self.assertEqual(x_rows[0]["server_ip"], "10.223.5.226")

            with open(paths["md"], encoding="utf-8") as f:
                md_text = f.read()
            self.assertIn("## 节点清单", md_text)
            self.assertIn("10.223.5.226", md_text)

            # Verify Bus sheet and bus_results.csv when bus_results provided
            bus = [{
                "group_id": "group-00",
                "category": "灵衢总线带宽",
                "op": "D2D",
                "scene": "单机2个NPU",
                "node_ips": "10.223.5.226",
                "bandwidth_gbps": 51.83,
                "status": "PASS",
                "remark": "test",
                "command": "[Target@10.223.5.226] hixl_comm_bench",
            }]
            paths_b = generate_reports(
                td,
                {"run_id": "utv3_1_bus", "total_cabinets": 1, "total_nodes": 1},
                hccl, [], hixl, bus,
            )
            wb_b = openpyxl.load_workbook(paths_b["xlsx"])
            self.assertEqual(wb_b.sheetnames, ["HCCL", "HIXL", "耗时", "Meta_Summary", "Bus"])
            ws_b = wb_b["Bus"]
            self.assertEqual(ws_b["E1"].value, "节点IP")
            self.assertEqual(ws_b["I1"].value, "执行命令")
            self.assertEqual(ws_b["E2"].value, "10.223.5.226")
            with open(paths_b["bus_csv"], encoding="utf-8") as f:
                b_rows = list(csv.DictReader(f))
            self.assertEqual(b_rows[0]["node_ips"], "10.223.5.226")
            self.assertIn("hixl_comm_bench", b_rows[0]["command"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
