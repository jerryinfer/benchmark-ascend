#!/usr/bin/env python3
"""Render a self-contained single-file Kubernetes YAML template for Ascend 950DT stress benchmark."""
import argparse
import os
import sys
import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

EMBED_FILES = {
    "coordinator.py": "src/coordinator.py",
    "k8s_client.py": "src/k8s_client.py",
    "matrix.py": "src/matrix.py",
    "parsers.py": "src/parsers.py",
    "report_generator.py": "src/report_generator.py",
    "worker_init.sh": "src/worker_init.sh",
    "hccl_sendrecv_rootinfo_test.h": "src/cpp/hccl_sendrecv_rootinfo_test.h",
    "hccl_sendrecv_rootinfo_test.cc": "src/cpp/hccl_sendrecv_rootinfo_test.cc",
}


class LiteralStr(str):
    pass


def _literal_representer(dumper, data):
    return dumper.represent_scalar("tag:yaml.org,2002:str", data, style="|")


yaml.add_representer(LiteralStr, _literal_representer)


def render(config_path: str, output_path: str, coordinator_node: str = "", job_name: str = "ascend950dt-bench-coordinator"):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg_text = f.read().replace("\r\n", "\n")
    cfg = yaml.safe_load(cfg_text)

    ns = cfg.get("namespace", "default")
    image = cfg["image"]
    pull_secret = cfg.get("image_pull_secret", "default-secret")
    out_dir = cfg.get("output_dir", "/mnt/sfs_turbo/yace-reports")
    scripts_cm_name = cfg.get("scripts_configmap_name", "ascend950dt-bench-scripts")

    scripts_data = {}
    for cm_key, rel_path in EMBED_FILES.items():
        full = os.path.join(REPO_ROOT, rel_path)
        with open(full, "r", encoding="utf-8") as f:
            scripts_data[cm_key] = LiteralStr(f.read().replace("\r\n", "\n"))

    sa = {
        "apiVersion": "v1",
        "kind": "ServiceAccount",
        "metadata": {"name": "ascend950dt-bench-sa", "namespace": ns},
    }

    cluster_role = {
        "apiVersion": "rbac.authorization.k8s.io/v1",
        "kind": "ClusterRole",
        "metadata": {"name": "ascend950dt-bench-role"},
        "rules": [
            {"apiGroups": [""], "resources": ["nodes", "pods"], "verbs": ["get", "list", "watch"]},
            {"apiGroups": [""], "resources": ["pods", "secrets"], "verbs": ["create", "update", "patch", "delete", "get", "list"]},
            {"apiGroups": [""], "resources": ["pods/log"], "verbs": ["get"]},
        ],
    }

    cluster_role_binding = {
        "apiVersion": "rbac.authorization.k8s.io/v1",
        "kind": "ClusterRoleBinding",
        "metadata": {"name": "ascend950dt-bench-rb"},
        "roleRef": {
            "apiGroup": "rbac.authorization.k8s.io",
            "kind": "ClusterRole",
            "name": "ascend950dt-bench-role",
        },
        "subjects": [{"kind": "ServiceAccount", "name": "ascend950dt-bench-sa", "namespace": ns}],
    }

    config_cm = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": "ascend950dt-bench-config", "namespace": ns},
        "data": {"config.yaml": LiteralStr(cfg_text)},
    }

    scripts_cm = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": scripts_cm_name, "namespace": ns},
        "data": scripts_data,
    }

    pod_spec = {
        "serviceAccountName": "ascend950dt-bench-sa",
        "restartPolicy": "Never",
        "hostNetwork": True,
        "dnsPolicy": "ClusterFirstWithHostNet",
        "tolerations": [{"operator": "Exists"}],
        "containers": [
            {
                "name": "coordinator",
                "image": image,
                "imagePullPolicy": "IfNotPresent",
                "command": ["python3", "/etc/bench-scripts/coordinator.py"],
                "env": [{"name": "BENCH_CONFIG_PATH", "value": "/etc/bench-config/config.yaml"}],
                "volumeMounts": [
                    {"name": "bench-config", "mountPath": "/etc/bench-config", "readOnly": True},
                    {"name": "bench-scripts", "mountPath": "/etc/bench-scripts", "readOnly": True},
                    {"name": "shared-output", "mountPath": out_dir},
                ],
            }
        ],
        "volumes": [
            {"name": "bench-config", "configMap": {"name": "ascend950dt-bench-config"}},
            {"name": "bench-scripts", "configMap": {"name": scripts_cm_name, "defaultMode": 0o755}},
            {"name": "shared-output", "hostPath": {"path": out_dir, "type": "DirectoryOrCreate"}},
        ],
    }
    if pull_secret:
        pod_spec["imagePullSecrets"] = [{"name": pull_secret}]
    if coordinator_node:
        pod_spec["nodeName"] = coordinator_node

    job = {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {"name": job_name, "namespace": ns, "labels": {"app": "ascend950dt-stress-bench", "role": "coordinator"}},
        "spec": {
            "backoffLimit": 0,
            "template": {
                "metadata": {"labels": {"app": "ascend950dt-stress-bench", "role": "coordinator"}},
                "spec": pod_spec,
            },
        },
    }

    docs = [sa, cluster_role, cluster_role_binding, config_cm, scripts_cm, job]
    out_dir_path = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(out_dir_path, exist_ok=True)

    # 1. Backward-compatible all-in-one bundle
    with open(output_path, "w", encoding="utf-8", newline="\n") as f:
        yaml.dump_all(docs, f, allow_unicode=True, sort_keys=False, default_flow_style=False)
    print(f"Rendered {output_path} ({os.path.getsize(output_path)} bytes)")

    # 2. Engine manifest (RBAC + scripts ConfigMap; install once per cluster)
    engine_path = os.path.join(out_dir_path, "bench-engine.yaml")
    with open(engine_path, "w", encoding="utf-8", newline="\n") as f:
        yaml.dump_all([sa, cluster_role, cluster_role_binding, scripts_cm], f, allow_unicode=True, sort_keys=False, default_flow_style=False)
    print(f"Rendered {engine_path} ({os.path.getsize(engine_path)} bytes)")

    # 3. Lightweight Coordinator Job template (references bench-config ConfigMap + bench-scripts)
    job_path = os.path.join(out_dir_path, "bench-job.yaml")
    with open(job_path, "w", encoding="utf-8", newline="\n") as f:
        yaml.dump_all([job], f, allow_unicode=True, sort_keys=False, default_flow_style=False)
    print(f"Rendered {job_path} ({os.path.getsize(job_path)} bytes)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", default=os.path.join(REPO_ROOT, "config", "default-config.yaml"))
    ap.add_argument("-o", "--output", default=os.path.join(REPO_ROOT, "deploy", "ascend950dt-stress-bench.yaml"))
    ap.add_argument("--coordinator-node", default="")
    ap.add_argument("--job-name", default="ascend950dt-bench-coordinator")
    args = ap.parse_args()
    render(args.config, args.output, args.coordinator_node, args.job_name)


if __name__ == "__main__":
    main()
