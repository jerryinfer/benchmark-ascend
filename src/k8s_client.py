#!/usr/bin/env python3
"""Minimal Kubernetes REST API client using requests + in-cluster ServiceAccount."""
import base64
import os
import time
from typing import Any, Dict, List, Optional

import requests

SA_TOKEN_PATH = "/var/run/secrets/kubernetes.io/serviceaccount/token"
SA_CA_PATH = "/var/run/secrets/kubernetes.io/serviceaccount/ca.crt"


class K8sAPIError(RuntimeError):
    pass


class K8sClient:
    def __init__(self, namespace: str = "default"):
        self.namespace = namespace
        host = os.environ.get("KUBERNETES_SERVICE_HOST", "")
        port = os.environ.get("KUBERNETES_SERVICE_PORT", "443")
        if not host:
            raise K8sAPIError("KUBERNETES_SERVICE_HOST is not set; must run inside a K8s Pod.")
        self.base_url = f"https://{host}:{port}"
        with open(SA_TOKEN_PATH, "r", encoding="utf-8") as f:
            token = f.read().strip()
        self.session = requests.Session()
        self.session.headers.update({"Authorization": f"Bearer {token}"})
        self.verify = SA_CA_PATH if os.path.exists(SA_CA_PATH) else False

    def _req(self, method: str, path: str, expected=(200, 201), **kwargs) -> Dict[str, Any]:
        url = f"{self.base_url}{path}"
        resp = self.session.request(method, url, verify=self.verify, timeout=30, **kwargs)
        if resp.status_code not in expected:
            raise K8sAPIError(f"K8s API {method} {path} -> {resp.status_code}: {resp.text[:500]}")
        if not resp.text:
            return {}
        return resp.json()

    def list_nodes(self) -> List[Dict[str, Any]]:
        return self._req("GET", "/api/v1/nodes").get("items", [])

    def list_pods(self, all_namespaces: bool = True, namespace: Optional[str] = None) -> List[Dict[str, Any]]:
        if all_namespaces:
            return self._req("GET", "/api/v1/pods").get("items", [])
        ns = namespace or self.namespace
        return self._req("GET", f"/api/v1/namespaces/{ns}/pods").get("items", [])

    def create_or_replace_secret(self, name: str, data_bytes: Dict[str, bytes], labels: Dict[str, str]) -> None:
        body = {
            "apiVersion": "v1",
            "kind": "Secret",
            "metadata": {"name": name, "namespace": self.namespace, "labels": labels},
            "type": "Opaque",
            "data": {k: base64.b64encode(v).decode("ascii") for k, v in data_bytes.items()},
        }
        try:
            self._req("POST", f"/api/v1/namespaces/{self.namespace}/secrets", json=body)
        except K8sAPIError as e:
            if "409" in str(e):
                self._req("PUT", f"/api/v1/namespaces/{self.namespace}/secrets/{name}", json=body)
            else:
                raise

    def delete_secret(self, name: str) -> None:
        try:
            self._req(
                "DELETE",
                f"/api/v1/namespaces/{self.namespace}/secrets/{name}",
                expected=(200, 202, 404),
            )
        except Exception:
            pass

    def create_pod(self, pod_manifest: Dict[str, Any]) -> Dict[str, Any]:
        return self._req("POST", f"/api/v1/namespaces/{self.namespace}/pods", json=pod_manifest)

    def get_pod(self, name: str) -> Optional[Dict[str, Any]]:
        resp = self.session.get(
            f"{self.base_url}/api/v1/namespaces/{self.namespace}/pods/{name}",
            verify=self.verify,
            timeout=30,
        )
        if resp.status_code == 404:
            return None
        if resp.status_code != 200:
            raise K8sAPIError(f"GET pod {name} -> {resp.status_code}: {resp.text[:300]}")
        return resp.json()

    def delete_pod(self, name: str, grace_period: int = 0) -> None:
        try:
            self._req(
                "DELETE",
                f"/api/v1/namespaces/{self.namespace}/pods/{name}?gracePeriodSeconds={grace_period}",
                expected=(200, 202, 404),
            )
        except Exception:
            pass

    def get_pod_logs(self, name: str, tail_lines: int = 80) -> str:
        try:
            resp = self.session.get(
                f"{self.base_url}/api/v1/namespaces/{self.namespace}/pods/{name}/log?tailLines={tail_lines}",
                verify=self.verify,
                timeout=15,
            )
            return resp.text if resp.status_code == 200 else f"<log fetch HTTP {resp.status_code}: {resp.text[:200]}>"
        except Exception as e:
            return f"<log fetch error: {e}>"

    def wait_pods_running(self, pod_names: List[str], timeout_s: int = 600) -> Dict[str, str]:
        """Wait until all named Pods reach Running+Ready (or fail). Returns {pod_name: pod_ip}."""
        deadline = time.time() + timeout_s
        ready_ips: Dict[str, str] = {}
        while time.time() < deadline:
            pending = []
            for pname in pod_names:
                if pname in ready_ips:
                    continue
                pod = self.get_pod(pname)
                if not pod:
                    pending.append(pname)
                    continue
                phase = pod.get("status", {}).get("phase", "")
                if phase in ("Failed", "Succeeded"):
                    logs = self.get_pod_logs(pname, tail_lines=80)
                    raise K8sAPIError(f"Worker Pod {pname} terminated unexpectedly in phase={phase}\n---WORKER LOGS---\n{logs}")
                if phase == "Running":
                    cs = pod.get("status", {}).get("containerStatuses", [])
                    if cs and cs[0].get("ready", False):
                        ready_ips[pname] = pod.get("status", {}).get("podIP", "")
                        continue
                    # Even without readinessProbe, wait until container is running
                    if cs and "running" in cs[0].get("state", {}):
                        ready_ips[pname] = pod.get("status", {}).get("podIP", "")
                        continue
                pending.append(pname)
            if not pending:
                return ready_ips
            print(f"[k8s] Waiting for {len(pending)} worker pods to start: {pending[:5]}...", flush=True)
            time.sleep(5)
        raise K8sAPIError(f"Timed out waiting for worker pods: {[p for p in pod_names if p not in ready_ips]}")


def build_worker_pod_spec(
    pod_name: str,
    node_name: str,
    namespace: str,
    image: str,
    image_pull_secret: str,
    ssh_secret_name: str,
    scripts_cm_name: str,
    ssh_port: int,
    build_hccl: bool,
    build_hixl: bool,
    roce_switch: bool,
    output_host_path: str,
    npu_resource_name: str,
    ub_resource_name: str,
    npus_per_node: int,
    run_id: str,
    extra_env: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Build a privileged hostNetwork persistent Worker Pod bound to node_name."""
    env = [
        {"name": "BENCH_SSH_PORT", "value": str(ssh_port)},
        {"name": "BENCH_BUILD_HCCL", "value": "true" if build_hccl else "false"},
        {"name": "BENCH_BUILD_HIXL", "value": "true" if build_hixl else "false"},
        {"name": "ROCE_SWITCH", "value": "true" if roce_switch else "false"},
        {"name": "INSTALL_DIR", "value": "/usr/local/Ascend/ascend-toolkit/latest"},
        {"name": "HCCL_SOCKET_FAMILY", "value": "AF_INET"},
    ]
    for k, v in (extra_env or {}).items():
        env.append({"name": k, "value": str(v)})

    volume_mounts = [
        {"name": "ascend-driver", "mountPath": "/usr/local/Ascend/driver", "readOnly": True},
        {"name": "npu-smi", "mountPath": "/usr/local/sbin/npu-smi", "readOnly": True},
        {"name": "npu-smi", "mountPath": "/usr/local/bin/npu-smi", "readOnly": True},
        {"name": "dcmi", "mountPath": "/usr/local/dcmi", "readOnly": True},
        {"name": "ascend-install-info", "mountPath": "/etc/ascend_install.info", "readOnly": True},
        {"name": "hccl-rootinfo-host", "mountPath": "/etc/hccl_rootinfo.json.host", "readOnly": True},
        {"name": "dev-log", "mountPath": "/dev/log", "readOnly": True},
        {"name": "hinic-log", "mountPath": "/var/log/hinic", "readOnly": True},
        {"name": "host-lib64", "mountPath": "/host-lib64", "readOnly": True},
        {"name": "host-usr-bin", "mountPath": "/host-usr-bin", "readOnly": True},
        {"name": "topo-950", "mountPath": "/etc/cloud/topo/950", "readOnly": True},
        {"name": "infiniband-dev", "mountPath": "/dev/infiniband"},
        {"name": "infiniband-sys", "mountPath": "/sys/class/infiniband", "readOnly": True},
        {"name": "libibverbs-d", "mountPath": "/etc/libibverbs.d", "readOnly": True},
        {"name": "hiroce5", "mountPath": "/usr/local/bin/hiroce5", "readOnly": True},
        {"name": "hinicadm5", "mountPath": "/usr/sbin/hinicadm5", "readOnly": True},
        {"name": "localtime", "mountPath": "/etc/localtime", "readOnly": True},
        {"name": "shared-output", "mountPath": output_host_path},
        {"name": "bench-ssh", "mountPath": "/etc/bench-ssh", "readOnly": True},
        {"name": "bench-scripts", "mountPath": "/etc/bench-scripts", "readOnly": True},
        {"name": "dshm", "mountPath": "/dev/shm"},
    ]

    volumes = [
        {"name": "ascend-driver", "hostPath": {"path": "/usr/local/Ascend/driver", "type": "Directory"}},
        {"name": "npu-smi", "hostPath": {"path": "/usr/local/sbin/npu-smi", "type": "File"}},
        {"name": "dcmi", "hostPath": {"path": "/usr/local/dcmi", "type": "Directory"}},
        {"name": "ascend-install-info", "hostPath": {"path": "/etc/ascend_install.info", "type": "File"}},
        {"name": "hccl-rootinfo-host", "hostPath": {"path": "/etc/hccl_rootinfo.json", "type": ""}},
        {"name": "dev-log", "hostPath": {"path": "/dev/log", "type": ""}},
        {"name": "hinic-log", "hostPath": {"path": "/var/log/hinic", "type": ""}},
        {"name": "host-lib64", "hostPath": {"path": "/usr/lib64", "type": "Directory"}},
        {"name": "host-usr-bin", "hostPath": {"path": "/usr/bin", "type": "Directory"}},
        {"name": "topo-950", "hostPath": {"path": "/etc/cloud/topo/950", "type": ""}},
        {"name": "infiniband-dev", "hostPath": {"path": "/dev/infiniband", "type": ""}},
        {"name": "infiniband-sys", "hostPath": {"path": "/sys/class/infiniband", "type": ""}},
        {"name": "libibverbs-d", "hostPath": {"path": "/etc/libibverbs.d", "type": ""}},
        {"name": "hiroce5", "hostPath": {"path": "/usr/local/bin/hiroce5", "type": ""}},
        {"name": "hinicadm5", "hostPath": {"path": "/usr/sbin/hinicadm5", "type": ""}},
        {"name": "localtime", "hostPath": {"path": "/etc/localtime", "type": "File"}},
        {"name": "shared-output", "hostPath": {"path": output_host_path, "type": "DirectoryOrCreate"}},
        {"name": "bench-ssh", "secret": {"secretName": ssh_secret_name, "defaultMode": 0o600}},
        {"name": "bench-scripts", "configMap": {"name": scripts_cm_name, "defaultMode": 0o755}},
        {"name": "dshm", "emptyDir": {"medium": "Memory", "sizeLimit": "64Gi"}},
    ]

    resources: Dict[str, Any] = {
        "limits": {npu_resource_name: str(npus_per_node)},
        "requests": {npu_resource_name: str(npus_per_node)},
    }
    if ub_resource_name:
        resources["limits"][ub_resource_name] = str(npus_per_node)
        resources["requests"][ub_resource_name] = str(npus_per_node)

    pod_spec: Dict[str, Any] = {
        "nodeName": node_name,
        "restartPolicy": "Never",
        "hostNetwork": True,
        "hostIPC": True,
        "dnsPolicy": "ClusterFirstWithHostNet",
        "tolerations": [{"operator": "Exists"}],
        "containers": [
            {
                "name": "worker",
                "image": image,
                "imagePullPolicy": "IfNotPresent",
                "command": ["/bin/bash", "/etc/bench-scripts/worker_init.sh"],
                "env": env,
                "resources": resources,
                "securityContext": {"privileged": True, "runAsUser": 0},
                "volumeMounts": volume_mounts,
            }
        ],
        "volumes": volumes,
    }
    if image_pull_secret:
        pod_spec["imagePullSecrets"] = [{"name": image_pull_secret}]

    return {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {
            "name": pod_name,
            "namespace": namespace,
            "labels": {
                "app": "ascend950dt-stress-bench",
                "role": "worker",
                "run-id": run_id,
            },
        },
        "spec": pod_spec,
    }
