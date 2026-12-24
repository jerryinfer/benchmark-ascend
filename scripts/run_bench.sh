#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG_FILE="${REPO_ROOT}/config/bench-config.yaml"
NODES_FILE=""
KUBECONFIG_PATH=""
NAMESPACE=""
COORDINATOR_NODE=""
DRY_RUN="false"
JOB_NAME="ascend950dt-bench-coordinator"
CONFIG_CM="ascend950dt-bench-config"

usage() {
  cat <<'EOF'
Usage: ./scripts/run_bench.sh [options]
  -c, --config <path>          Test config YAML (default: config/bench-config.yaml)
  -n, --nodes <path>           1-column node list file (defaults to nodes_file in config)
      --kubeconfig <path>      Optional kubeconfig path
      --namespace <ns>         Override Kubernetes namespace
      --coordinator-node <ip>  Pin Coordinator Job to a specific nodeName
      --dry-run                Render/validate ConfigMap + Job without applying to cluster
  -h, --help                   Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -c|--config) CONFIG_FILE="$2"; shift 2 ;;
    -n|--nodes) NODES_FILE="$2"; shift 2 ;;
    --kubeconfig) KUBECONFIG_PATH="$2"; shift 2 ;;
    --namespace) NAMESPACE="$2"; shift 2 ;;
    --coordinator-node) COORDINATOR_NODE="$2"; shift 2 ;;
    --dry-run) DRY_RUN="true"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 1 ;;
  esac
done

if [[ ! -f "$CONFIG_FILE" ]]; then
  echo "ERROR: config file not found: $CONFIG_FILE" >&2
  exit 1
fi

KUBECTL=(kubectl)
if [[ -n "$KUBECONFIG_PATH" ]]; then
  KUBECTL+=(--kubeconfig "$KUBECONFIG_PATH")
fi

# Extract namespace, output_dir, nodes_file using pure stdlib Python (no PyYAML required)
META_JSON="$(CONFIG_FILE="$CONFIG_FILE" python3 - <<'PY'
import json, os, re

def strip_comment(line):
    in_sq = in_dq = False
    for i, ch in enumerate(line):
        if ch == "'" and not in_dq:
            in_sq = not in_sq
        elif ch == '"' and not in_sq:
            in_dq = not in_dq
        elif ch == "#" and not in_sq and not in_dq:
            return line[:i]
    return line

def unquote(s):
    s = s.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        return s[1:-1]
    return s

res = {"namespace": "default", "output_dir": "/mnt/sfs_turbo/yace-reports", "nodes_file": ""}
section = ""
topo_nf = ""
with open(os.environ["CONFIG_FILE"], "r", encoding="utf-8") as f:
    for raw in f:
        line = strip_comment(raw).rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        m = re.match(r"^([A-Za-z0-9_]+)\s*:\s*(.*)$", stripped)
        if not m:
            continue
        k, v = m.group(1), unquote(m.group(2))
        if indent == 0:
            section = k if v == "" else ""
            if k in ("namespace", "output_dir", "nodes_file") and v != "":
                res[k] = v
        elif section == "topology" and k == "nodes_file" and v != "":
            topo_nf = v
if not res["nodes_file"] and topo_nf:
    res["nodes_file"] = topo_nf
print(json.dumps(res))
PY
)"

CFG_NS="$(META_JSON="$META_JSON" python3 -c 'import json,os; print(json.loads(os.environ["META_JSON"])["namespace"])')"
OUT_DIR="$(META_JSON="$META_JSON" python3 -c 'import json,os; print(json.loads(os.environ["META_JSON"])["output_dir"])')"
CFG_NF="$(META_JSON="$META_JSON" python3 -c 'import json,os; print(json.loads(os.environ["META_JSON"])["nodes_file"])')"

NS="${NAMESPACE:-$CFG_NS}"

if [[ -z "$NODES_FILE" && -n "$CFG_NF" ]]; then
  if [[ "$CFG_NF" = /* ]]; then
    NODES_FILE="$CFG_NF"
  else
    NODES_FILE="$(dirname "$CONFIG_FILE")/${CFG_NF}"
  fi
fi

CM_ARGS=(--from-file="config.yaml=${CONFIG_FILE}")
if [[ -n "$NODES_FILE" ]]; then
  if [[ ! -f "$NODES_FILE" ]]; then
    echo "ERROR: nodes file not found: $NODES_FILE" >&2
    exit 1
  fi
  CM_ARGS+=(--from-file="nodes.txt=${NODES_FILE}")
fi

ENGINE_YAML="${REPO_ROOT}/deploy/bench-engine.yaml"
JOB_YAML="${REPO_ROOT}/deploy/bench-job.yaml"
if [[ ! -f "$ENGINE_YAML" || ! -f "$JOB_YAML" ]]; then
  echo "ERROR: missing deploy/bench-engine.yaml or deploy/bench-job.yaml (run scripts/render_yaml.py first)" >&2
  exit 1
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

# Patch bench-job.yaml (and bench-engine.yaml if namespace != default) using pure stdlib Python
JOB_YAML="$JOB_YAML" ENGINE_YAML="$ENGINE_YAML" OUT_JOB="${TMP_DIR}/job.yaml" OUT_ENGINE="${TMP_DIR}/engine.yaml" NS="$NS" OUT_DIR="$OUT_DIR" COORD_NODE="$COORDINATOR_NODE" JOB_NAME="$JOB_NAME" python3 - <<'PY'
import os, re

ns = os.environ["NS"]
out_dir = os.environ["OUT_DIR"]
coord_node = os.environ["COORD_NODE"].strip()
job_name = os.environ["JOB_NAME"]

# 1. Patch bench-job.yaml
lines = open(os.environ["JOB_YAML"], "r", encoding="utf-8").read().splitlines()
out = []
in_meta = False
in_shared_vm = False
in_shared_vol = False
has_nodename = False
inserted_nodename = False

for i, line in enumerate(lines):
    s = line.strip()
    indent = len(line) - len(line.lstrip(" "))

    if indent == 0:
        in_meta = (s == "metadata:")
        in_shared_vm = False
        in_shared_vol = False
    elif in_meta and indent == 2 and s.startswith("name:"):
        line = f"  name: {job_name}"
    elif in_meta and indent == 2 and s.startswith("namespace:"):
        line = f"  namespace: {ns}"

    if s == "- name: shared-output":
        if indent == 8:
            in_shared_vm = True
            in_shared_vol = False
        elif indent == 6:
            in_shared_vol = True
            in_shared_vm = False
    elif in_shared_vm and indent <= 8 and s.startswith("- "):
        in_shared_vm = False
    elif in_shared_vol and indent <= 6 and s.startswith("- "):
        in_shared_vol = False

    if in_shared_vm and s.startswith("mountPath:"):
        line = f"{' ' * indent}mountPath: {out_dir}"
    if in_shared_vol and s.startswith("path:"):
        line = f"{' ' * indent}path: {out_dir}"

    if indent == 6 and s.startswith("nodeName:"):
        has_nodename = True
        if coord_node:
            line = f"      nodeName: {coord_node}"

    out.append(line)

    if coord_node and (not has_nodename) and (not inserted_nodename) and indent == 6 and s == "serviceAccountName: ascend950dt-bench-sa":
        out.append(f"      nodeName: {coord_node}")
        inserted_nodename = True

with open(os.environ["OUT_JOB"], "w", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(out) + "\n")

# 2. Patch bench-engine.yaml only if namespace differs from default
eng_raw = open(os.environ["ENGINE_YAML"], "r", encoding="utf-8").read()
if ns != "default":
    eng_lines = []
    for ln in eng_raw.splitlines():
        if re.match(r"^(  |  |  |-)?\s*namespace:\s*default\s*$", ln) or re.match(r"^\s+namespace:\s*default\s*$", ln):
            lead = ln[: len(ln) - len(ln.lstrip(" "))]
            eng_lines.append(f"{lead}namespace: {ns}")
        else:
            eng_lines.append(ln)
    eng_raw = "\n".join(eng_lines) + "\n"
with open(os.environ["OUT_ENGINE"], "w", encoding="utf-8", newline="\n") as f:
    f.write(eng_raw)
PY

echo "[run-bench] namespace=${NS} config=${CONFIG_FILE} nodes=${NODES_FILE:-<auto-discover>} output_dir=${OUT_DIR}"

if [[ "$DRY_RUN" == "true" ]]; then
  echo "=== DRY-RUN: ConfigMap (${CONFIG_CM}) ==="
  "${KUBECTL[@]}" create configmap "$CONFIG_CM" -n "$NS" "${CM_ARGS[@]}" --dry-run=client -o yaml > "${TMP_DIR}/cm.yaml"
  echo "ConfigMap bytes=$(wc -c < "${TMP_DIR}/cm.yaml") keys=$(grep -E '^  [a-zA-Z0-9._-]+:' "${TMP_DIR}/cm.yaml" | tr '\n' ' ')"
  echo "=== DRY-RUN: Job (${JOB_NAME}) ==="
  cat "${TMP_DIR}/job.yaml"
  echo "=== DRY-RUN OK (no cluster writes) ==="
  exit 0
fi

echo "[run-bench] Applying engine manifest: ${ENGINE_YAML} (ns=${NS})"
"${KUBECTL[@]}" apply -f "${TMP_DIR}/engine.yaml"

echo "[run-bench] Updating ConfigMap ${CONFIG_CM} in namespace ${NS}"
"${KUBECTL[@]}" create configmap "$CONFIG_CM" -n "$NS" "${CM_ARGS[@]}" --dry-run=client -o yaml | "${KUBECTL[@]}" apply -f -

echo "[run-bench] Recreating Job ${JOB_NAME} in namespace ${NS}"
"${KUBECTL[@]}" delete job "$JOB_NAME" -n "$NS" --ignore-not-found=true
"${KUBECTL[@]}" apply -f "${TMP_DIR}/job.yaml"

echo "[run-bench] Submitted! Follow logs with:"
echo "  ${KUBECTL[*]} logs -f -n ${NS} job/${JOB_NAME}"
