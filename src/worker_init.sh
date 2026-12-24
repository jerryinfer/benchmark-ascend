#!/bin/bash
set -eo pipefail
trap 'echo "[worker-init][ERR] line=$LINENO cmd=$BASH_COMMAND rc=$?" >&2' ERR

BENCH_SSH_PORT="${BENCH_SSH_PORT:-38987}"
BENCH_BUILD_HCCL="${BENCH_BUILD_HCCL:-true}"
BENCH_BUILD_HIXL="${BENCH_BUILD_HIXL:-true}"
ROCE_SWITCH="${ROCE_SWITCH:-false}"
BENCH_WORK_DIR="${BENCH_WORK_DIR:-/tmp/bench-worker}"
INSTALL_DIR="${INSTALL_DIR:-/usr/local/Ascend/ascend-toolkit/latest}"
SCRIPTS_DIR="/etc/bench-scripts"
SSH_SECRET_DIR="/etc/bench-ssh"

mkdir -p "${BENCH_WORK_DIR}" /root/ascend-stress/logs

log() {
  echo "[worker-init][$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

log "Starting worker bootstrap on $(hostname), ssh_port=${BENCH_SSH_PORT}, build_hccl=${BENCH_BUILD_HCCL}, build_hixl=${BENCH_BUILD_HIXL}, roce_switch=${ROCE_SWITCH}"

# 1. Host libraries compatibility (URMA / UMMU / IB / libnuma)
if [ -d /host-lib64 ]; then
  for pattern in "libnl-3.so*" "libnl-genl-3.so*" "libnl-route-3.so*" "liburma_common.so*" "liburma.so*" "libummu.so*" "libibverbs.so*" "librdmacm.so*" "libhrn5-rdmav34.so*" "libibv_extend.so*" "libnuma.so*"; do
    for src in /host-lib64/${pattern}; do
      [ -e "$src" ] || continue
      base="$(basename "$src")"
      if [ ! -e "/usr/lib64/${base}" ]; then
        ln -sf "$src" "/usr/lib64/${base}" || true
      fi
    done
  done
  for d in urma libibverbs; do
    if [ -d "/host-lib64/${d}" ] && [ ! -e "/usr/lib64/${d}" ]; then
      ln -sf "/host-lib64/${d}" "/usr/lib64/${d}" || true
    fi
  done
fi

if [ -x /host-usr-bin/numactl ] && [ ! -x /usr/bin/numactl ]; then
  ln -sf /host-usr-bin/numactl /usr/bin/numactl || true
fi
if [ -x /host-usr-bin/hccn_tool ] && [ ! -x /usr/bin/hccn_tool ]; then
  ln -sf /host-usr-bin/hccn_tool /usr/bin/hccn_tool || true
fi

# 2. Configure SSH keys from mounted Secret
mkdir -p /root/.ssh /etc/ssh /run/sshd
cp -f "${SSH_SECRET_DIR}/id_rsa" /root/.ssh/id_rsa
cp -f "${SSH_SECRET_DIR}/id_rsa.pub" /root/.ssh/id_rsa.pub
cp -f "${SSH_SECRET_DIR}/id_rsa.pub" /root/.ssh/authorized_keys
chmod 700 /root/.ssh
chmod 600 /root/.ssh/id_rsa
chmod 644 /root/.ssh/id_rsa.pub /root/.ssh/authorized_keys
cat > /root/.ssh/config <<EOF
Host *
    StrictHostKeyChecking no
    UserKnownHostsFile /dev/null
    ConnectTimeout 15
    ServerAliveInterval 30
    ServerAliveCountMax 5
    Port ${BENCH_SSH_PORT}
EOF
chmod 600 /root/.ssh/config

# 3. Configure and start sshd on dedicated port
ssh-keygen -A >/dev/null 2>&1 || true
chmod 600 /etc/ssh/*_key 2>/dev/null || true
chmod 644 /etc/ssh/*_key.pub 2>/dev/null || true

SSHD_CFG="/etc/ssh/sshd_config_bench"
cat > "${SSHD_CFG}" <<EOF
Port ${BENCH_SSH_PORT}
AddressFamily inet
ListenAddress 0.0.0.0
PermitRootLogin yes
PubkeyAuthentication yes
PasswordAuthentication no
AuthorizedKeysFile /root/.ssh/authorized_keys
StrictModes no
PidFile /run/sshd_bench.pid
Subsystem sftp /usr/lib/openssh/sftp-server
UsePAM no
EOF

# Write a clean profile env script so non-interactive SSH sessions inherit CANN/MPI/URMA paths
cat > /etc/bench_env.sh <<EOF
export INSTALL_DIR=${INSTALL_DIR}
export PATH=/usr/local/openmpi/bin:/usr/local/Ascend/driver/tools:/usr/local/Ascend/toolbox/latest/Ascend-DMI/bin:\${INSTALL_DIR}/bin:/home/ma-user/anaconda3/envs/PyTorch-2.10.0/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export LD_LIBRARY_PATH=/usr/local/openmpi/lib:/usr/local/dcmi:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64:\${INSTALL_DIR}/lib64:/usr/lib64:/opt/npu-support:\${LD_LIBRARY_PATH:-}
if [ -f \${INSTALL_DIR}/set_env.sh ]; then source \${INSTALL_DIR}/set_env.sh >/dev/null 2>&1 || true; fi
export ASCEND_HOME_PATH=\${INSTALL_DIR}
EOF
if ! grep -q "source /etc/bench_env.sh" /root/.bashrc 2>/dev/null; then
  echo "source /etc/bench_env.sh" >> /root/.bashrc
fi

pkill -f "sshd_config_bench" 2>/dev/null || true
sleep 1
/usr/sbin/sshd -f "${SSHD_CFG}" -E "${BENCH_WORK_DIR}/sshd.log"
for i in $(seq 1 10); do
  if ss -tln 2>/dev/null | grep -qE "0\.0\.0\.0:${BENCH_SSH_PORT}\b"; then
    log "sshd listening on 0.0.0.0:${BENCH_SSH_PORT}"
    break
  fi
  sleep 1
done

# 4. System tuning (best effort)
sysctl -w net.ipv4.ip_local_reserved_ports="38887-38999,60000-60500" >/dev/null 2>&1 || true
ulimit -n 1048576 >/dev/null 2>&1 || true
ulimit -l unlimited >/dev/null 2>&1 || true

# 5. Prepare /etc/hccl_rootinfo.json
if [ "${ROCE_SWITCH}" = "true" ]; then
  SRC_RI="/etc/hccl_rootinfo.json.host"
  [ -s "${SRC_RI}" ] || SRC_RI="/etc/hccl_rootinfo.json"
  if [ -s "${SRC_RI}" ]; then
    log "Generating RoCE rootinfo from ${SRC_RI}"
    jq 'del(.rank_list[].level_list[] | select(.net_layer == 1))' "${SRC_RI}" > /tmp/hccl_rootinfo_roce.json
    if [ -w /etc/hccl_rootinfo.json ] && ! [ "${SRC_RI}" -ef /etc/hccl_rootinfo.json ]; then
      cp -f /tmp/hccl_rootinfo_roce.json /etc/hccl_rootinfo.json || true
    fi
  fi
elif [ -s /etc/hccl_rootinfo.json ]; then
  log "Using existing /etc/hccl_rootinfo.json"
elif command -v mindcluster-tools >/dev/null 2>&1; then
  log "Generating /etc/hccl_rootinfo.json via mindcluster-tools"
  if ! mindcluster-tools rootinfo --output /etc/hccl_rootinfo.json > "${BENCH_WORK_DIR}/rootinfo.log" 2>&1; then
    log "WARN: mindcluster-tools failed, falling back to /etc/hccl_rootinfo.json.host if available"
    if [ -s /etc/hccl_rootinfo.json.host ] && ! [ /etc/hccl_rootinfo.json.host -ef /etc/hccl_rootinfo.json ]; then
      cp -f /etc/hccl_rootinfo.json.host /etc/hccl_rootinfo.json || true
    fi
  fi
elif [ -s /etc/hccl_rootinfo.json.host ] && ! [ /etc/hccl_rootinfo.json.host -ef /etc/hccl_rootinfo.json ]; then
  cp -f /etc/hccl_rootinfo.json.host /etc/hccl_rootinfo.json || true
fi

source /etc/bench_env.sh

# 6. Build hccl_test (via /opt/by.sh) + custom sendrecv_test
HCCL_BUILD_OK="skipped"
SENDRECV_OK="skipped"
if [ "${BENCH_BUILD_HCCL}" = "true" ]; then
  log "Building hccl_test via /opt/by.sh ..."
  HCCL_DIR="${INSTALL_DIR}/tools/hccl_test"
  if bash /opt/by.sh > "${BENCH_WORK_DIR}/hccl_build.log" 2>&1; then
    HCCL_BUILD_OK="ok"
    log "hccl_test built successfully."
  else
    HCCL_BUILD_OK="failed"
    log "ERROR: /opt/by.sh failed, check ${BENCH_WORK_DIR}/hccl_build.log"
    tail -n 30 "${BENCH_WORK_DIR}/hccl_build.log" || true
  fi

  if [ -f "${SCRIPTS_DIR}/hccl_sendrecv_rootinfo_test.h" ] && [ -f "${SCRIPTS_DIR}/hccl_sendrecv_rootinfo_test.cc" ]; then
    log "Building sendrecv_test ..."
    cp -f "${SCRIPTS_DIR}/hccl_sendrecv_rootinfo_test.h" "${HCCL_DIR}/opbase_test/"
    cp -f "${SCRIPTS_DIR}/hccl_sendrecv_rootinfo_test.cc" "${HCCL_DIR}/opbase_test/"
    (
      cd "${HCCL_DIR}"
      mkdir -p bin
      g++ -std=c++11 -Werror -fstack-protector-strong -fPIE -pie -O2 -s \
        -Wl,-z,relro -Wl,-z,now -Wl,-z,noexecstack -Wl,--copy-dt-needed-entries \
        ./common/src/*.cc ./opbase_test/hccl_sendrecv_rootinfo_test.cc \
        -I./common/src -I./opbase_test -I"${INSTALL_DIR}/include" -I/usr/local/openmpi/include \
        -o bin/sendrecv_test \
        -L"${INSTALL_DIR}/lib64" -lhccl -lhcomm -lacl_rt -lmsprofiler \
        -L/usr/local/openmpi/lib -lmpi
    ) > "${BENCH_WORK_DIR}/sendrecv_build.log" 2>&1 && SENDRECV_OK="ok" || {
      SENDRECV_OK="failed"
      log "ERROR: sendrecv_test build failed, check ${BENCH_WORK_DIR}/sendrecv_build.log"
      cat "${BENCH_WORK_DIR}/sendrecv_build.log" || true
    }
    log "sendrecv_test build status: ${SENDRECV_OK}"
  fi
fi

# 7. Build hixl_comm_bench & replace CANN libcann_hixl.so
HIXL_BUILD_OK="skipped"
HIXL_SO_REPLACED="false"
HIXL_SO_SHA=""
HIXL_SO_LDD=""
HIXL_BIN="/opt/hixl_benchmark/hixl_benchmark_20261121/hixl/build/benchmarks/comm_benchmark/hixl_comm_bench"
if [ "${BENCH_BUILD_HIXL}" = "true" ]; then
  if [ -x "${HIXL_BIN}" ]; then
    HIXL_BUILD_OK="ok"
    log "hixl_comm_bench already exists."
  else
    log "Building hixl_comm_bench ..."
    (
      cd /opt/hixl_benchmark/hixl_benchmark_20261121/hixl
      export LD_LIBRARY_PATH=/usr/lib64:${LD_LIBRARY_PATH:-}
      bash build.sh --cann_3rd_lib_path=/opt/hixl_benchmark/hixl_benchmark_20261121/hixl_source --examples
    ) > "${BENCH_WORK_DIR}/hixl_build.log" 2>&1 && [ -x "${HIXL_BIN}" ] && HIXL_BUILD_OK="ok" || {
      HIXL_BUILD_OK="failed"
      log "ERROR: hixl_comm_bench build failed, check ${BENCH_WORK_DIR}/hixl_build.log"
      tail -n 30 "${BENCH_WORK_DIR}/hixl_build.log" || true
    }
    log "hixl_comm_bench build status: ${HIXL_BUILD_OK}"
  fi

  HIXL_SO="$(find /opt/hixl_benchmark -path '*/hixl/build/src/hixl/libcann_hixl.so' 2>/dev/null | head -n 1 || true)"
  if [ -n "${HIXL_SO}" ] && [ -f "${HIXL_SO}" ]; then
    NEW_SHA="$(sha256sum "${HIXL_SO}" | awk '{print $1}')"
    HIXL_SO_SHA="${NEW_SHA}"
    REPLACED_ANY=0
    for dst in /usr/local/Ascend/cann-9.2.0/aarch64-linux/lib64/libcann_hixl.so /usr/local/Ascend/cann-*/aarch64-linux/lib64/libcann_hixl.so "${INSTALL_DIR}/aarch64-linux/lib64/libcann_hixl.so" "${INSTALL_DIR}/lib64/libcann_hixl.so"; do
      [ -e "${dst}" ] || continue
      if [ "${HIXL_SO}" -ef "${dst}" ]; then
        REPLACED_ANY=1
        continue
      fi
      DST_SHA="$(sha256sum "${dst}" | awk '{print $1}')"
      if [ "${DST_SHA}" != "${NEW_SHA}" ]; then
        cp -f "${HIXL_SO}" "${dst}"
        log "Replaced ${dst} with ${HIXL_SO} (sha256=${NEW_SHA})"
      fi
      REPLACED_ANY=1
    done
    if [ "${REPLACED_ANY}" = "1" ]; then
      HIXL_SO_REPLACED="true"
    fi
    HIXL_SO_DIR="$(dirname "${HIXL_SO}")"
    if ! grep -qF "${HIXL_SO_DIR}" /etc/bench_env.sh 2>/dev/null; then
      echo "export LD_LIBRARY_PATH=${HIXL_SO_DIR}:\${LD_LIBRARY_PATH:-}" >> /etc/bench_env.sh
    fi
    source /etc/bench_env.sh
    if [ -x "${HIXL_BIN}" ]; then
      HIXL_SO_LDD="$(ldd "${HIXL_BIN}" 2>/dev/null | awk '/libcann_hixl\.so/{print $3; exit}' || true)"
    fi
    log "libcann_hixl.so active: ${HIXL_SO} (replaced=${HIXL_SO_REPLACED}, sha256=${NEW_SHA})"
    log "ldd libcann_hixl.so => ${HIXL_SO_LDD}"
  else
    log "WARN: newly built libcann_hixl.so not found under /opt/hixl_benchmark"
  fi
fi

# 8. Detect default interface & IP + CPU/NUMA topology
DEF_IF="$(ip route | awk '/^default/ && !seen {print $5; seen=1}')"
DEF_IP="$(ip -4 addr show "${DEF_IF}" | awk '/inet / && !seen {sub(/\/.*/, "", $2); print $2; seen=1}')"
NUMACTL_AVAIL="false"
command -v numactl >/dev/null 2>&1 && NUMACTL_AVAIL="true"

NPU_TOPO_FILE="${BENCH_WORK_DIR}/npu_topo.txt"
NUMA_INFO_FILE="${BENCH_WORK_DIR}/numa_info.txt"
rm -f "${NPU_TOPO_FILE}" "${NUMA_INFO_FILE}"
npu-smi info -t topo > "${NPU_TOPO_FILE}" 2>/dev/null || true
if [ "${NUMACTL_AVAIL}" = "true" ]; then
  numactl --hardware > "${NUMA_INFO_FILE}" 2>/dev/null || true
fi
if [ ! -s "${NUMA_INFO_FILE}" ]; then
  for d in /sys/devices/system/node/node[0-9]*; do
    [ -f "${d}/cpulist" ] && echo "$(basename "${d}"):$(cat "${d}/cpulist")" >> "${NUMA_INFO_FILE}"
  done
fi
NPU_TOPO_JSON="$(NPU_TOPO_FILE="${NPU_TOPO_FILE}" NUMA_INFO_FILE="${NUMA_INFO_FILE}" python3 - <<'PY' 2>/dev/null || echo '{}'
import json, os, re

def expand(spec):
    out = set()
    s = (spec or "").strip()
    if not s or s.upper() == "NA":
        return out
    for tok in re.split(r"[\s,]+", s):
        if not tok:
            continue
        if "-" in tok:
            a, b = tok.split("-", 1)
            if a.isdigit() and b.isdigit() and int(a) <= int(b):
                out.update(range(int(a), int(b) + 1))
        elif tok.isdigit():
            out.add(int(tok))
    return out

numa_map = {}
numa_file = os.environ.get("NUMA_INFO_FILE", "")
if numa_file and os.path.isfile(numa_file):
    with open(numa_file, "r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            m = re.match(r"^node\s+(\d+)\s+cpus:\s*(.*)$", line, re.I) or re.match(r"^node(\d+)\s*:\s*(.*)$", line, re.I)
            if m:
                cs = expand(m.group(2))
                if cs:
                    numa_map[int(m.group(1))] = cs

res = {}
topo_file = os.environ.get("NPU_TOPO_FILE", "")
if topo_file and os.path.isfile(topo_file):
    with open(topo_file, "r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            m = re.match(r"^NPU(\d+)\s+", line, re.I)
            if not m:
                continue
            toks = line.split()
            if len(toks) < 2:
                continue
            aff = toks[-1].strip()
            if not re.match(r"^[0-9][0-9,\-]*$", aff):
                continue
            ac = expand(aff)
            if not ac:
                continue
            nns = [str(nid) for nid in sorted(numa_map) if ac & numa_map[nid]]
            res[str(int(m.group(1)))] = {"cpu_affinity": aff, "numa_nodes": ",".join(nns)}
print(json.dumps(res, separators=(",", ":")))
PY
)"
[ -n "${NPU_TOPO_JSON}" ] || NPU_TOPO_JSON="{}"

cat > /tmp/worker_ready <<EOF
{
  "hostname": "$(hostname)",
  "default_iface": "${DEF_IF}",
  "ip": "${DEF_IP}",
  "ssh_port": ${BENCH_SSH_PORT},
  "hccl_build": "${HCCL_BUILD_OK}",
  "sendrecv_build": "${SENDRECV_OK}",
  "hixl_build": "${HIXL_BUILD_OK}",
  "hixl_so_replaced": ${HIXL_SO_REPLACED},
  "hixl_so_sha256": "${HIXL_SO_SHA}",
  "hixl_so_ldd": "${HIXL_SO_LDD}",
  "numactl": ${NUMACTL_AVAIL},
  "npu_topo": ${NPU_TOPO_JSON},
  "ready_time": "$(date -Iseconds)"
}
EOF

log "Worker READY: $(cat /tmp/worker_ready)"
exec sleep infinity
