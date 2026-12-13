#!/usr/bin/env bash
set -euo pipefail

printf '%s\n' 'All instruments, data and replays are simulated. No real hardware was used.'
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    printf '%s\n' 'Usage: bash projects/lab_os_halo/demo/launch.sh --seed N [--instrument all|NAME] [--cast FILE]' \
        'PORT (8000), READY_TIMEOUT (1800 seconds), PYTHON (python) and SERVER_LOG are optional.'
    exit 0
fi

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$here/../../.."
python=${PYTHON:-python}
port=${PORT:-8000}
ready_timeout=${READY_TIMEOUT:-1800}
if [[ ! $ready_timeout =~ ^[1-9][0-9]{0,4}$ ]]; then
    echo 'READY_TIMEOUT must be a positive number of seconds.' >&2
    exit 2
fi
command -v vllm >/dev/null
command -v curl >/dev/null
command -v setsid >/dev/null
"$python" -B - "$port" <<'PY'
import socket
import sys

try:
    with socket.socket() as port:
        port.bind(("127.0.0.1", int(sys.argv[1])))
        if int(sys.argv[1]) == 0:
            raise ValueError("port must be nonzero")
except (OSError, OverflowError, ValueError):
    sys.exit("Choose an unused loopback PORT in 1..65535.")
PY

url="http://127.0.0.1:$port"
log=${SERVER_LOG:-}
remove_log=0
if [[ -z $log ]]; then
    log=$(mktemp "${TMPDIR:-/tmp}/lab-console-server.XXXXXXXX")
    remove_log=1
fi
unset ADAPTER HF_TOKEN HUGGINGFACE_HUB_TOKEN HUGGING_FACE_HUB_TOKEN VLLM_API_KEY
export HF_ENDPOINT=https://huggingface.co HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1
export VLLM_NO_USAGE_STATS=1
model=labos-halo/gemma-4-26b-a4b-lab-os-merged
revision=c49843852322be6d949a8776e828b69ac75f7274
setsid vllm serve "$model" --revision "$revision" --tokenizer-revision "$revision" \
    --served-model-name labos --host 127.0.0.1 --port "$port" --dtype bfloat16 \
    --tensor-parallel-size 1 --max-model-len 65536 --max-num-seqs 1 \
    --gpu-memory-utilization 0.92 --enforce-eager \
    --limit-mm-per-prompt '{"image":60,"video":0,"audio":0}' --skip-mm-profiling \
    --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4 \
    --generation-config vllm --uvicorn-log-level warning >"$log" 2>&1 &
server=$!
client=

cleanup() {
    local status=$? server_status=0
    trap - EXIT INT TERM
    if [[ -n $client ]]; then
        kill -TERM "$client" 2>/dev/null || true
    fi
    if kill -TERM -- "-$server" 2>/dev/null; then
        for _ in {1..20}; do
            kill -0 -- "-$server" 2>/dev/null || break
            sleep 0.25
        done
        kill -KILL -- "-$server" 2>/dev/null || true
    else
        kill -TERM "$server" 2>/dev/null || true
    fi
    wait "$server" || server_status=$?
    if (( remove_log && status == 0 )); then
        rm -- "$log"
    else
        printf 'Server exit: %s. Diagnostic log: %s\n' "$server_status" "$log" >&2
    fi
    exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

printf 'Waiting for the pinned merged model at %s ...\n' "$url"
started=$SECONDS
until curl --noproxy '*' --fail --silent --max-time 2 "$url/health" >/dev/null; do
    if ! kill -0 "$server" 2>/dev/null; then
        echo 'The server exited before it became ready.' >&2
        exit 1
    fi
    if (( SECONDS - started >= ready_timeout )); then
        echo 'Timed out waiting for the server to become ready.' >&2
        exit 1
    fi
    sleep 2
done
"$python" -B -m projects.lab_os_halo.demo live "$@" --endpoint "$url" --model labos &
client=$!
status=0
wait "$client" || status=$?
client=
printf 'Console exit: %s\n' "$status"
exit "$status"
