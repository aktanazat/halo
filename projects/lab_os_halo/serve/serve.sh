#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf '%s\n' 'Usage: ENGINE=vllm|sglang MODEL=/path/to/checkpoint bash serve.sh [--dry-run]'
}
case "${1:-}" in
    --help|-h) usage; exit 0 ;;
    --dry-run) [[ $# == 1 ]] || { usage >&2; exit 2; } ;;
    '') [[ $# == 0 ]] || { usage >&2; exit 2; } ;;
    *) usage >&2; exit 2 ;;
esac

model=${MODEL:-google/gemma-4-26B-A4B-it}
revision=${REVISION-}
if [[ -z $revision && $model == google/gemma-4-26B-A4B-it ]]; then
    revision=4d7ae4984b7db7de8f8457170b3f1a419ee76d52
fi

engine=${ENGINE:-vllm}
case "$engine" in
    vllm)
        cmd=(vllm serve "$model"
            --host 127.0.0.1 --port "${PORT:-8000}" --dtype bfloat16
            --tensor-parallel-size "${TP:-1}" --max-model-len "${MAX_LEN:-65536}"
            --max-num-seqs "${MAX_NUM_SEQS:-8}" --gpu-memory-utilization "${GPU_UTIL:-0.90}"
            --limit-mm-per-prompt '{"image":60,"video":0,"audio":0}'
            --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4
            --default-chat-template-kwargs '{"enable_thinking":false,"preserve_thinking":false}'
            --enable-prompt-tokens-details --generation-config vllm)

        if [[ -n $revision ]]; then
            cmd+=(--revision "$revision" --tokenizer-revision "$revision")
        fi
        if [[ -n ${ADAPTER:-} ]]; then
            cmd+=(--served-model-name base --enable-lora --max-lora-rank 16 --lora-modules "labos=$ADAPTER")
        else
            cmd+=(--served-model-name labos base)
        fi
        case "${PREFIX_CACHE:-1}" in
            1) cmd+=(--enable-prefix-caching) ;;
            0) cmd+=(--no-enable-prefix-caching) ;;
            *) echo 'PREFIX_CACHE must be 1 or 0' >&2; exit 2 ;;
        esac
        ;;
    sglang)
        if [[ -n ${ADAPTER:-} ]]; then
            echo 'SGLang 0.5.22 does not load the Lab OS EP expert LoRA format. Unset ADAPTER and set MODEL to a verified merged checkpoint.' >&2
            exit 2
        fi
        cmd=(sglang serve --model-path "$model" --served-model-name labos
            --host 127.0.0.1 --port "${PORT:-8000}" --dtype bfloat16
            --tp-size "${TP:-1}" --context-length "${MAX_LEN:-65536}"
            --max-running-requests "${MAX_NUM_SEQS:-8}" --mem-fraction-static "${GPU_UTIL:-0.90}"
            --enable-multimodal --limit-mm-data-per-request '{"image":60,"video":0,"audio":0}'
            --tool-call-parser gemma4 --reasoning-parser gemma4
            --default-chat-template-kwargs '{"enable_thinking":false,"preserve_thinking":false}'
            --enable-cache-report --sampling-defaults openai)

        if [[ -n $revision ]]; then
            cmd+=(--revision "$revision")
        fi
        case "${PREFIX_CACHE:-1}" in
            1) ;;  # RadixAttention is enabled by default.
            0) cmd+=(--disable-radix-cache) ;;
            *) echo 'PREFIX_CACHE must be 1 or 0' >&2; exit 2 ;;
        esac
        ;;
    *) echo 'ENGINE must be vllm or sglang' >&2; exit 2 ;;
esac
case "${QUANT:-none}" in
    none) ;;
    fp8) cmd+=(--quantization fp8) ;;
    *) echo 'QUANT must be none or fp8' >&2; exit 2 ;;
esac
case "$engine:${SPEC:-none}" in
    *:none) ;;
    vllm:ngram) cmd+=(--speculative-config '{"method":"ngram","num_speculative_tokens":4,"prompt_lookup_max":4}') ;;
    sglang:ngram) echo 'ENGINE=sglang requires SPEC=none; this launcher only configures n-gram speculation for vLLM.' >&2; exit 2 ;;
    *) echo 'SPEC must be none or ngram' >&2; exit 2 ;;
esac

printf '%q ' "${cmd[@]}"
printf '\n'
if [[ ${1:-} != --dry-run ]]; then
    exec "${cmd[@]}"
fi
