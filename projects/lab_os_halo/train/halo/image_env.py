"""Restore safe image settings omitted by the RunPod SSH environment."""

import json
import os
import sys
from pathlib import Path

# Config.Env names of the pinned Halo image that the runner omits. PID 1 can
# also carry pod credentials, so use exact names, not unrestricted prefixes.
# PYTHONPATH is excluded because /workspace shadows the staged Halo source.
IMAGE_ENV_NAMES = frozenset(
    """
    AWS_OFI_NCCL_VERSION COCOAPI_VERSION CUBLASMP_VERSION CUBLAS_VERSION CUDLA_VERSION
    CUDNN_FRONTEND_VERSION CUDNN_VERSION CUFFT_VERSION CUFILE_VERSION CURAND_VERSION
    CUSOLVER_VERSION CUSPARSELT_VERSION CUSPARSE_VERSION CUTE_DSL_ENABLE_TVM_FFI
    CUTILE_PYTHON_VERSION DALI_BUILD DALI_URL_SUFFIX DALI_VERSION DOCA_VERSION EFA_VERSION
    EP_SUPPRESS_NCCL_CHECK FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED GDRCOPY_VERSION
    HF_HUB_DISABLE_TELEMETRY HF_XET_HIGH_PERFORMANCE HPCX_VERSION JUPYTER_PORT LC_ALL
    LIBRARY_PATH MAXSMVER MODEL_OPT_VERSION MOFED_VERSION NCCL_DEBUG NCCL_IB_DISABLE
    NCCL_IB_HCA NCCL_NET_GDR_LEVEL NCCL_P2P_LEVEL NCCL_VERSION NIXL_VERSION NPP_VERSION
    NSIGHT_COMPUTE_VERSION NSIGHT_SYSTEMS_VERSION NVFATBIN_VERSION NVFUSER_BUILD_VERSION
    NVFUSER_VERSION NVJITLINK_VERSION NVJPEG_VERSION NVPL_LAPACK_MATH_MODE
    NVPTXCOMPILER_VERSION NVRX_VERSION NVSHMEM_VERSION NVVM_VERSION OMPI_MCA_coll_hcoll_enable
    OPAL_PREFIX OPENMPI_VERSION OPENUCX_VERSION PIP_BREAK_SYSTEM_PACKAGES PIP_CONSTRAINT
    PIP_DEFAULT_TIMEOUT POLYGRAPHY_VERSION PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION
    PYTHONDONTWRITEBYTECODE PYTHONIOENCODING PYTHONUNBUFFERED PYTORCH_BUILD_NUMBER
    PYTORCH_BUILD_VERSION PYTORCH_HOME PYTORCH_VERSION RDMACORE_VERSION TENSORBOARD_PORT
    TOKENIZERS_PARALLELISM TORCHAO_BUILD_VERSION TORCHINDUCTOR_LOOP_ORDERING_AFTER_FUSION
    TORCHTITAN_BUILD_VERSION TORCH_ALLOW_TF32_CUBLAS_OVERRIDE TORCH_CUDA_ARCH_LIST
    TORCH_NCCL_USE_COMM_NONBLOCKING TRANSFORMERS_NO_ADVISORY_WARNINGS
    TRANSFORMER_ENGINE_VERSION TRITON_CUDACRT_PATH TRITON_CUDART_PATH TRITON_CUOBJDUMP_PATH
    TRITON_CUPTI_INCLUDE_PATH TRITON_CUPTI_LIB_PATH TRITON_NVDISASM_PATH TRITON_PTXAS_PATH
    TRTOSS_VERSION TRT_VERSION TZ UCC_CL_BASIC_TLS UCC_EC_CUDA_EXEC_NUM_THREADS
    UV_BREAK_SYSTEM_PACKAGES UV_CACHE_DIR UV_LINK_MODE UV_SYSTEM_PYTHON _CUDA_COMPAT_PATH
    """.split()  # noqa: SIM905 - grouped image settings are easier to audit
)


def restore_image_env(environ, process_environ: bytes) -> list[str]:
    restored = []
    for entry in process_environ.split(b"\0"):
        key, separator, value = entry.partition(b"=")
        if not separator:
            continue
        name = os.fsdecode(key)
        if name in IMAGE_ENV_NAMES and name not in environ:
            environ[name] = os.fsdecode(value)
            restored.append(name)
    return sorted(restored)


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("image_env.py requires a command")
    process_env = Path("/proc/1/environ")
    if sys.platform != "linux" and not process_env.exists():
        restored = []
    else:
        try:
            process_environ = process_env.read_bytes()
        except PermissionError:
            print("Image environment unavailable: /proc/1/environ is unreadable", file=sys.stderr)
            restored = []
        else:
            restored = restore_image_env(os.environ, process_environ)
            if os.environ.get("EP_SUPPRESS_NCCL_CHECK") != "1":
                raise SystemExit("EP_SUPPRESS_NCCL_CHECK=1 is missing from the image environment")
    compiler = os.environ.get("TRITON_PTXAS_PATH")
    if compiler is not None and (not Path(compiler).is_file() or not os.access(compiler, os.X_OK)):
        raise SystemExit("TRITON_PTXAS_PATH must name an executable file (exit 1)")
    print(json.dumps({"image_environment_restored_names": restored}), flush=True)
    os.execvp(sys.argv[1], sys.argv[1:])


if __name__ == "__main__":
    main()
