#!/usr/bin/env bash
# 环境自检（约 15 秒，不加载模型、不构造仿真环境）
#
#   bash doctor.sh
#
# 需要更硬一点的验证（真的构造一个 LIBERO 环境并 step 一次）：bash verify_env.sh

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$ROOT/envs/openvla/bin/python"

if [ ! -x "$PY" ]; then
  echo "✗ 没有 ${PY}，先跑: bash setup.sh"
  exit 1
fi

export PYTHONNOUSERSITE=1
export PYTHONPATH="$ROOT/LIBERO"
export LIBERO_CONFIG_PATH="$ROOT/.libero"

"$PY" - "$ROOT" <<'PY'
import inspect, os, sys

root = sys.argv[1]
bad, warn = [], []

def ver(mod):
    try:
        m = __import__(mod)
    except Exception as e:
        bad.append(f"{mod}: {e}")
        return None
    return getattr(m, "__version__", "?")

print(f"interpreter  {sys.executable}")
if not sys.executable.startswith(os.path.join(root, "envs")):
    bad.append(f"解释器不是 {root}/envs/openvla 里的 python")

# 需要精确匹配的版本：都是踩过坑的位置，见 setup.sh 注释
expect = {
    "torch": "2.2.0",
    "tensorflow": "2.15.0",
    "tensorboard": "2.15.2",
    "tensorflow_metadata": "1.17.0",
    "protobuf": "4.21.6",
    "numpy": "1.26.4",
    "robosuite": "1.4.1",
    "mujoco": "3.9.0",
    "bddl": "1.0.1",
    "numba": "0.59.1",
    "future": "0.18.2",
}
for mod, want in expect.items():
    got = "4.21.6" if mod == "protobuf" else ver(mod)
    if mod == "torch" and got:
        got = got.split("+")[0]   # PyPI 的 Linux wheel 是 2.2.0+cu121
    if got is None:
        continue
    flag = "ok " if got == want else "! "
    print(f"{flag}{mod:<22}{got}")
    if got != want:
        bad.append(f"{mod} {got} != {want}")

try:
    import torch
    if not torch.cuda.is_available():
        bad.append("CUDA 不可用")
    else:
        cap = torch.cuda.get_device_capability(0)
        print(f"ok gpu                  {torch.cuda.get_device_name(0)} sm_{cap[0]}{cap[1]}")
        if not torch.cuda.is_bf16_supported():
            bad.append(f"GPU 不支持 bf16（算力 {cap}，需要 sm_80+）")
except Exception:
    pass

# VLA-Cache 的缓存逻辑改在 fork 版 transformers 的 DynamicCache 里，
# 装成官方版不会报错，只会静默失效 —— 所以必须查源码。
try:
    import transformers
    from transformers.cache_utils import DynamicCache
    print(f"ok transformers        {transformers.__version__}")
    if "cache_position" not in inspect.getsource(DynamicCache):
        bad.append(f"transformers {transformers.__version__} 不是 vla-cache fork")
except Exception as e:
    bad.append(f"transformers: {e}")

for mod in ("draccus", "peft", "timm", "tensorflow_datasets", "dlimp", "wandb",
            "skimage", "imageio", "h5py"):
    v = ver(mod)
    if v is not None:
        print(f"ok {mod:<22}{v}")

libero = os.path.join(root, "LIBERO")
if not os.path.isdir(libero):
    bad.append(f"缺少 LIBERO 目录 {libero}")
cfg = os.path.join(root, ".libero", "config.yaml")
if not os.path.isfile(cfg):
    bad.append(f"缺少 LIBERO 配置 {cfg}（跑 setup.sh 第 7 步，或设 LIBERO_CONFIG_PATH）")
else:
    print(f"ok LIBERO_CONFIG_PATH  {os.environ.get('LIBERO_CONFIG_PATH', '未设置')}")

ckpt = os.path.join(root, "src/openvla/checkpoints/openvla-7b-finetuned-libero-spatial")
if os.path.isdir(ckpt):
    size = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(ckpt) for f in fs) / 2**30
    print(f"ok checkpoint          {size:.1f} GiB")
    if size < 13:
        warn.append(f"checkpoint 只有 {size:.1f} GiB，约需 15 GiB，可能没下完")
else:
    warn.append("checkpoint 未下载: python vla_cache_scripts/download_model_local.py "
                "--model_id openvla/openvla-7b-finetuned-libero-spatial")

for w in warn:
    print(f"! {w}")
if bad:
    print("\n环境检查未通过:")
    for b in bad:
        print(f"  ✗ {b}")
    sys.exit(1)
print("\n环境检查通过")
PY
