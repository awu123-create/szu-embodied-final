#!/usr/bin/env bash
# 环境自检：不通过就 exit 1
#
#   bash doctor.sh
#
# 检查的就是这次踩坑的那几项：解释器是不是环境里的、torch 版本、bf16 支持、
# transformers 是不是 vla-cache 的 fork、LIBERO 依赖在不在、checkpoint 有没有。

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$ROOT/envs/openvla/bin/python"

if [ ! -x "$PY" ]; then
  echo "✗ 没有 ${PY}，先跑: bash setup.sh"
  exit 1
fi

export PYTHONNOUSERSITE=1
export PYTHONPATH="$ROOT/LIBERO"   # 不继承外部 PYTHONPATH，防止 pyenv/系统包混进来

"$PY" - "$ROOT" <<'PY'
import inspect, os, sys

root = sys.argv[1]
bad, warn = [], []

print(f"interpreter  {sys.executable}")
if not sys.executable.startswith(os.path.join(root, "envs")):
    bad.append(f"解释器不是 {root}/envs/openvla 里的 python")

try:
    import torch
    print(f"torch        {torch.__version__}")
    if not torch.__version__.startswith("2.2.0"):
        bad.append(f"torch {torch.__version__} 应为 2.2.0（LIBERO 装依赖时被顶掉过，重跑 pip install -e src/openvla）")
    if not torch.cuda.is_available():
        bad.append("CUDA 不可用")
    else:
        cap = torch.cuda.get_device_capability(0)
        print(f"gpu          {torch.cuda.get_device_name(0)}  sm_{cap[0]}{cap[1]}")
        if not torch.cuda.is_bf16_supported():
            bad.append(f"GPU 不支持 bf16（算力 {cap}，需要 sm_80 以上）")
except Exception as e:
    bad.append(f"torch: {e}")

try:
    import transformers
    from transformers.cache_utils import DynamicCache
    src = inspect.getsource(DynamicCache)
    print(f"transformers {transformers.__version__}")
    if "cache_position" not in src:
        bad.append(f"transformers {transformers.__version__} 不是 vla-cache fork，VLA-Cache 会静默失效")
except Exception as e:
    bad.append(f"transformers: {e}")

for mod in ("draccus", "peft", "timm", "tensorflow", "tensorflow_datasets", "dlimp",
            "robosuite", "bddl", "skimage", "imageio"):
    try:
        m = __import__(mod)
        ver = getattr(m, "__version__", "")
        print(f"{mod:<12} {ver}")
    except Exception as e:
        bad.append(f"{mod}: {e}")

libero = os.path.join(root, "LIBERO")
if not os.path.isdir(libero):
    bad.append(f"缺少 LIBERO 仓库目录 {libero}")

ckpt = os.path.join(root, "src/openvla/checkpoints/openvla-7b-finetuned-libero-spatial")
if os.path.isdir(ckpt):
    size = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(ckpt) for f in fs) / 2**30
    print(f"checkpoint   {size:.1f} GiB")
    if size < 13:
        warn.append(f"checkpoint 只有 {size:.1f} GiB，应该约 15 GiB，可能没下完")
else:
    warn.append(f"checkpoint 不存在: {ckpt}（下: python vla_cache_scripts/download_model_local.py --model_id openvla/openvla-7b-finetuned-libero-spatial）")

for w in warn:
    print(f"! {w}")
if bad:
    print("\n环境检查未通过:")
    for b in bad:
        print(f"  ✗ {b}")
    sys.exit(1)
print("\n环境检查通过")
PY
