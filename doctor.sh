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
import inspect, json, os, sys

root = sys.argv[1]

import importlib.metadata as md

bad, warn = [], []

def importable(mod):
    try:
        __import__(mod)
        return True
    except Exception as e:
        bad.append(f"{mod}: {e}")
        return False

print(f"interpreter  {sys.executable}")
if not sys.executable.startswith(os.path.join(root, "envs")):
    bad.append(f"解释器不是 {root}/envs/openvla 里的 python")

# 需要精确匹配的版本。发行包名和模块名不一致的，这里用发行包名
# （tensorflow-metadata / bddl 都没有 __version__ 属性，必须查元数据）。
expect = {
    "torch": "2.2.0",
    "torchvision": "0.17.0",
    "tensorflow": "2.15.0",
    "tensorboard": "2.15.2",
    "tensorflow-datasets": "4.9.3",
    "tensorflow-metadata": "1.17.0",
    "protobuf": "4.21.6",
    "numpy": "1.26.4",
    "numba": "0.59.1",
    "future": "0.18.2",
    "robosuite": "1.4.1",
    "mujoco": "3.9.0",
    "bddl": "1.0.1",
    "peft": "0.11.1",
    "timm": "0.9.10",
}
for dist, want in expect.items():
    try:
        got = md.version(dist)
    except md.PackageNotFoundError:
        print(f"BAD {dist:<22}未安装")
        bad.append(f"{dist} 未安装")
        continue
    if dist == "torch":
        got = got.split("+")[0]        # PyPI 的 Linux wheel 是 2.2.0+cu121
    flag = "ok  " if got == want else "BAD "
    print(f"{flag}{dist:<22}{got}")
    if got != want:
        bad.append(f"{dist} {got} != {want}")

try:
    import torch
    if not torch.cuda.is_available():
        bad.append("CUDA 不可用")
    else:
        cap = torch.cuda.get_device_capability(0)
        print(f"ok  gpu                  {torch.cuda.get_device_name(0)} sm_{cap[0]}{cap[1]}")
        if not torch.cuda.is_bf16_supported():
            bad.append(f"GPU 不支持 bf16（算力 {cap}，需要 sm_80+）")
except Exception as e:
    bad.append(f"torch cuda: {e}")

# VLA-Cache 的缓存逻辑改在 fork 版 transformers 的 DynamicCache 里。
# 只查版本号或 cache_position 字符串不够：官方版也可能包含同名参数。
# 同时核对 pip 的 VCS 来源、固定 commit 和跨帧覆盖缓存所需的 index_copy_ 实现。
EXPECTED_TRANSFORMERS_URL = "https://github.com/siyuhsu/transformers"
EXPECTED_TRANSFORMERS_COMMIT = "2302fce58afa3a4f8461625b1394f9e9c8a7f1ea"
try:
    import transformers
    from transformers.cache_utils import DynamicCache

    print(f"    transformers        {transformers.__version__}")
    direct_url_text = md.distribution("transformers").read_text("direct_url.json")
    if direct_url_text is None:
        bad.append("transformers 缺少 direct_url.json，无法确认 VLA-Cache fork 来源")
    else:
        direct_url = json.loads(direct_url_text)
        source_url = direct_url.get("url", "").rstrip("/").removesuffix(".git")
        vcs_info = direct_url.get("vcs_info", {})
        commit_id = vcs_info.get("commit_id")
        if source_url != EXPECTED_TRANSFORMERS_URL or vcs_info.get("vcs") != "git":
            bad.append(f"transformers 来源错误: {source_url or '未知'}")
        elif commit_id != EXPECTED_TRANSFORMERS_COMMIT:
            bad.append(f"transformers commit {commit_id} != {EXPECTED_TRANSFORMERS_COMMIT}")
        else:
            print(f"ok  transformers fork  {commit_id[:12]}")

    update_source = inspect.getsource(DynamicCache.update)
    if "cache_position" not in update_source or "index_copy_(" not in update_source:
        bad.append(f"transformers {transformers.__version__} 缺少 VLA-Cache 的 DynamicCache 更新逻辑")
    else:
        print("ok  DynamicCache       VLA-Cache index_copy_ 更新逻辑")
except Exception as e:
    bad.append(f"transformers: {e}")

for mod in ("draccus", "peft", "timm", "tensorflow_datasets", "dlimp",
            "wandb", "skimage", "imageio", "h5py"):
    if importable(mod):
        print(f"ok  import {mod}")

# libero 的 import 会读 config.yaml，缺文件时会弹交互提示，所以先查文件再 import
libero = os.path.join(root, "LIBERO")
cfg = os.path.join(root, ".libero", "config.yaml")
if not os.path.isdir(libero):
    bad.append(f"缺少 LIBERO 目录 {libero}")
elif not os.path.isfile(cfg):
    bad.append(f"缺少 LIBERO 配置 {cfg}（跑 setup.sh 第 7 步，或设 LIBERO_CONFIG_PATH）")
else:
    print(f"ok  LIBERO_CONFIG_PATH {os.environ.get('LIBERO_CONFIG_PATH', '未设置')}")
    if importable("libero.libero"):
        print("ok  import libero.libero")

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
