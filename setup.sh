#!/usr/bin/env bash
# 一键重建 VLA-Cache 的 OpenVLA 评测环境（幂等，可反复跑）
#
#   bash setup.sh
#
# 所有路径从脚本位置推导，所有 pip 调用用绝对路径的 python，
# 不依赖 conda activate / ~/.zshrc / pyenv。
#
# 版本依据见第 6 步注释；改版本前先读注释，别凭感觉改。

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MINICONDA="$ROOT/miniconda3"
ENVDIR="$ROOT/envs/openvla"
PY="$ENVDIR/bin/python"
LIBERO="$ROOT/LIBERO"
LIBERO_COMMIT="8f1084e3132a39270c3a13ebe37270a43ece2a01"
OPENVLA="$ROOT/src/openvla"
export PYTHONNOUSERSITE=1
export PIP_DISABLE_PIP_VERSION_CHECK=1
export LIBERO_CONFIG_PATH="$ROOT/.libero"

step() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }

step "0. 路径与磁盘"
echo "ROOT  $ROOT"
df -h "$ROOT" | tail -1

# ------------------------------------------------------------------ 1. miniconda
step "1. miniconda"
if [ -x "$MINICONDA/bin/conda" ]; then
  echo "已存在 $MINICONDA"
else
  wget -q -O /tmp/miniconda.sh https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
  bash /tmp/miniconda.sh -b -p "$MINICONDA"
fi

# repo.anaconda.com 需要显式接受 ToS，否则 conda create 直接报
# CondaToSNonInteractiveError。重复执行无副作用。
"$MINICONDA/bin/conda" tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main >/dev/null 2>&1 || true
"$MINICONDA/bin/conda" tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r >/dev/null 2>&1 || true

# ------------------------------------------------------------------ 2. python 3.10
step "2. python 3.10"
if [ -x "$PY" ] && "$PY" -c 'import sys; assert sys.version_info[:2] == (3, 10)' 2>/dev/null; then
  echo "已存在 $ENVDIR"
else
  # 外部 PYTHONPATH 会污染 conda 的 python 解析，conda 自己也会警告
  PYTHONPATH="" "$MINICONDA/bin/conda" create -p "$ENVDIR" python=3.10 -y
fi
"$PY" -m pip install -q --upgrade pip setuptools wheel

# ------------------------------------------------------------------ 3. torch
# openvla 的 pyproject 写 torch==2.2.0；PyPI 的 Linux wheel 是 2.2.0+cu121，A10 可用
step "3. torch 2.2.0"
"$PY" -m pip install -q "torch==2.2.0" "torchvision==0.17.0" "torchaudio==2.2.0"

# ------------------------------------------------------------------ 4. openvla
# 这一条会装 tensorflow 2.15.0 / tensorflow-datasets 4.9.3 / dlimp /
# peft 0.11.1 / timm 0.9.10 / VLA-Cache 的 transformers fork（固定 commit，必须装对）
step "4. openvla 依赖（最慢的一步）"
cd "$OPENVLA"
"$PY" -m pip install -e .

# ------------------------------------------------------------------ 5. LIBERO 依赖
# 注意: 不装 LIBERO 自己的 requirements.txt —— 它 pin 了 torch 1.11 /
# numpy 1.22.4 / transformers 4.21.1，会把上面的环境整个降级掉。
# 只装 openvla 提供的 libero_requirements.txt（robosuite 1.4.1 等）。
step "5. robosuite / mujoco / bddl / LIBERO"
# mujoco 必须 <3.12：robosuite 1.4.1 的 get_joint_qpos_addr 在 MuJoCo>=3.12 下
# 该 assert 必失败（pybind11 3.1.0 改了 enum 与 numpy 的比较），>=3.10 还另有
# qM 变更。3.9.0 是 robosuite issue #831 里实测可用的版本。
# 和 robosuite 写同一条命令，否则 robosuite 的 mujoco>=2.3.0 会把 4.1.0 拉进来。
"$PY" -m pip install -q "robosuite==1.4.1" "mujoco==3.9.0" "bddl==1.0.1"
"$PY" -m pip install -q -r "$OPENVLA/experiments/robot/libero/libero_requirements.txt"

if [ -d "$LIBERO/.git" ]; then
  echo "已存在 $LIBERO"
else
  # 直接 fetch 固定 commit；不要跟随 master，避免同一脚本日后装出不同环境。
  git init "$LIBERO"
  git -C "$LIBERO" remote add origin https://github.com/Lifelong-Robot-Learning/LIBERO.git
  git -C "$LIBERO" fetch --depth 1 origin "$LIBERO_COMMIT"
  git -C "$LIBERO" checkout --detach FETCH_HEAD
fi
if [ "$(git -C "$LIBERO" rev-parse HEAD)" != "$LIBERO_COMMIT" ]; then
  echo "✗ LIBERO 版本不是 $LIBERO_COMMIT，请先备份或移走 $LIBERO 后重跑" >&2
  exit 1
fi
# LIBERO 的 setup.py 是 install_requires=[]，装它不会动任何版本
"$PY" -m pip install -q -e "$LIBERO"

# ------------------------------------------------------------------ 6. 最终钉版本
# 必须在第 5 步之后：robosuite 依赖 numba>=0.49.1，pip 会装最新的 numba 0.62，
# 而 0.62 要求 numpy 2.x，会把 numpy 顶到 2.2.x；tf 2.15 要 numpy<2，
# 后果是 numpy.core.umath 导入失败，tensorflow/transformers/dlimp 全崩。
# numba 0.59.1 是最后一个允许 numpy<1.27 的版本。
#
# protobuf 4.21.6 + tensorflow-metadata 1.17.0：tf 2.15 要 protobuf>=3.20.3,<5
# 且排除 4.21.0~4.21.5；tfds 默认拉 tf-metadata 1.21，那个版本的 pb2 由 protoc 5
# 生成（import google.protobuf.runtime_version），protobuf 4.x 下直接 ImportError。
# 1.17.0 的 wheel 里没有 runtime_version，py3.10 下要求 protobuf>=4.21.6,<4.22。
#
# future: bddl 1.0.1 需要它，openvla 的 libero_requirements.txt 没写。
step "6. 钉 numpy / numba / protobuf 生态"
"$PY" -m pip install -q \
  "numpy==1.26.4" "numba==0.59.1" "future==0.18.2" \
  "protobuf==4.21.6" "tensorflow-metadata==1.17.0" "tensorboard==2.15.2"

# ------------------------------------------------------------------ 7. LIBERO 配置
# 不预写这个文件的话，第一次 import libero.libero 会弹交互提示问数据集路径，
# 后台跑实验时直接卡死。LIBERO 支持用 LIBERO_CONFIG_PATH 指定配置目录。
step "7. LIBERO 路径配置（消除交互提示）"
mkdir -p "$LIBERO_CONFIG_PATH" "$LIBERO/libero/datasets"
cat > "$LIBERO_CONFIG_PATH/config.yaml" <<EOF
benchmark_root: $LIBERO/libero/libero
bddl_files: $LIBERO/libero/libero/bddl_files
init_states: $LIBERO/libero/libero/init_files
datasets: $LIBERO/libero/datasets
assets: $LIBERO/libero/libero/assets
EOF
cat "$LIBERO_CONFIG_PATH/config.yaml"

# ------------------------------------------------------------------ 8. 自检
step "8. 自检"
bash "$ROOT/doctor.sh"
