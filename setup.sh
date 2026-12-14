#!/usr/bin/env bash
# 一键重建整套运行环境（幂等，可以反复跑）
#
#   bash setup.sh          # 装/修环境
#
# 设计原则：所有路径都从本脚本位置推导，所有 pip 调用都带绝对路径的 python，
# 不依赖 conda activate、不依赖 ~/.zshrc、不依赖 pyenv。换机器/环境丢了重跑一次即可。

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MINICONDA="$ROOT/miniconda3"
ENVDIR="$ROOT/envs/openvla"
PY="$ENVDIR/bin/python"
LIBERO="$ROOT/LIBERO"
OPENVLA="$ROOT/src/openvla"

export PYTHONNOUSERSITE=1
export PIP_DISABLE_PIP_VERSION_CHECK=1

step() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }

step "0. 路径确认"
echo "ROOT      $ROOT"
df -h "$ROOT" | tail -1

# ---------------------------------------------------------------- 1. miniconda
step "1. miniconda"
if [ -x "$MINICONDA/bin/conda" ]; then
  echo "已存在: $MINICONDA"
else
  echo "安装到 $MINICONDA"
  wget -q -O /tmp/miniconda.sh https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
  bash /tmp/miniconda.sh -b -p "$MINICONDA"
fi

# ---------------------------------------------------------------- 2. conda env
step "2. python 3.10 环境"
if [ -x "$PY" ] && "$PY" -c 'import sys; assert sys.version_info[:2] == (3, 10)' 2>/dev/null; then
  echo "已存在: $ENVDIR"
else
  "$MINICONDA/bin/conda" create -p "$ENVDIR" python=3.10 -y
fi
"$PY" -m pip install -q --upgrade pip setuptools wheel

# ---------------------------------------------------------------- 3. openvla
# pyproject.toml 里 pin 了 torch==2.2.0 / tensorflow==2.15.0 / peft==0.11.1 /
# timm==0.9.10 / transformers@vla-cache-openvla，装这一条就够
step "3. openvla 依赖（torch 2.2.0 + fork 版 transformers，几分钟）"
cd "$OPENVLA"
"$PY" -m pip install -e .

# ---------------------------------------------------------------- 4. LIBERO
step "4. LIBERO"
if [ -d "$LIBERO/.git" ]; then
  echo "已存在: $LIBERO"
else
  git clone --depth 1 https://github.com/Lifelong-Robot-Learning/LIBERO.git "$LIBERO"
fi
"$PY" -m pip install -e "$LIBERO"
"$PY" -m pip install -r "$OPENVLA/experiments/robot/libero/libero_requirements.txt"

# ---------------------------------------------------------------- 5. 压回版本
# LIBERO 的依赖可能把 torch/numpy 顶上去，重装一次 openvla 把 pin 恢复
step "5. 恢复 openvla 的版本 pin"
"$PY" -m pip install -e "$OPENVLA"

# ---------------------------------------------------------------- 6. 自检
step "6. 自检"
bash "$ROOT/doctor.sh"
