#!/usr/bin/env bash
# 交互式 shell 用：source env.sh
#
# 作用只有一个——把 python / PYTHONPATH / HF_HOME 指到仓库内的环境，
# 让你手敲 python 时不会落到 pyenv 或系统 python 上。
# 脚本（run_eval.sh / setup.sh / doctor.sh）不依赖这个文件，它们自带绝对路径。

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"

export PYTHONNOUSERSITE=1
export PATH="$ROOT/envs/openvla/bin:$PATH"
export PYTHONPATH="$ROOT/LIBERO"   # 不继承外部 PYTHONPATH，防止 pyenv/系统包混进来
export LIBERO_CONFIG_PATH="$ROOT/.libero"
export HF_HOME="$ROOT/hf_cache"
export TOKENIZERS_PARALLELISM=false

echo "env: $ROOT/envs/openvla"
command -v python
