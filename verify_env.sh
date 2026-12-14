#!/usr/bin/env bash
# 硬验证：真的构造一个 LIBERO-Spatial 环境，reset 一次、step 一次。
# 约 30 秒，不加载 7B 模型。走的是 run_libero_eval.py 里 get_libero_env() 的同一条代码路径，
# robosuite / mujoco / bddl / 渲染 的问题都会在这里暴露，不用等 20 分钟的评测。
#
#   bash verify_env.sh
#
# 渲染起不来时先试 MUJOCO_GL=osmesa bash verify_env.sh

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$ROOT/envs/openvla/bin/python"

export PYTHONNOUSERSITE=1
export PYTHONPATH="$ROOT/LIBERO"
export LIBERO_CONFIG_PATH="$ROOT/.libero"
export MUJOCO_GL="${MUJOCO_GL:-egl}"

"$PY" - "$ROOT" <<'PY'
import numpy as np
import os, sys

print("MUJOCO_GL =", os.environ.get("MUJOCO_GL"))

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

suite = benchmark.get_benchmark_dict()["libero_spatial"]()
task = suite.get_task(0)
bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
print("task      =", task.language)
print("bddl      =", bddl)

env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
env.seed(0)
obs = env.reset()
img = obs["agentview_image"]
print(f"reset ok   agentview_image {img.shape} {img.dtype}")

obs, reward, done, info = env.step(np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32))
print(f"step  ok   reward={float(reward):.3f} done={done} img={obs['agentview_image'].shape}")
env.close()
print("\n环境构造验证通过")
PY
