#!/usr/bin/env bash
# 一组评测 = 一条命令，结果自动进 results/results.csv
# CSV 同时记录成功率、实际 episodes、整轮耗时、平均推理延迟、控制频率、
# 峰值显存、seed、代码 commit、工作区状态和 MUJOCO_GL 渲染后端。
# 延迟只统计 get_action；控制频率还包含图像预处理、动作后处理和 env.step。
# 两者都不包含初始稳定等待、环境 reset 和视频保存。
#
# 用法（在任意目录下都能跑）:
#   bash run_eval.sh <配置名> <suite> [trials] [额外的 draccus 参数...]
#
# 例:
#   bash run_eval.sh baseline  libero_spatial 10
#   bash run_eval.sh vla_cache libero_spatial 10
#   bash run_eval.sh mine      libero_spatial 10
#   bash run_eval.sh baseline  libero_spatial 10 --load_in_8bit True
#
# 换 checkpoint:  CKPT=checkpoints/xxx bash run_eval.sh ...
#
# 长跑请挂后台:  nohup bash run_eval.sh baseline libero_spatial 50 >/dev/null 2>&1 &

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$ROOT/envs/openvla/bin/python"

if [ $# -lt 2 ]; then
  sed -n '2,16p' "$0"
  exit 1
fi

CFG="$1"
SUITE="$2"
TRIALS="${3:-10}"
if [ $# -ge 3 ]; then shift 3; else shift $#; fi
EXTRA_TEXT="$*"

CKPT="${CKPT:-checkpoints/openvla-7b-finetuned-libero-spatial}"

# 配置名 -> 是否启用 VLA-Cache
case "$CFG" in
  baseline)  USE_CACHE=False ;;
  vla_cache) USE_CACHE=True  ;;
  *)         USE_CACHE=True  ;;   # 自己的方法默认走缓存路径
esac

# 环境隔离：只用环境里的包，LIBERO 走 PYTHONPATH，HF 缓存留在仓库内
export PYTHONNOUSERSITE=1
export PYTHONPATH="$ROOT/LIBERO"   # 不继承外部 PYTHONPATH，防止 pyenv/系统包混进来
export LIBERO_CONFIG_PATH="$ROOT/.libero"
export HF_HOME="$ROOT/hf_cache"
export TOKENIZERS_PARALLELISM=false
export MUJOCO_GL="${MUJOCO_GL:-egl}"

if ! bash "$ROOT/doctor.sh" >/tmp/doctor.log 2>&1; then
  echo "✗ 环境检查未通过，先修环境："
  cat /tmp/doctor.log
  echo
  echo "  重装/修复: bash $ROOT/setup.sh"
  exit 2
fi

cd "$ROOT/src/openvla" || exit 1

STAMP=$(date +%m%d_%H%M)
NAME="${CFG}_${SUITE}_${TRIALS}t_${STAMP}"
mkdir -p "$ROOT/logs" "$ROOT/results"

echo ">>> run: $NAME"
echo ">>> python: $PY"
echo ">>> checkpoint: $CKPT"
echo ">>> use_vla_cache=$USE_CACHE  trials=$TRIALS  extra: ${EXTRA_TEXT:-无}"

START=$(date +%s)

if GIT_COMMIT=$(git -C "$ROOT" rev-parse HEAD 2>/dev/null); then
  if [ -n "$(git -C "$ROOT" status --porcelain --untracked-files=no 2>/dev/null)" ]; then
    GIT_DIRTY=True
  else
    GIT_DIRTY=False
  fi
else
  GIT_COMMIT=unknown
  GIT_DIRTY=unknown
fi

echo ">>> git: $GIT_COMMIT (dirty=$GIT_DIRTY)  MUJOCO_GL=$MUJOCO_GL"

CMD=(
  "$PY" experiments/robot/libero/run_libero_eval.py
  --pretrained_checkpoint "$CKPT"
  --task_suite_name "$SUITE"
  --num_trials_per_task "$TRIALS"
  --use_vla_cache "$USE_CACHE"
  --run_id_note "$NAME"
)
if [ $# -gt 0 ]; then
  CMD+=("$@")
fi
"${CMD[@]}" 2>&1 | tee "$ROOT/logs/${NAME}.log"

PIPE_STATUSES="${PIPESTATUS[*]}"
PY_STATUS="${PIPE_STATUSES%% *}"
TEE_STATUS="${PIPE_STATUSES#* }"
LOG="$ROOT/logs/${NAME}.log"
ELAPSED=$(( $(date +%s) - START ))
MINS=$(awk -v s="$ELAPSED" 'BEGIN{printf "%.1f", s/60}')

# run_libero_eval.py 会在 episode 内捕获异常并继续返回 0，因此退出码和日志都要查。
if [ "$PY_STATUS" -ne 0 ] || [ "$TEE_STATUS" -ne 0 ]; then
  echo "✗ 评测进程失败: python=${PY_STATUS} tee=${TEE_STATUS}，日志: $LOG" >&2
  [ "$PY_STATUS" -ne 0 ] && exit "$PY_STATUS"
  exit "$TEE_STATUS"
fi
if grep -qE 'Caught exception:|Traceback \(most recent call last\)' "$LOG"; then
  echo "✗ 评测日志包含异常，不记录为成功实验: $LOG" >&2
  exit 1
fi

RATE=$(grep "Current total success rate" "$LOG" | tail -1 | awk '{print $NF}')
RATE="${RATE:-NA}"
if [ "$RATE" = "NA" ]; then
  echo "✗ 日志缺少最终成功率，不记录为成功实验: $LOG" >&2
  exit 1
fi

METRICS=$(grep '^EVAL_METRICS ' "$LOG" | tail -1)
if [ -z "$METRICS" ]; then
  echo "✗ 日志缺少性能统计，不记录为成功实验: $LOG" >&2
  exit 1
fi
metric_value() {
  printf '%s\n' "$METRICS" | awk -v key="$1" '{for (i = 1; i <= NF; i++) {if ($i ~ ("^" key "=")) {sub(("^" key "="), "", $i); print $i; exit}}}'
}
EPISODES=$(metric_value episodes)
INFERENCE_MS=$(metric_value inference_ms_mean)
CONTROL_HZ=$(metric_value control_hz)
PEAK_GPU_MIB=$(metric_value peak_gpu_mem_mib)
SEED=$(metric_value seed)
if [ -z "$EPISODES" ] || [ -z "$INFERENCE_MS" ] || [ -z "$CONTROL_HZ" ] || [ -z "$PEAK_GPU_MIB" ] || [ -z "$SEED" ]; then
  echo "✗ 性能统计字段不完整，不记录为成功实验: $LOG" >&2
  exit 1
fi

CSV="$ROOT/results/results.csv"
# 用 CSV 解析器处理额外参数中的逗号；旧版 7 列结果会保留并补齐空指标列。
if ! "$PY" - "$CSV" "$(date +%F_%T)" "$CFG" "$SUITE" "$TRIALS" "$EPISODES" "$RATE" "$MINS" \
  "$INFERENCE_MS" "$CONTROL_HZ" "$PEAK_GPU_MIB" "$SEED" "$GIT_COMMIT" "$GIT_DIRTY" "$MUJOCO_GL" "$EXTRA_TEXT" <<'PY'
import csv
import os
import sys

(
    path, timestamp, config, suite, trials, episodes, success_rate, minutes,
    inference_ms, control_hz, peak_gpu_mib, seed, git_commit, git_dirty,
    mujoco_gl, note,
) = sys.argv[1:]
fields = [
    "time", "config", "suite", "trials", "episodes", "success_rate", "minutes",
    "inference_ms_mean", "control_hz", "peak_gpu_mem_mib", "seed", "git_commit",
    "git_dirty", "mujoco_gl", "note",
]
old_fields = ["time", "config", "suite", "trials", "success_rate", "minutes", "note"]

if os.path.exists(path) and os.path.getsize(path) > 0:
    with open(path, newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames == old_fields:
            old_rows = list(reader)
            temp_path = path + ".tmp"
            with open(temp_path, "w", newline="", encoding="utf-8") as target:
                writer = csv.DictWriter(target, fieldnames=fields)
                writer.writeheader()
                for row in old_rows:
                    # 旧版未给 note 加引号；逗号产生的额外列属于 note 原文。
                    note_overflow = row.pop(None, None)
                    if note_overflow:
                        row["note"] = ",".join([row.get("note", ""), *note_overflow])
                    writer.writerow({field: row.get(field, "") for field in fields})
            os.replace(temp_path, path)
        elif reader.fieldnames != fields:
            raise SystemExit(f"无法识别已有 CSV 表头，未追加结果: {reader.fieldnames}")

row = dict(zip(fields, [
    timestamp, config, suite, trials, episodes, success_rate, minutes, inference_ms,
    control_hz, peak_gpu_mib, seed, git_commit, git_dirty, mujoco_gl, note,
]))
with open(path, "a", newline="", encoding="utf-8") as target:
    writer = csv.DictWriter(target, fieldnames=fields)
    if os.path.getsize(path) == 0:
        writer.writeheader()
    writer.writerow(row)
PY
then
  echo "✗ 写入结果 CSV 失败: $CSV" >&2
  exit 1
fi

echo
echo ">>> 成功率: $RATE   耗时: ${MINS} 分钟   episodes: $EPISODES"
echo ">>> 平均推理延迟: ${INFERENCE_MS} ms   控制频率: ${CONTROL_HZ} Hz   峰值显存: ${PEAK_GPU_MIB} MiB"
echo ">>> seed=$SEED   commit=$GIT_COMMIT   dirty=$GIT_DIRTY   MUJOCO_GL=$MUJOCO_GL"
echo ">>> 已追加到 $CSV"
echo ">>> 检查日志与 diff 后，再提交并同步小体积实验结果"
