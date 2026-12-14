#!/usr/bin/env bash
# 一组评测 = 一条命令，结果自动进 results/results.csv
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

CSV="$ROOT/results/results.csv"
[ -f "$CSV" ] || echo "time,config,suite,trials,success_rate,minutes,note" > "$CSV"
echo "$(date +%F_%T),$CFG,$SUITE,$TRIALS,$RATE,$MINS,$EXTRA_TEXT" >> "$CSV"

echo
echo ">>> 成功率: $RATE   耗时: ${MINS} 分钟"
echo ">>> 已追加到 $CSV"
echo ">>> 检查日志与 diff 后，再提交并同步小体积实验结果"
