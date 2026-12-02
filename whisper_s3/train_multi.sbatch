#!/bin/bash
#SBATCH -p batch
#SBATCH --gres=gpu:rtx_4090:4
#SBATCH --cpus-per-gpu=8
#SBATCH --mem=40G
#SBATCH --time=2-00:00
#SBATCH -o /path/to/logs/%x_%j.out
#SBATCH -e /path/to/logs/%x_%j.err

# 3단계(오디오 LoRA)의 gpu-node1 판. train_audiogen.sbatch 와 train_dualgen.sbatch 를 합친 것.
#
#   sbatch --job-name=agp258Ac64 /path/to/unils_body/train_audiogen.sbatch unils_agp258_A_c64
#   sbatch --job-name=agp258Bc64 /path/to/unils_body/train_audiogen.sbatch unils_agp258_B_c64
#
# 먼저 할 것:
#   copy_data_to_node.sh            오디오 포함 v6 와 이 설정들을 gpu-node1 로
#   pick_stage2_best.sh A (B)     2단계 체크포인트 -> /path/to/ckpt/gen258{A,B}c64_best.pt
#
# --mem 16G: wav2vec(약 1.2 GB) 가중치 + 2단계 수준(MaxRSS 3.9 GB). 원본 train_audiogen 과 같다.

# [whisper_s3] train_audiogen.sbatch 의 여러 GPU 판. 달라진 것은 아래 셋뿐이다.
#   1. GPU 4개 (accelerate launch). train.py 가 TRAIN_ITER/CHECK/WARMUP/LR_DECAY 를 4로 나누고 LR 을 4배,
#      EMA_DECAY 를 4제곱한다 -> 체크포인트 이름은 iter_50000 이 끝. 비교는 같은 GPU 수끼리만.
#   2. HF_HOME=/path/to/hf_cache, 오프라인 (whisper-medium.en, wav2vec 둘 다 거기 있다)
#   3. 설정 이름 뒤 인자는 train.py 로 넘긴다 (OmegaConf dotlist, 예: TRAINER.TRAIN_ITER=300)
# mem 40G: 1 GPU 판 16G 는 MaxRSS 3.9G(프로세스) + LMDB 캐시. 프로세스 4개 ~4x4.5G = 18G + Whisper 가중치
#          4 x 1.5G -> ~24G 의 약 1.7배. 시험 실행의 sacct MaxRSS 로 다시 정한다.
# time: 시험 실행 속도로 정해 sbatch --time 으로 준다.
#   시험: sbatch -w gpu-node1 --time=01:00:00 --job-name=wsm_whisper train_multi.sbatch unils_agp258_A_c96s5_nos_s3only_whisper #             TRAINER.TRAIN_ITER=300 TRAINER.CHECK_INTERVAL=150 DUMP_DIR=./outputs_smoke
set -eo pipefail
export HF_HOME=/path/to/hf_cache
export HF_HUB_OFFLINE=1
# unils env 에는 pytorch3d 가 없다. 추론 작업들(lowl1_pick 등)처럼 가짜 모듈 폴더를 쓴다.
# 몸 런(OUT_DIMS 108:366)의 검증은 FLAME 렌더를 타지 않는다 (arlora_trainer 의 BODY_L1 분기).
export PYTHONPATH=/path/to/pystub${PYTHONPATH:+:$PYTHONPATH}

CONFIG="${1:?give a config name, e.g. unils_agp258_A_c64}"
PY=${PY:-/path/to/miniconda3/envs/unils/bin/python}
REPO=/path/to/UniLS
[ -x "$PY" ] || { echo "파이썬이 없다: $PY"; exit 1; }
STUB=/path/to/pystub
if ! "$PY" -c "import wandb" 2>/dev/null; then
    { [ -e "$STUB/wandb.py" ] || [ -d "$STUB/wandb" ]; } || { echo "wandb 도 없고 $STUB 에 가짜 wandb 도 없다"; exit 1; }
    export PYTHONPATH="$STUB${PYTHONPATH:+:$PYTHONPATH}"
    echo "wandb: $STUB 의 가짜 모듈을 쓴다"
fi
export WANDB_MODE=disabled
cd "$REPO"
# ARTalk 의 rich 는 진행바 중첩(학습 바 안의 검증 바)을 허용하지 않아 첫 검증에서 LiveError 로 죽는다 (19817).
grep -q "return rtqdm" core/libs/utils.py && { echo "core/libs/utils.py 가 아직 rich 진행바를 쓴다. 평범한 tqdm 으로 바꾸고 다시"; exit 1; }

unset UNILS_MOTION_DIMS
[ -f "configs/${CONFIG}.yaml" ] || { echo "configs/${CONFIG}.yaml 가 없다. copy_data_to_node.sh 를 먼저"; exit 1; }

eval "$($PY - "$CONFIG" <<'PY'
import sys, yaml
cfg = yaml.safe_load(open(f"configs/{sys.argv[1]}.yaml"))
lo, hi = cfg["MODEL"]["OUT_DIMS"]
hand = int((cfg.get("LOSS_KWARGS") or {}).get("HAND_DIMS", 0))
print(f"export UNILS_OUTPUT_DIMS={lo}:{hi}")
print(f"export UNILS_HAND_DIMS={hand}")
print(f"RUN_NAME={cfg['MODEL']['NAME']}_{cfg['DATASET']['NAME']}")
PY
)"
echo "UNILS_OUTPUT_DIMS=${UNILS_OUTPUT_DIMS}  UNILS_HAND_DIMS=${UNILS_HAND_DIMS}  run=${RUN_NAME}"
[ -n "$UNILS_OUTPUT_DIMS" ] && [ -n "$RUN_NAME" ] || { echo "설정을 읽지 못했다"; exit 1; }

# 체크포인트(2단계 최적, 코덱들)가 다 있는가. 없으면 build_model 안에서가 아니라 여기서 멈춘다.
$PY - "$CONFIG" <<'PY'
import os, sys, yaml
m = yaml.safe_load(open(f"configs/{sys.argv[1]}.yaml"))["MODEL"]
paths = [("PRETRAIN_PATH", m.get("PRETRAIN_PATH")), ("VAE_PATH", m["VAE_CONFIG"]["VAE_PATH"])]
if m.get("COND_DIMS"):
    paths.append(("COND VAE_PATH", m["COND_VAE_CONFIG"]["VAE_PATH"]))
bad = [f"{k}: {v}" for k, v in paths if v and not os.path.isfile(v)]
if bad:
    sys.exit("체크포인트가 없다 (pick_stage2_best.sh 를 먼저):\n  " + "\n  ".join(bad))
print("checkpoints ok")
PY

echo "=== deps ==="
$PY -c "import colored, ipdb, torchvision, torchaudio, pytorch3d, transformers, peft, numpy; print('deps ok | transformers', transformers.__version__, '| peft', peft.__version__)"
echo "=== gpu ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
df -h /data | tail -1

# 오디오 인코더를 스모크 전에 받아둔다 (처음이면 약 1.2 GB 다운로드). 실패하면 여기서 분명히 멈춘다.
echo "=== audio encoder cache ==="
$PY -u -c "
from transformers import AutoModel
m = AutoModel.from_pretrained('facebook/wav2vec2-xls-r-300m')
print('wav2vec cached:', sum(p.numel() for p in m.parameters()) / 1e6, 'M params')
"

echo "=== smoke ==="
$PY -u /path/to/unils_body/audiogen_smoke.py -c "${CONFIG}" --unils-root "$REPO"

echo "=== train ==="
mkdir -p "outputs/${RUN_NAME}"
START=$(date +%s)
LOG="/path/to/logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.out"
# KEEP_ALL=1 이면 프루너를 띄우지 않는다. 나중에 다른 지표로 다시 재려면
# 중간 체크포인트가 남아 있어야 한다. 용량을 먼저 확인하고 쓸 것
# (런당 ckpt 개수 = TRAIN_ITER / CHECK_INTERVAL).
PRUNER=
if [ "${KEEP_ALL:-0}" = "1" ]; then
  echo "KEEP_ALL=1 -- 체크포인트를 지우지 않는다"
else
  $PY -u /path/to/unils_body/ckpt_pruner.py --run-dir "outputs/${RUN_NAME}" --log "$LOG" --since "$START" &
  PRUNER=$!
fi
NGPU=${SLURM_GPUS_ON_NODE:-1}
PORT=$((29500 + ${SLURM_JOB_ID:-0} % 1000))      # 같은 노드에 두 런이 떠도 겹치지 않게
echo "GPU ${NGPU}개, port ${PORT}, 추가 인자: ${*:2}"
if [ "$NGPU" -gt 1 ]; then
  $PY -m accelerate.commands.launch --multi_gpu --num_processes "$NGPU" --num_machines 1       --mixed_precision no --dynamo_backend no --main_process_port "$PORT"       train.py -c "${CONFIG}" "${@:2}"
else
  $PY -u train.py -c "${CONFIG}" "${@:2}"
fi
[ -n "$PRUNER" ] && kill "$PRUNER" 2>/dev/null; true
[ "${KEEP_ALL:-0}" = "1" ] || $PY -u /path/to/unils_body/ckpt_pruner.py --run-dir "outputs/${RUN_NAME}" --log "$LOG" --since "$START" --once
ls -l outputs/${RUN_NAME}/*/checkpoints/
echo "=== DONE ==="
