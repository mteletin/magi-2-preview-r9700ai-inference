#!/bin/bash
# One MAGI-2 job end to end on this box: prompt (+ reference images) -> text features -> sampling on the GPUs -> MP4 with audio.
# Until the job server exists this is the single entry point. Everything lands in /root/magi2/runs/<name>.*
#
# usage: generate.sh <name> <prompt | @file> [--image <file under runs/>]... [--size 896x512] [--steps 100] [--seed 42]
#                    [--seconds 10] [--gpus 0,1,2,3] [--negative <text | @file>] [--hint always|auto|never] [--no-video]
#   --image     reference images in "<Figure 1>", "<Figure 2>", ... order (write the tokens in the prompt to address them)
#   --hint      always (default, as SandAI's pipeline: "The first frame refers to <Figure 1>" is added whenever there are images),
#               auto (only for a single image and a prompt without "<Figure"), never
#   --negative  default: the model authors' negative prompt (oracle/negative_prompt.txt), encoded once and cached
# Stages: text encoder = our C++ on the CPU (engine/ref/build/te_encode); image encoder and decoders = the fork's PyTorch VAEs
# in the magi2-oracle image; sampling = our engine (engine/hip/rt/sample_gpu) in the magi2-dev72 image.
set -e
M=/root/magi2; NAME=$1; PROMPT=$2; shift 2
SIZE=896x512; STEPS=100; SEED=42; SECS=10; GPUS=0,1,2,3; NEG=; HINT=always; IMGS=(); DECODE_ARGS=()
while [ $# -gt 0 ]; do case "$1" in
  --image) IMGS+=("$2"); shift 2;; --size) SIZE=$2; shift 2;; --steps) STEPS=$2; shift 2;; --seed) SEED=$2; shift 2;; --seconds) SECS=$2; shift 2;;
  --gpus) GPUS=$2; shift 2;; --negative) NEG=$2; shift 2;; --hint) HINT=$2; shift 2;; --no-video) DECODE_ARGS+=(--no-video); shift;; *) echo "unknown option $1" >&2; exit 2;; esac; done
W=${SIZE%x*}; H=${SIZE#*x}
TE=$(ls /root/huggingface_cache/hub/models--appmana--Qwen3.5-27B-int8/snapshots/*/text_encoders/qwen3.5_27b_int8_convrot.safetensors)
D=$(ls -d /root/huggingface_cache/hub/models--appmana--MAGI-2-preview-int8/snapshots/*/diffusion_models)
ENC="env OMP_NUM_THREADS=12 $M/engine/ref/build/te_encode encode $TE $M/engine/assets/qwen35_tokenizer"   # 12 = physical cores
T0=$(date +%s)
$ENC $M/runs/$NAME.cond.safetensors "$PROMPT" ${#IMGS[@]} $HINT
if [ -z "$NEG" ]; then NEGF=$M/runs/te_cache/negative_default.safetensors; mkdir -p $M/runs/te_cache; [ -f $NEGF ] || $ENC $NEGF @$M/oracle/negative_prompt.txt
else NEGF=$M/runs/$NAME.neg.safetensors; $ENC $NEGF "$NEG"; fi
REFS=-
if [ ${#IMGS[@]} -gt 0 ]; then $M/scripts/gpu/ref_encode.sh $NAME.refs $W $H "${IMGS[@]}" 2>&1 | grep -E "Figure|saved|Error|error"; REFS=$M/runs/$NAME.refs.safetensors; fi
T1=$(date +%s)
$M/scripts/gpu/run_gpu.sh bash -c "ulimit -c 0; cd $M/engine/hip/rt && ./sample_gpu $D $M/runs/$NAME.cond.safetensors $NEGF $M/runs/$NAME.safetensors $W $H $SECS $STEPS $SEED 5 7 $GPUS $REFS" | grep -v "^step .*[1-9]/" 
T2=$(date +%s)
if [ ${#DECODE_ARGS[@]} -eq 0 ]; then $M/scripts/gpu/decode_native.sh $NAME $GPUS; else $M/scripts/gpu/decode_gpu.sh $NAME ${GPUS##*,} "${DECODE_ARGS[@]}" 2>&1 | grep -E "^audio:|^video:|^mp4|Error|error"; fi
T3=$(date +%s)
echo "done: $M/runs/$NAME.mp4   (prepare $((T1-T0)) s, sample $((T2-T1)) s, decode $((T3-T2)) s)"
