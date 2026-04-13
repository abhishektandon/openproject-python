#!/bin/bash

GPUS="0"
BATCH=5
K_STEP=500

CHK_DIR=./final_outputs/test-perceptual
export OPENAI_LOGDIR=$CHK_DIR

if [ ! -d "$CHK_DIR" ]; then
    mkdir -p "$CHK_DIR"
fi

INDIR=final_inputs/test-2000 # raw input edge maps required by the diffusion model
NPZ="${CHK_DIR}/data.npz" # raw input edge maps required by the diffusion model (npz)
OUTDIR1="${CHK_DIR}/label"
NUM=5
SAME_NUM=1
SAMPLES=5

python3 scripts/save_npz.py --input $INDIR --outdir $OUTDIR1 --outnpz $NPZ --num ${NUM} --same_num ${SAME_NUM} 

INTRA_FLAGS="--sharing_num ${SAME_NUM} --sharing_step ${K_STEP}"
SAMPLE_FLAGS="--batch_size ${BATCH} --num_samples ${SAMPLES} --use_ddim False"
MODEL_FLAGS="--large_size 128 --small_size 128 --in_channels 4 --out_channels 3 --num_channels 64 --num_res_blocks 2 --learn_sigma True --dropout 0.1 --attention_resolutions 4 --class_cond False"
DIFFUSION_FLAGS="--diffusion_steps 1000 --noise_schedule linear"

MODEL_PATH="./final_checkpoints/diffusion-netpalm-scale-128-perceptual/ema_0.9999_064000.pt"

DATA_PATH=$NPZ

CUDA_VISIBLE_DEVICES=${GPUS} python3 ./palm_sample_intra.py --model_path $MODEL_PATH --base_samples $DATA_PATH $SAMPLE_FLAGS $DIFFUSION_FLAGS $MODEL_FLAGS $INTRA_FLAGS

python3 scripts/load_npz.py --input "${CHK_DIR}/samples_${SAMPLES}x128x128x3.npz" --outdir "${CHK_DIR}/results"

