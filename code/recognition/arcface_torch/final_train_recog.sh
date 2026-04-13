#!/bin/bash

MODEL_FLAGS="--large_size 128 --small_size 128 --in_channels 4 --out_channels 3 --num_channels 64 --num_res_blocks 2 --learn_sigma True --dropout 0.2 --attention_resolutions 4 --class_cond False"
DIFFUSION_FLAGS="--diffusion_steps 1000 --noise_schedule linear"
MODEL_PATH="--model_path ../../diffpalm/diffusion/final_checkpoints/diffusion-netpalm-scale-128-perceptual/ema_0.9999_064000.pt"
LOSS="--use_image_recon_loss False"

CONFIG_NAME=02_mapper_real

python train_v3.py configs/$CONFIG_NAME $DIFFUSION_FLAGS $MODEL_FLAGS $MODEL_PATH $LOSS

