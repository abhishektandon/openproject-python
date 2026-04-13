#!/bin/bash

CONFIG_NAME=02_mapper_real

MODEL_PATH=./final_checkpoint/$CONFIG_NAME/model.pt 
DATASET_ROOT=

python inference_v2.py --dataset-root $DATASET_ROOT --weight $MODEL_PATH --network r18