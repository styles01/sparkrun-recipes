#!/bin/bash
# Canonical dsv41 TP2 relight — from LANE-REGISTRY / dsv41_tp2.sh
cd /home/jaita/dsv41_recipe_ablit
export HEAD=10.200.0.1
export WORKER=10.200.0.2
export MODEL_DIR=/home/jaita/MODELS/dsv41-ablit-tree
export TEXT_ONLY=0
export SPEC='{"method":"dspark","num_speculative_tokens":6,"draft_parallel_config":{"tensor_parallel_size":2}}'
export UTIL=0.85
export MAX_SEQS=3
export KV_BYTES=2820000000
export DOCKER_ENV='VLLM_EXL3_MOE_SMOE_SHARED=1 VLLM_EXL3_MOE_FUSED=1'
export IMAGE=dsv41-serve:v52rc
export SERVED='dsv41 DeepSeek-4.1-Flash DeepSeek-4.1-Flash-Ablit vision'
bash scripts/launch/dsv41_tp2.sh up
