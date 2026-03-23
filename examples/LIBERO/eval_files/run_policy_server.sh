#!/bin/bash
export CAMBRIAN_REPO=/inspire/hdd/project/robot-dna/sunmingyang-240108120101/WorldAgent/starvla/cambrian-s
export PYTHONPATH=${CAMBRIAN_REPO}:$(pwd):${PYTHONPATH}
export star_vla_python=/root/miniconda3/envs/starVLA/bin/python
export HF_HOME=/inspire/hdd/project/robot-dna/sunmingyang-240108120101/WorldAgent/wm_vjepa/cache
export HUGGINGFACE_HUB_CACHE=/inspire/hdd/project/robot-dna/sunmingyang-240108120101/WorldAgent/wm_vjepa/cache
export TRANSFORMERS_CACHE=/inspire/hdd/project/robot-dna/sunmingyang-240108120101/WorldAgent/wm_vjepa/cache
export TORCH_HOME=/inspire/hdd/project/robot-dna/sunmingyang-240108120101/WorldAgent/wm_vjepa/cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
your_ckpt=results/Checkpoints/libero_cambrian_s7b_qwenGR00T_4/checkpoints/steps_20000_pytorch_model.pt
gpu_id=1
port=5694
################# star Policy Server ######################

# export DEBUG=true
CUDA_VISIBLE_DEVICES=$gpu_id ${star_vla_python} deployment/model_server/server_policy.py \
    --ckpt_path ${your_ckpt} \
    --port ${port} \
    --use_bf16

# #################################
