#!/bin/bash

cd /inspire/hdd/project/robot-dna/sunmingyang-240108120101/WorldAgent/starvla/starVLA
source ~/miniconda3/etc/profile.d/conda.sh
conda activate starVLA
export CAMBRIAN_REPO=/inspire/hdd/project/robot-dna/sunmingyang-240108120101/WorldAgent/starvla/cambrian-s
export PYTHONPATH=${CAMBRIAN_REPO}:${PYTHONPATH}

###########################################################################################
# === Please modify the following paths according to your environment ===
export LIBERO_HOME=/inspire/hdd/project/robot-dna/sunmingyang-240108120101/embodied_project/RLinf/LIBERO
export LIBERO_CONFIG_PATH=${LIBERO_HOME}/libero
export LIBERO_Python=/root/miniconda3/envs/starVLA/bin/python

export PYTHONPATH=$PYTHONPATH:${LIBERO_HOME} # let eval_libero find the LIBERO tools
export PYTHONPATH=$(pwd):${PYTHONPATH} # let LIBERO find the websocket tools from main repo


host="127.0.0.1"
base_port=5694
unnorm_key="franka"
your_ckpt=./results/Checkpoints/libero_cambrian_s7b_qwenGR00T_4/checkpoints/steps_15000_pytorch_model.pt
unset DEBUG

folder_name=$(echo "$your_ckpt" | awk -F'/' '{print $(NF-2)"_"$(NF-1)"_"$NF}')
# === End of environment variable configuration ===
###########################################################################################

LOG_DIR="logs/eval_$(date +"%Y%m%d_%H%M%S")"
mkdir -p ${LOG_DIR}

num_trials_per_task=50

for task_suite_name in libero_spatial libero_object libero_goal libero_10; do
    echo "========== Evaluating ${task_suite_name} =========="
    video_out_path="results/${task_suite_name}/${folder_name}"
    log_file="${LOG_DIR}/${task_suite_name}.log"

    ${LIBERO_Python} ./examples/LIBERO/eval_files/eval_libero.py \
        --args.pretrained-path ${your_ckpt} \
        --args.host "$host" \
        --args.port $base_port \
        --args.task-suite-name "$task_suite_name" \
        --args.num-trials-per-task "$num_trials_per_task" \
        --args.video-out-path "$video_out_path" \
        2>&1 | tee "${log_file}"

    echo ">>> ${task_suite_name} done, log saved to ${log_file}"
    echo ""
done

echo "========== All evaluations complete =========="
echo "Logs saved in ${LOG_DIR}/"
