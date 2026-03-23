

export NCCL_SOCKET_IFNAME=bond0
export NCCL_IB_HCA=mlx5_2,mlx5_3

# used for check save when communication
export NCCL_BLOCKING_WAIT=1
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_TIMEOUT=10000  # timeout set to 1 hour (unit: seconds)
export NCCL_SOCKET_TIMEOUT_MS=360000
export NCCL_DEBUG=INFO
export NCCL_SOCKET_IFNAME=eth0
export NCCL_IB_DISABLE=1
export NO_ALBUMENTATIONS_UPDATE=1
export WANDB_MODE=offline
export CAMBRIAN_REPO=/inspire/hdd/project/robot-dna/sunmingyang-240108120101/WorldAgent/starvla/cambrian-s
export PYTHONPATH=${CAMBRIAN_REPO}:${PYTHONPATH}

export HF_HOME=/inspire/hdd/project/robot-dna/sunmingyang-240108120101/WorldAgent/wm_vjepa/cache
export HUGGINGFACE_HUB_CACHE=/inspire/hdd/project/robot-dna/sunmingyang-240108120101/WorldAgent/wm_vjepa/cache
export TRANSFORMERS_CACHE=/inspire/hdd/project/robot-dna/sunmingyang-240108120101/WorldAgent/wm_vjepa/cache
export TORCH_HOME=/inspire/hdd/project/robot-dna/sunmingyang-240108120101/WorldAgent/wm_vjepa/cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
source ~/.bashrc
source ~/miniconda3/etc/profile.d/conda.sh
conda activate starVLA
###########################################################################################
# === Please modify the following paths according to your environment ===
Framework_name=QwenGR00T
freeze_module_list=''
base_vlm=/inspire/hdd/project/robot-dna/sunmingyang-240108120101/WorldAgent/starvla/cambrian-s/Cambrian-S-7B-LFPcheckpoint
config_yaml=./examples/LIBERO/train_files/starvla_cotrain_libero.yaml
libero_data_root=playground/Datasets/LEROBOT_LIBERO_DATA
data_mix=libero_all
run_root_dir=./results/Checkpoints
run_id=libero_cambrian_s7b_qwenGR00T_4_save500
# === End of environment variable configuration ===
###########################################################################################


# export WANDB_MODE=disabled

output_dir=${run_root_dir}/${run_id}
mkdir -p ${output_dir}
# mv this script to the output dir
cp $0 ${output_dir}/

freeze_arg=()
if [ -n "${freeze_module_list}" ]; then
  freeze_arg=(--trainer.freeze_modules "${freeze_module_list}")
fi


accelerate launch \
  --config_file starVLA/config/deepseeds/deepspeed_zero2.yaml \
  --num_processes 8 \
  starVLA/training/train_starvla.py \
  --config_yaml ${config_yaml} \
  --framework.name ${Framework_name} \
  --framework.qwenvl.base_vlm ${base_vlm} \
  --framework.qwenvl.vlm_backend cambrian \
  --datasets.vla_data.data_root_dir ${libero_data_root}\
  --datasets.vla_data.data_mix ${data_mix} \
  --datasets.vla_data.per_device_batch_size 4 \
  --trainer.vla_data.video_backend torchvision_av \
  "${freeze_arg[@]}" \
  --trainer.max_train_steps 20000 \
  --trainer.save_interval 500 \
  --trainer.logging_frequency 100 \
  --trainer.eval_interval 100 \
  --run_root_dir ${run_root_dir} \
  --run_id ${run_id} \
  --wandb_project starVLA_Libero \
  --wandb_entity srzsrz \
  # --is_debug True



##### Multi-Server Multi-GPU training script #####
  # accelerate launch \
  #   --config_file starVLA/config/deepseeds/deepspeed_zero2.yaml \
  #   --main_process_ip $MASTER_ADDR \
  #   --main_process_port $MASTER_PORT \
  #   --machine_rank $SLURM_PROCID \
  #   --num_machines $SLURM_NNODES \
  #   --num_processes=${TOTAL_GPUS} \
  #   starVLA/training/train_starvla.py \
  #   --config_yaml ${config_yaml} \
  #   --framework.name ${Framework_name} \
  #   --framework.qwenvl.base_vlm ${base_vlm} \
  #   --framework.qwenvl.vlm_backend cambrian \
  #   --run_root_dir ${run_root_dir} \
  #   --run_id ${run_id} \
  #   --wandb_project your_project \
  #   --wandb_entity your_name
##### Multi-Server Multi-GPU training script #####
