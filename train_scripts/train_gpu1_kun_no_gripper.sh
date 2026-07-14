#!/usr/bin/env bash
set -euo pipefail

# 实验 B：无夹爪对比实验（GPU 1）
GPU_ID=1

task_name="Pick_Kun_10Hz_no_gripper"
config_name="train_diffusion_unet_real_image_workspace"
dataset_path="data_result/PickKun_time_10Hz_no_gripper"
num_epochs=400
batch_size=64
val_batch_size=64

output_root="/public/home/s2411926/Code_Repo/DiffusionPolicy/train_outputs"

extra_args=()

# ======================================================

logging_time=$(date "+%d-%H.%M.%S")
now_date=$(date "+%Y.%m.%d")
run_dir="${output_root}/${now_date}_no_gripper/${logging_time}"
echo "${run_dir}"

CUDA_VISIBLE_DEVICES="${GPU_ID}" python train.py \
    --config-name="${config_name}" \
    hydra.run.dir="${run_dir}" \
    task=Real_PickKun_image_no_gripper \
    task.dataset_path="${dataset_path}" \
    training.num_epochs="${num_epochs}" \
    dataloader.batch_size="${batch_size}" \
    val_dataloader.batch_size="${val_batch_size}" \
    logging.name="${logging_time}_${task_name}" \
    "${extra_args[@]}"
