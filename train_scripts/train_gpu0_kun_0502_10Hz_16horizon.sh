#!/usr/bin/env bash
set -euo pipefail


# 单卡时使用服务器上的哪一张物理卡：
# 0 表示第 1 张卡，1 表示第 2 张卡
GPU_ID=0

task_name="Pick_Kun_10Hz"
config_name="train_diffusion_unet_real_image_workspace_16horizon"
dataset_path="data_result/PickKun_time_10Hz_NEW"
num_epochs=600
batch_size=64
val_batch_size=64

# 可选：如果你希望输出都集中到固定目录，可以改这里
output_root="/public/home/s2411926/Code_Repo/DiffusionPolicy/train_outputs"

# 可选：附加 Hydra 覆盖项，按需填写
# 注意：当前配置里没有 `task.dataset.use_ratio` 这个字段，不要再写它。
# extra_args=(
#     "dataloader.num_workers=12"
#     "val_dataloader.num_workers=12"
#     "training.resume=True"
# )
extra_args=()

# extra_args=(
#     "dataloader.num_workers=12"
#     "val_dataloader.num_workers=12"
#     "training.resume=True"
# )
# ======================================================

logging_time=$(date "+%d-%H.%M.%S")
now_date=$(date "+%Y.%m.%d")
run_dir="${output_root}/${now_date}_result/${logging_time}"
echo "${run_dir}"

CUDA_VISIBLE_DEVICES="${GPU_ID}" python train.py \
    --config-name="${config_name}" \
    hydra.run.dir="${run_dir}" \
    task.dataset_path="${dataset_path}" \
    training.num_epochs="${num_epochs}" \
    dataloader.batch_size="${batch_size}" \
    val_dataloader.batch_size="${val_batch_size}" \
    logging.name="${logging_time}_${task_name}" \
    "${extra_args[@]}"