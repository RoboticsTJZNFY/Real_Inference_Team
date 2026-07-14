
task_name="pick_the_big_lego_and_place"
logging_time=$(date "+%d-%H.%M.%S")
now_seconds="${logging_time: -8}"
now_date=$(date "+%Y.%m.%d")
run_dir="/public/home/s2411926/Code_Repo/DiffusionPolicy/train_outputs/${now_date}_result/${now_seconds}" # 2. 改checkpoint的名称
echo ${run_dir}


NUM_GPUS=1   # 更改卡的数量，用于加速训练
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 accelerate launch \
 --num_processes=${NUM_GPUS} \
 --num_machines=1 \
 --mixed_precision 'bf16' \
 train.py \
 --config-name=train_diffusion_unet_real_image_workspace \
multi_run.run_dir=${run_dir} multi_run.swanlab_name_base=${logging_time} hydra.run.dir=${run_dir} hydra.sweep.dir=${run_dir} \
task.dataset_path=data_result/PickKun_time \
training.num_epochs=400 \
dataloader.batch_size=64 \
swanlab.name="${logging_time}_${task_name}" \
task.dataset.use_ratio=1


# NUM_GPUS=8   # 更改卡的数量，用于加速训练
# CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 accelerate launch \
#  --num_processes=${NUM_GPUS} \
#  --num_machines=1 \
#  --mixed_precision 'bf16' \
#  train.py \
#  --config-name=umi_crop_rel_bimanual_nodown_chunk40_workspace \
# multi_run.run_dir=${run_dir} multi_run.swanlab_name_base=${logging_time} hydra.run.dir=${run_dir} hydra.sweep.dir=${run_dir} \
# task.dataset_path=/mnt/workspace/william/Data-Scaling-Laws/Data/0416_easypnp/easy_pnp_slow/dataset.zarr.zip \
# training.num_epochs=400 \
# dataloader.batch_size=64 \
# swanlab.name="${logging_time}_${task_name}" \
# task.dataset.use_ratio=1