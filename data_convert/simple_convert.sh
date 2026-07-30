  python3 "data_convert/convert_hdf5_to_replay_buffer_dp_10Hz.py"\
  --input-dir "/data/HDF5_data/Fruit/group1" \
  --output-dir "/data/zarr/Fruit/group1_with3camera" \
  --source-frequency 25 \
  --frequency 10 \
  --video-fps 10 \
  --camera-order cam_high,cam_left,cam_right \
  --overwrite
 # --binarize-gripper