import sys
from pathlib import Path

JUICY_ROOT = Path("/home/tongji/aloha")
if str(JUICY_ROOT) not in sys.path:
    sys.path.insert(0, str(JUICY_ROOT))

from RealMan_Control.realman_arm import RmArm
left_arm = RmArm("/home/tongji/aloha/shadow_rm_aloha/config/rm_left_arm.yaml") 
right_arm = RmArm("/home/tongji/aloha/shadow_rm_aloha/config/rm_right_arm.yaml")
print("connected") 
print("Left Arm Joints: ", left_arm.get_joint_angle()) 
print("Right Arm Joints: ", right_arm.get_joint_angle()) 
# 终端python运行读取后在config.yaml改数据