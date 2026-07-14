import torch
import torch.nn as nn
import torchvision.models as models

class GripperPolicy(nn.Module):
    def __init__(self, joint_dim=6, joint_seq_len=16):
        super().__init__()
        
        # 1. Vision Encoder: ResNet18
        self.vision_backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.vision_backbone.fc = nn.Identity() # Output: 512
        
        # 2. Joint Encoder: GRU
        # 输入: (B, T, joint_dim)
        # 输出: (B, hidden_size)
        self.joint_gru = nn.GRU(
            input_size=joint_dim,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            dropout=0.1
        )
        
        # 3. Fusion Head
        # ResNet18 output: 512
        # Joint GRU output: 128
        self.head = nn.Sequential(
            nn.Linear(512 + 128, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1), # 输出 1 维夹爪状态
            nn.Sigmoid()      # 归一化到 0-1
        )

    def forward(self, image, joint_seq):
        """
        image: (B, 3, H, W) - 单帧图像
        joint_seq: (B, T, 6) - 关节历史序列
        """
        # 视觉特征 (只看当前帧)
        vis_feat = self.vision_backbone(image) # (B, 512)
        
        # 关节时序特征
        # GRU output: (out, h_n)
        # 我们取最后一个时间步的输出作为特征
        gru_out, _ = self.joint_gru(joint_seq)
        joint_feat = gru_out[:, -1, :] # (B, 128)
        
        # 拼接
        feat = torch.cat([vis_feat, joint_feat], dim=1) # (B, 640)
        
        # 输出
        return self.head(feat)

