from __future__ import annotations

from diffusion_policy.env_runner.base_image_runner import BaseImageRunner


class RealmanImageRunner(BaseImageRunner):
    """
    目前仅占位的 Runner，避免训练阶段触发真实机器人 roll-out。
    如果需要在线评估，可在此处调用真实硬件接口。
    """

    def __init__(self, output_dir, **kwargs):
        super().__init__(output_dir)

    def run(self, policy):
        # 对于真实机器人，我们不会在训练过程中自动执行 rollout。
        return dict()

