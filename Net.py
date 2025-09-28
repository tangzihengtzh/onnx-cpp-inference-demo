# Net.py
# 超轻量级手写数字识别 CNN（1x28x28 -> 10）
# 结构：Depthwise Separable Conv ×2 + 1x1 Conv + GAP + FC
# 仅定义网络结构，便于独立导入到训练/导出脚本

from __future__ import annotations
import torch
import torch.nn as nn


class DWConv(nn.Module):
    """Depthwise Separable Convolution = depthwise 3x3 + pointwise 1x1 + ReLU"""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=1, padding=1,
                            groups=in_ch, bias=True)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0,
                            bias=True)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dw(x)
        x = self.pw(x)
        x = self.act(x)
        return x


class TinyCNN(nn.Module):
    """
    输入:  (N, 1, 28, 28)
    输出:  (N, 10) —— 未经过 softmax 的 logits
    说明:  不含 BN/Dropout，算子简单、易导出 ONNX
    """
    def __init__(self, num_classes: int = 10):
        super().__init__()
        # Stage 1: 1x28x28 -> 8x28x28 -> 8x14x14
        self.block1 = DWConv(1, 8)
        self.pool1  = nn.MaxPool2d(kernel_size=2, stride=2)

        # Stage 2: 8x14x14 -> 16x14x14 -> 16x7x7
        self.block2 = DWConv(8, 16)
        self.pool2  = nn.MaxPool2d(kernel_size=2, stride=2)

        # Channel mix: 16x7x7 -> 24x7x7
        self.conv1x1 = nn.Conv2d(16, 24, kernel_size=1, stride=1, padding=0, bias=True)
        self.act     = nn.ReLU(inplace=True)

        # Head: GAP -> FC
        self.gap = nn.AdaptiveAvgPool2d((1, 1))       # -> (N, 24, 1, 1)
        self.fc  = nn.Linear(24, num_classes, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.block1(x))
        x = self.pool2(self.block2(x))
        x = self.act(self.conv1x1(x))
        x = self.gap(x)
        x = torch.flatten(x, 1)  # (N, 24)
        x = self.fc(x)           # (N, num_classes)
        return x


def get_model(num_classes: int = 10, device: str | torch.device = "cpu") -> TinyCNN:
    """工厂函数：返回 TinyCNN（只做结构创建与 to(device)）"""
    model = TinyCNN(num_classes=num_classes)
    return model.to(device)


__all__ = ["TinyCNN", "DWConv", "get_model"]
