from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as tvm


class SEBlock1D(nn.Module):
    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc1 = nn.Linear(channels, mid)
        self.fc2 = nn.Linear(mid, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        s = x.mean(dim=-1)
        s = torch.relu(self.fc1(s))
        s = torch.sigmoid(self.fc2(s)).unsqueeze(-1)
        return x * s


class TCResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 9, stride: int = 1, dropout: float = 0.1) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, stride=1, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.se = SEBlock1D(out_ch)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out = torch.relu(out + self.shortcut(x))
        return out


class TCResNet14(nn.Module):
    """Lightweight 1D temporal residual network with SE gates for ONNX CPU inference."""

    def __init__(
        self,
        num_classes: int,
        in_mels: int = 64,
        channels: tuple[int, ...] = (64, 96, 128, 192, 256),
        emb_dim: int = 256,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        c0, c1, c2, c3, c4 = channels
        self.stem = nn.Sequential(
            nn.Conv1d(in_mels, c0, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm1d(c0),
            nn.ReLU(inplace=True),
        )
        self.stage1 = nn.Sequential(TCResBlock(c0, c1, 9, stride=2, dropout=0.05), TCResBlock(c1, c1, 9, stride=1, dropout=0.05))
        self.stage2 = nn.Sequential(TCResBlock(c1, c2, 9, stride=2, dropout=0.08), TCResBlock(c2, c2, 9, stride=1, dropout=0.08))
        self.stage3 = nn.Sequential(TCResBlock(c2, c3, 9, stride=2, dropout=0.10), TCResBlock(c3, c3, 9, stride=1, dropout=0.10))
        self.stage4 = nn.Sequential(TCResBlock(c3, c4, 9, stride=2, dropout=0.10), TCResBlock(c4, c4, 9, stride=1, dropout=0.10))

        self.head = nn.Sequential(
            nn.Linear(c4 * 2, emb_dim, bias=False),
            nn.BatchNorm1d(emb_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(emb_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, 64, T)
        if x.ndim == 4:
            x = x.squeeze(1)
        h = self.stem(x)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        h = self.stage4(h)
        mean = h.mean(dim=-1)
        # ONNX-friendly population std
        var = (h - mean.unsqueeze(-1)).square().mean(dim=-1)
        std = torch.sqrt(var + 1e-6)
        pooled = torch.cat([mean, std], dim=1)
        return self.head(pooled)


class MobileNetV3SmallAudio(nn.Module):
    """Optional MobileNetV3-Small audio comparison architecture (fine-tuned end-to-end)."""

    def __init__(self, num_classes: int, pretrained: bool = False) -> None:
        super().__init__()
        weights = tvm.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        net = tvm.mobilenet_v3_small(weights=weights)
        old_conv: nn.Conv2d = net.features[0][0]
        new_conv = nn.Conv2d(
            1,
            old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False,
        )
        if pretrained:
            with torch.no_grad():
                new_conv.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True))
        net.features[0][0] = new_conv
        in_features = net.classifier[-1].in_features
        net.classifier[-1] = nn.Linear(in_features, num_classes)
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model(arch: str, num_classes: int) -> nn.Module:
    if arch == "tc_resnet14":
        return TCResNet14(num_classes=num_classes)
    if arch == "mobilenetv3_small":
        return MobileNetV3SmallAudio(num_classes=num_classes, pretrained=False)
    raise ValueError(f"Unsupported architecture: {arch}")
