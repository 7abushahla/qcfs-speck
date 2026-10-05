"""Small QCFS classifier for checking the complete deployment route.

The image transform and integer-grid checkpoint are specified by the
deployment script. This topology uses the original QCFS IF module.
"""
import torch
from torch import nn

from .layer import IF


class CompactQCFS(nn.Module):
    def __init__(self, *, L=4, num_classes=10, thresh=8.0):
        super().__init__()
        self.conv0 = nn.Conv2d(3, 2, 3, stride=4, padding=1, bias=False)
        self.if0 = IF(L=L, thresh=thresh)
        self.conv1 = nn.Conv2d(2, 2, 3, stride=2, padding=1, bias=False)
        self.if1 = IF(L=L, thresh=thresh)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(32, num_classes, bias=False)
        self.if2 = IF(L=L, thresh=thresh)

    def forward(self, x: torch.Tensor):
        x = self.if0(self.conv0(x))
        x = self.if1(self.conv1(x))
        return self.if2(self.fc(self.flatten(x)))
