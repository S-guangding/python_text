"""
1.
模型结构文件
结构为ResNet-18

"""

import torch
from torch import nn
from torchsummary import summary

#残差块定义
class Residual(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(Residual, self).__init__()
        self.ReLU = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = None

    def forward(self, x):
        residual = x
        x = self.ReLU(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))

        if self.shortcut is not None:
            residual = self.shortcut(residual)

        x += residual
        x = self.ReLU(x)
        return x


class ResNet(nn.Module):
    def __init__(self, Residual):
        super(ResNet, self).__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )

        self.block2 = nn.Sequential(
            Residual(64, 64, stride=1),
            Residual(64, 64, stride=1)
        )

        self.block3 = nn.Sequential(
            Residual(64, 128, stride=2),
            Residual(128, 128, stride=1)
        )

        self.block4 = nn.Sequential(
            Residual(128, 256, stride=2),
            Residual(256, 256, stride=1)
        )

        self.block5 = nn.Sequential(
            Residual(256, 512, stride=2),
            Residual(512, 512, stride=1)
        )

        self.block6 = nn.Sequential(
            #全局平均池化
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(p=0.5),
            nn.Linear(512, 10)
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.block6(x)

        return x


if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResNet(Residual).to(device)
    print(summary(model, (1, 224, 224)))