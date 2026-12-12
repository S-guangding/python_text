"""
1.
模型结构文件
结构为AlexNet

"""

import torch
from torch import nn
from torchsummary import summary
import torch.nn.functional as F


class AlexNet(nn.Module):
    def __init__(self):
        super(AlexNet, self).__init__()
        #激活函数
        self.ReLU = nn.ReLU(inplace=True)
        #CNN结构，卷积层{in_channels:输入通道数，out_channels:输出通道数，kernel_size:卷积核大小，stride:步长，padding:填充}
        #池化层{kernel_size:感受野大小，stride:步长}
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=96, kernel_size=11, stride=4)
        self.s1 = nn.MaxPool2d(kernel_size=3, stride=2)
        self.conv2 = nn.Conv2d(in_channels=96, out_channels=256, kernel_size=5, padding=2)
        self.s2 = nn.MaxPool2d(kernel_size=3, stride=2)
        self.conv3 = nn.Conv2d(in_channels=256, out_channels=384, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(in_channels=384, out_channels=384, kernel_size=3, padding=1)
        self.conv5 = nn.Conv2d(in_channels=384, out_channels=256, kernel_size=3, padding=1)
        self.s3 = nn.MaxPool2d(kernel_size=3, stride=2)
        #平展层把高维张量展平成一维张量，方便全连接层处理
        self.flatten = nn.Flatten()
        #全连接层{in_features:输入特征数，out_features:输出特征数}
        self.fc1 = nn.Linear(256 * 6 * 6, 4096)
        self.fc2 = nn.Linear(4096, 4096)
        self.fc3 = nn.Linear(4096, 10)

    #前向传播
    def forward(self, x):
        #隐藏层需要激活函数非线性化，池化层本身非线性不用激活函数
        x = self.ReLU(self.conv1(x))
        x = self.s1(x)
        x = self.ReLU(self.conv2(x))
        x = self.s2(x)
        x = self.ReLU(self.conv3(x))
        x = self.ReLU(self.conv4(x))
        x = self.ReLU(self.conv5(x))
        x = self.s3(x)

        #平展层把高维张量展平成一维张量，方便全连接层处理
        x = self.flatten(x)

        #dropout操作在训练时随机丢弃一部分神经元，防止过拟合
        x = F.dropout(self.ReLU(self.fc1(x)), p=0.5, training=self.training)
        x = F.dropout(self.ReLU(self.fc2(x)), p=0.5, training=self.training)
        x = self.fc3(x)
        return x


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AlexNet().to(device)
    print(summary(model, (1, 227, 227)))