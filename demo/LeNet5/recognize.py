"""
2.
模型结构文件
结构为lenet5

"""
import cv2
import numpy as np
import torch
from torch import nn 
import matplotlib.pyplot as plt
from torchsummary import summary

class Recognizer(nn.Module):
    def __init__(self):
        super(Recognizer, self).__init__()
        #激活函数
        self.sig = nn.Sigmoid()
        #卷积层与池化层
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5, stride=1, padding=2)
        self.s1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5, stride=1, padding=0)
        self.s2 = nn.MaxPool2d(kernel_size=2, stride=2)

        #平展层
        self.flatten = nn.Flatten()
        #全连接层
        self.fc1 = nn.Linear(in_features=16*5*5, out_features=120)
        self.fc2 = nn.Linear(in_features=120, out_features=84)
        self.fc3 = nn.Linear(in_features=84, out_features=10)
    #前向传播过程
    def forward(self, x):
        x = self.sig(self.conv1(x))
        x = self.s1(x)
        x = self.sig(self.conv2(x))
        x = self.s2(x)

        x = self.flatten(x)

        x = self.sig(self.fc1(x))
        x = self.sig(self.fc2(x))
        x = self.fc3(x)
        return x


if __name__ == "__main__":
    #选择使用CUDA还是cpu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    #将模型放入硬件
    model = Recognizer().to(device)
    #打印模型结构
    print(summary(model, (1, 28, 28)))
