"""
2.
模型训练文件

"""
import torch
from torchvision.datasets import ImageFolder
import torch.nn as nn
from torchvision import transforms
import torch.utils.data as data
import matplotlib.pyplot as plt
from model import GoogLeNet, Inception
from model_resnet import Residual, ResNet
import time
import copy
import pandas as pd


#载入数据集
def train_val_data():
    #数据集路径
    ROOT_TRAIN = r'../data/train'
    #数据归一化
    normalize = transforms.Normalize(mean=[0.5], std=[0.5])
    #处理数据集
    train_transform = transforms.Compose([transforms.Grayscale(num_output_channels=1), transforms.Resize((374,448)), transforms.ToTensor(), normalize])
    #载入训练集
    train_data = ImageFolder(root=ROOT_TRAIN, transform=train_transform)

    #划分训练集和验证集，80%训练集，20%验证集
    train_size = int(0.8 * len(train_data))
    val_size = len(train_data) - train_size
    train_data, val_data = data.random_split(train_data, [train_size, val_size])
    #载入数据集，32个样本为一个batch，shuffle=True表示打乱数据集，num_workers=0表示不使用多线程加载数据
    train_dataloader = data.DataLoader(dataset=train_data, batch_size=8, shuffle=True, num_workers=0)
    val_dataloader = data.DataLoader(dataset=val_data, batch_size=8, shuffle=False, num_workers=0)
    return train_dataloader, val_dataloader


def train_model(model, train_dataloader, val_dataloader, num_epochs=10):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    #设置优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    #定义损失函数，使用交叉熵损失函数
    criterion = nn.CrossEntropyLoss()
    #将模型载入设备
    model = model.to(device)
    #保存最佳权重
    best_model_wts = copy.deepcopy(model.state_dict())

    #初始化参数
    #最高准确精度
    best_acc = -1.0
    #训练损失历史
    train_loss_all = []
    #验证损失历史
    val_loss_all = []
    #训练准确率历史
    train_acc_all = []
    #验证准确率历史
    val_acc_all = []    
    #训练开始时间
    since = time.time()

    #训练模型
    for epoch in range(num_epochs):
        print(f"Epoch [{epoch+1}/{num_epochs}]")
        print("-" * 20)

        train_loss = 0.0
        train_corrects = 0
        val_loss = 0.0
        val_corrects = 0
        train_num = 0
        val_num = 0
        for step, (b_x, b_y) in enumerate(train_dataloader):
            b_x, b_y = b_x.to(device), b_y.to(device)
            model.train()
            #前向传播
            outputs = model(b_x)

            pre_lab = torch.argmax(outputs, dim=1)
            loss = criterion(outputs, b_y)
            #梯度置0
            optimizer.zero_grad()
            #反向传播
            loss.backward()
            #更新参数
            optimizer.step()

            #统计训练损失
            train_loss += loss.item() * b_x.size(0)
            train_corrects += torch.sum(pre_lab == b_y.data)
            train_num += b_x.size(0)

        model.eval()
        with torch.no_grad():
            for step, (b_x, b_y) in enumerate(val_dataloader):
                b_x, b_y = b_x.to(device), b_y.to(device)

                outputs = model(b_x)
                pre_lab = torch.argmax(outputs, dim=1)
                loss = criterion(outputs, b_y)

                val_loss += loss.item() * b_x.size(0)
                val_corrects += torch.sum(pre_lab == b_y)
                val_num += b_x.size(0)


        #计算训练损失和验证损失
        train_loss_all.append(train_loss / train_num)
        val_loss_all.append(val_loss / val_num)
        #计算训练准确率和验证准确率
        train_acc_all.append(train_corrects.double().item() / train_num)
        val_acc_all.append(val_corrects.double().item() / val_num)

        print(f"{epoch+1} Train Loss: {train_loss_all[-1]:.4f} Acc: {train_acc_all[-1]:.4f}")
        print(f"{epoch+1} Val Loss: {val_loss_all[-1]:.4f} Acc: {val_acc_all[-1]:.4f}")

        #更新最佳模型权重
        if val_acc_all[-1] > best_acc:
            best_acc = val_acc_all[-1]
            best_model_wts = copy.deepcopy(model.state_dict())
                #训练耗时
        time_elapsed = time.time() - since
        print(f"Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s")

    #保存最佳模型权重

    torch.save(best_model_wts, "./resnet_best_model.pth")            
    print(f"Best model saved with accuracy: {best_acc:.4f}")
    #保存训练过程
    train_process = pd.DataFrame(data={
        "epoch": list(range(1, num_epochs + 1)),
        "train_loss": train_loss_all,
        "train_acc": train_acc_all,
        "val_loss": val_loss_all,
        "val_acc": val_acc_all
    })
    
    return train_process

#绘制训练过程曲线
def matplot_acc_loss(train_process):
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(train_process["epoch"], train_process["train_loss"], 'ro-', label="Train Loss")
    plt.plot(train_process["epoch"], train_process["val_loss"], 'bs-', label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss Curve")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(train_process["epoch"], train_process["train_acc"], 'ro-', label="Train Acc")
    plt.plot(train_process["epoch"], train_process["val_acc"], 'bs-', label="Val Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Accuracy Curve")
    plt.legend()

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    ResNet = ResNet(Residual)
    train_dataloader, val_dataloader = train_val_data()
    train_process = train_model(ResNet, train_dataloader, val_dataloader, num_epochs=30)
    matplot_acc_loss(train_process)