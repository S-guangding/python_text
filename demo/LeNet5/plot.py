"""
1.
查看训练集内容,
x为图像,
y为标签
"""



from torchvision.datasets import FashionMNIST
import numpy as np
from torchvision import transforms
import torch.utils.data as data
import matplotlib.pyplot as plt

#获取FashionMNIST数据集，如果没有则下载到demo文件夹下的data文件夹内，重设图片尺寸为224*224，数据类型转化为张量
train_data = FashionMNIST(root='../data', train=True, transform=transforms.Compose([transforms.Resize(size = 224), transforms.ToTensor()]), download=True)

#从FashionMNIST数据集加载训练集，64张图片为一个批次，shuffle=Ture表示打乱图片顺序
train_loader = data.DataLoader(dataset=train_data, batch_size=64, shuffle=True, num_workers=0)


#遍历训练集，b_x是图片,b_y是对应的标签
for step, (b_x, b_y) in enumerate(train_loader):
    if step > 0:
        break
batch_x = b_x.squeeze().numpy()
batch_y = b_y.numpy()
class_label = train_data.classes
print(class_label)


#显示训练集图片与对应的标签排版4行16列
plt.figure(figsize=(12, 5))
for ii in np.arange(len(batch_y)):
    plt.subplot(4, 16, ii + 1)
    plt.imshow(batch_x[ii, :, :], cmap=plt.cm.gray)
    plt.title(class_label[batch_y[ii]], size=10)
    plt.axis('off')
    plt.subplots_adjust(wspace=0.5, hspace=0.5)
plt.show()
