"""

4.
划分数据集

"""

import os
import random
from shutil import copy


def mkfile(file):
    if not os.path.exists(file):
        os.makedirs(file)


#获取当前目录下的所有文件夹名称
file_path = '../picture/'
flower_class = [cla for cla in os.listdir(file_path)]

#创建训练集和测试集的文件夹
mkfile('../data/train')
for cla in flower_class:
    mkfile('../data/train/' + cla)


mkfile('../data/test')
for cla in flower_class:
    mkfile('../data/test/' + cla)

#划分训练集和测试集，比例8：2
split_rate = 0.2

#遍历所有的文件夹
for cla in flower_class:
    cla_path = file_path + '/' + cla + '/'
    images = os.listdir(cla_path)
    num = len(images)
    eval_index = random.sample(images, k=int(num * split_rate))  #随机选取测试集的索引
    for index, image in enumerate(images):
        #eval_index中存放的是测试集的图片索引
        if image in eval_index:
            image_path = cla_path + image
            new_path = '../data/test/' + cla
            copy(image_path, new_path)

        #其余的图片属于训练集
        else:
            image_path = cla_path + image
            new_path = '../data/train/' + cla
            copy(image_path, new_path)
        print('\r[{}] processing [{}/{}]'.format(cla, index + 1, num), end='')
    print()  #换行

print('processing done!')