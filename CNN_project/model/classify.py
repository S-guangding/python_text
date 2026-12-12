"""
4.
图像分类

"""


import torch
from torchvision import transforms
from model import GoogLeNet, Inception
from PIL import Image
import time



def classify_data():
    image = Image.open(r'C:\Users\33686\Desktop\python_text\CNN_project\picture\OK\Pic_2026_12_03_083517_422_ID1588_CCD1_OK.bmp').convert('L')
    #数据归一化
    normalize = transforms.Normalize(mean=[0.5], std=[0.5])
    #处理待测图片
    classify_transform = transforms.Compose([transforms.Grayscale(num_output_channels=1), transforms.Resize((374,448)), transforms.ToTensor(), normalize])
    #把传入的图片处理成适合模型的形状
    image = classify_transform(image)
    #增加一个维度，变成[1, 1, 374, 448]，表示batch_size=1，通道数=1，高度=374，宽度=448
    image = image.unsqueeze(0)
    return image



def classify(model, image):

    #记录开始时间
    since = time.time()
    #选择使用GPU或者CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    #加载训练好的模型参数
    model.load_state_dict(torch.load("./googlenet_best_model.pth"))
    #设置为评估模式
    model.eval()
    classes = ['NG', 'OK']
    with torch.no_grad():
            image = image.to(device)
            #前向传播
            outputs = model(image)
            _, preds = torch.max(outputs, 1)
            results = preds.item()
            print(f"Predicted: {classes[results]}")
    time_elapsed = time.time() - since
    print(f"Training complete in {time_elapsed*1000:.2f}ms")


if __name__ == "__main__":
    image = classify_data()
    model = GoogLeNet(Inception)
    classify(model, image)