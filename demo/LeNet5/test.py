"""
4.
模型测试文件
"""

import torch
import torch.utils.data as data
from torchvision import transforms
from torchvision.datasets import FashionMNIST
from recognize import Recognizer



def test_data():
    test_data = FashionMNIST(root='../data', train=False, transform=transforms.Compose([transforms.Resize(size = 28), transforms.ToTensor()]), download=True)
    #加载测试集，每批次1张图片，打乱顺序，0线程
    test_dataloader = data.DataLoader(dataset=test_data, batch_size=1, shuffle=True, num_workers=0)
    return test_dataloader



def test_model(model, test_dataloader):

    #选择使用GPU或者CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Recognizer().to(device)
    #加载训练好的模型参数
    model.load_state_dict(torch.load("./best_model.pth"))
    #设置为评估模式
    model.eval()
    #测试集准确率
    test_corrects = 0.0
    test_num = 0
    classes = test_dataloader.dataset.classes
    with torch.no_grad():
        for step, (b_x, b_y) in enumerate(test_dataloader):
            b_x, b_y = b_x.to(device), b_y.to(device)
            #前向传播
            outputs = model(b_x)
            _, preds = torch.max(outputs, 1)
            results = preds.item()
            label = b_y.item()
            print(f"Predicted: {classes[results]}, Actual: {classes[label]}")
            test_corrects += torch.sum(preds == b_y.data)
            test_num += b_x.size(0)

        test_acc = test_corrects.double().item() / test_num
        print(f"Test Accuracy: {test_acc:.4f}")


if __name__ == "__main__":
    test_dataloader = test_data()
    model = Recognizer()
    test_model(model, test_dataloader)

