import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image

# 加载预训练的 ResNet18 模型
model = models.resnet18(pretrained=True)
model.eval()
print(model)
# 定义图像预处理转换
transform = transforms.Compose([
    transforms.Resize(1000),
    transforms.CenterCrop(800),
    transforms.ToTensor(),
    # 这两组数字是通过对 ImageNet 数据集进行统计计算得出的
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 打开并预处理图像
image = Image.open('../../img/cat2.jpg')
input_tensor = transform(image)
input_batch = input_tensor.unsqueeze(0)  # 添加一个批次维度

# 如果有 GPU，将输入和模型移动到 GPU 上
if torch.cuda.is_available():
    input_batch = input_batch.to('cuda')
    model.to('cuda')

# 进行推理
with torch.no_grad():
    output = model(input_batch)

# 获取预测结果
_, predicted_idx = torch.max(output, 1)
print(f"Predicted class index: {predicted_idx.item()}")