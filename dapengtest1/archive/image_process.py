from torchvision import transforms
from PIL import Image


image = Image.open("../../data/image.png")

# transform = transforms.ToTensor()

transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomCrop((224, 224)),
    transforms.ToTensor()
    # transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

tensor_image = transform(image)
print(tensor_image.shape)  #C H W
print(tensor_image)

