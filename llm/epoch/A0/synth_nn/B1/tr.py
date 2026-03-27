import torchvision.transforms as transforms

def transform(norm):
    return transforms.Compose([transforms.Resize(512), transforms.CenterCrop(512), transforms.RandomHorizontalFlip(), transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])