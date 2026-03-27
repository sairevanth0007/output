import torchvision.transforms as transforms

def transform(norm):
    return transforms.Compose([transforms.Resize(64), transforms.RandomHorizontalFlip(p=0.5), transforms.CenterCrop(64), transforms.ToTensor(), transforms.Normalize(*norm)])