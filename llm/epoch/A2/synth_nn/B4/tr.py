import torchvision.transforms as transforms

def transform(_):
    return transforms.Compose([transforms.RandomResizedCrop(64), transforms.RandomHorizontalFlip(), transforms.ToTensor(), transforms.Normalize(mean=[120.7 / 255, 116.7 / 255, 103.7 / 255], std=[64.2 / 255, 62.1 / 255, 63.8 / 255])])