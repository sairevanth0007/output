import torchvision.transforms as transforms

def transform(_):
    return transforms.Compose([transforms.Resize(64), transforms.RandomResizedCrop(32, scale=(0.8, 1.0)), transforms.RandomHorizontalFlip(), transforms.ColorJitter(0.2, 0.2, 0.2, 0.1), transforms.ToTensor(), transforms.Normalize(mean=[0.5071, 0.4867, 0.4788], std=[0.2675, 0.2565, 0.256])])