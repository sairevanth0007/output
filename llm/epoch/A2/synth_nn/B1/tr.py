import torchvision.transforms as transforms

def transform():
    return transforms.Compose([transforms.Resize((256, 256)), transforms.RandomHorizontalFlip(), transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1), transforms.ToTensor()])