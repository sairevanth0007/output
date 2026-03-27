import torchvision.transforms as transforms

def transform(norm):
    return transforms.Compose([transforms.Resize((64, 64)), transforms.RandomHorizontalFlip(), transforms.ToTensor(), transforms.Normalize(*norm)])