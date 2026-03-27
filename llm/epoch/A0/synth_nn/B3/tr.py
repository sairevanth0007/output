import torchvision.transforms as transforms

def transform(_):
    return transforms.Compose([transforms.RandomResizedCrop(256, scale=(0.8, 1.0), ratio=(0.9, 1.1)), transforms.RandomHorizontalFlip(), transforms.AutoAugment(), transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])