import torchvision.transforms as T

def transform(name):
    if name == 'norm_128_flip':
        return T.Compose([T.Resize(128), T.CenterCrop(128), T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.201])])
    elif name == 'echo_256':
        return T.Compose([T.Resize((256, 256)), T.ToTensor()])
    else:
        raise ValueError(f'Unknown transform: {name}')