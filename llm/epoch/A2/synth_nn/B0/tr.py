import torchvision.transforms as transforms

def transform(hp):
    transform_type = hp.get('transform', 'norm_32')
    if transform_type == 'norm_32':
        norm = ((0.1307, 0.3081), (0.1307, 0.3081))
    elif transform_type == 'norm_255':
        norm = ((0.0, 0.0), (1.0, 1.0))
    else:
        raise ValueError(f'Unknown normalization type: {transform_type}')
    use_flip = 'flip' in transform_type
    transforms_list = []
    if use_flip:
        transforms_list.append(transforms.RandomHorizontalFlip())
    transforms_list.extend([transforms.Resize(32), transforms.CenterCrop(32), transforms.ToTensor(), transforms.Normalize(*norm)])
    return transforms.Compose(transforms_list)