import os
import torch
from torchvision import datasets, transforms
from torchvision.utils import save_image
from tqdm import tqdm

def save_split(dst_dir, dataset):
    os.makedirs(os.path.join(dst_dir, "data"), exist_ok=True)

    labels = []
    for i, (img, label) in enumerate(tqdm(dataset, desc=f"Saving to {dst_dir}")):
        save_path = os.path.join(dst_dir, "data", f"{i}.png")
        save_image(img, save_path)
        labels.append(label)

    torch.save(torch.tensor(labels), os.path.join(dst_dir, "labels"))


def prepare_cifar10(root="./data/cifar10"):
    train_dir = os.path.join(root, "train")
    test_dir  = os.path.join(root, "test")

    transform = transforms.ToTensor()

    trainset = datasets.CIFAR10(root=root, train=True,  download=True, transform=transform)
    testset  = datasets.CIFAR10(root=root, train=False, download=True, transform=transform)

    save_split(train_dir, trainset)
    save_split(test_dir,  testset)


if __name__ == "__main__":
    prepare_cifar10()
