import os
import json
import argparse
from tqdm import tqdm

import torch
from torchvision import transforms
import matplotlib.pyplot as plt

from src import config
from utils import supervisor, tools
from new_src.robust_stats import robust_mean, robust_covariance


def load_model(args):
    num_classes = 10
    arch = config.arch[args["dataset"]]
    model: torch.nn.Module = arch(num_classes=num_classes)
    model_dir = os.path.join(
        'models', args["dataset"], args["trigger"][:-4],
        f'adap_blend_poison_{args["poison_rate"]}_cover_{args["cover_rate"]}.pth',
    )
    checkpoint = torch.load(model_dir)
    model.load_state_dict(checkpoint)
    model = model.cuda()
    return model


def test_experiment(args):
    # preliminares
    batch_size = 256
    kwargs = {'num_workers': 8, 'pin_memory': True}
    data_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.4914, 0.4822, 0.4465], [0.247, 0.243, 0.261]),
    ])
    poison_transform = supervisor.get_poison_transform(
        poison_type=args["poison_type"], dataset_name=args["dataset"],
        target_class=config.target_class[args["dataset"]], trigger_transform=data_transform,
        is_normalized_input=True, alpha=args["alpha"], trigger_name=args["trigger"], args=args,
    )
    model = load_model(args)

    # get test data
    test_set_dir = os.path.join('clean_data', args["dataset"], 'test')
    test_set_img_dir = os.path.join(test_set_dir, 'data')
    test_set_label_path = os.path.join(test_set_dir, 'labels')
    test_set = tools.IMG_Dataset(
        data_dir=test_set_img_dir, label_path=test_set_label_path, transforms=data_transform,
    )
    test_set_loader = torch.utils.data.DataLoader(
        test_set, batch_size=batch_size, shuffle=True, **kwargs,
    )

    # run test
    clean_acc, poison_acc = tools.test(
        model=model, test_loader=test_set_loader, poison_test=True,
        poison_transform=poison_transform, num_classes=10, source_classes=None,
    )
    return clean_acc, poison_acc


def robust_normalize(X, eps):
    """
    `X` should be a (n, d) array
    Try 30d PCA, then 21d, then 15d, then give up
    """
    X_np = X.T.numpy()  # (d, n)
    mean = robust_mean(X_np, eps=eps, tau=0.1, nu=1)
    for k in [30, 21, 15]:
        try:
            cov = robust_covariance(X_np, eps=eps*2, tau=0.1, k=k)
            break
        except RuntimeError as e:
            print(f"ERROR: {e}")
    else:
        print("Skipping this experiment")
        return X
    L, Q = torch.linalg.eigh(torch.from_numpy(cov))
    Y = X - torch.from_numpy(mean).unsqueeze(0)
    Y = Y @ Q @ torch.diag(1 / torch.sqrt(L))
    return Y


def plot_hist(Y, v1, v2, n_poison, args):
    plt.figure(figsize=(6, 4.5))
    plt.ylim([0, 300])

    plt.hist((Y @ v1)[n_poison:], color='blue', bins=10, alpha=0.5, label='Clean', edgecolor='black')
    plt.hist((Y @ v1)[:n_poison], color='red', bins=10, alpha=0.5, label='Poison', edgecolor='black')

    plt.title(f"First eig. trigger={args["trigger"]}, eps={args["poison_rate"]}, eta={args["cover_rate"]}")
    plt.xlabel("Correlation")
    plt.ylabel("Frequency")
    plt.legend()
    plt.show()

    plt.figure(figsize=(6, 4.5))
    plt.ylim([0, 300])

    plt.hist((Y @ v2)[n_poison:], color='blue', bins=10, alpha=0.5, label='Clean', edgecolor='black')
    plt.hist((Y @ v2)[:n_poison], color='red', bins=10, alpha=0.5, label='Poison', edgecolor='black')

    plt.title(f"Second eig. trigger={args["trigger"]}, eps={args["poison_rate"]}, eta={args["cover_rate"]}")
    plt.xlabel("Correlation")
    plt.ylabel("Frequency")
    plt.legend()
    plt.show()


def clean_experiment(args):
    # preliminares
    batch_size = 256
    kwargs = {'num_workers': 6, 'pin_memory': True}
    target_class = 0
    model = load_model(args)

    # get dataset
    poison_set_dir = os.path.join(
        "poisoned_train_set", args["dataset"],
        f"{args["poison_type"]}_{args["poison_rate"]:.3f}_alpha={args["alpha"]:.3f}_cover={args["cover_rate"]:.3f}_trigger={args["trigger"]}",
    )
    poisoned_set_img_dir = os.path.join(poison_set_dir, 'data')
    poisoned_set_label_path = os.path.join(poison_set_dir, 'labels')
    poison_indices_path = os.path.join(poison_set_dir, 'poison_indices')
    data_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.4914, 0.4822, 0.4465], [0.247, 0.243, 0.261]),
    ])
    poisoned_set = tools.IMG_Dataset(
        data_dir=poisoned_set_img_dir, label_path=poisoned_set_label_path, transforms=data_transform,
    )
    poisoned_set_loader = torch.utils.data.DataLoader(
        poisoned_set, batch_size=batch_size, shuffle=False, **kwargs,
    )
    poison_indices = torch.tensor(torch.load(poison_indices_path))

    # get deep features
    all_features = []
    all_targets = []
    for data, target in tqdm(poisoned_set_loader, desc="Obtaining deep features"):
        data, target = data.cuda(), target.cuda()
        _, feature = model.forward(data, return_hidden=True)
        all_features.append(feature.cpu())
        all_targets.append(target.cpu())

    all_features = torch.cat(all_features, dim=0)
    all_targets = torch.cat(all_targets, dim=0)

    # get features for target class
    all_poison = torch.zeros(all_features.shape[0], dtype=torch.bool)
    all_poison[poison_indices] = True

    clean_features = all_features[(~all_poison) & (all_targets == target_class)]
    poison_features = all_features[all_poison]
    class_features = torch.cat([poison_features, clean_features], dim=0)

    X = class_features  # (n, d); poison are the first n_poison
    n_poison = len(poison_indices)

    # normalize and find suspected poison
    print("Calculating robust mean and covariance...")
    eps = args["poison_rate"] * 10  # outliers in class
    n_removed = int(2.0 * eps * X.shape[0])
    Y = robust_normalize(X, eps)

    _, _, V = torch.svd(Y, compute_uv=True, some=False)
    v1, v2 = V[:, 0], V[:, 1]
    scores1 = (Y @ v1)**2
    scores2 = (Y @ v2)**2
    plot_hist(Y, v1, v2, n_poison, args)

    # summarize results
    suspects1 = torch.topk(scores1, k=n_removed).indices.tolist()
    poison_removed1 = sum(s < n_poison for s in suspects1)
    suspects2 = torch.topk(scores2, k=n_removed).indices.tolist()
    suspects_plus = set(suspects1) | set(suspects2)
    poison_removed2 = sum(s < n_poison for s in suspects_plus)

    print(
        f"Done! Removed {n_removed} points\n"
        f"SPECTRE cleaned {poison_removed1 / n_poison:1%}\n"
        f"SPECTRE+ cleaned {poison_removed2 / n_poison:1%}\n"
    )
    return n_poison - poison_removed1, n_poison - poison_removed2


def main(test=False, clean=False, save=False):
    # process list of experiments
    with open('new_src\\results.json', 'r') as f:
        experiment_dics = json.load(f)
    experiment_args = [
        {
            "dataset": "cifar10",
            "poison_type": "adaptive_blend",
            "poison_rate": dic["eps"],
            "cover_rate": dic["eta"],
            "trigger": dic["trigger"],
            "alpha": config.parser_default["alpha"]
        } for dic in experiment_dics
    ]

    if test:
        for args, dic in zip(experiment_args[1:], experiment_dics[1:]):
            clean_acc, poison_acc = test_experiment(args)
            dic["acc_clean"] = round(clean_acc * 100, ndigits=2)
            dic["acc_poison"] = round(poison_acc * 100, ndigits=2)

    if clean:
        for args, dic in zip(experiment_args[1:], experiment_dics[1:]):
            with torch.no_grad():
                poison_left_1, poison_left_2 = clean_experiment(args)
            dic["left_spectre"] = poison_left_1
            dic["left_spectre+"] = poison_left_2

    if save:
        with open('new_src\\results.json', 'w') as f:
            json.dump(experiment_dics, f, indent=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    main(test=args.test, clean=args.clean, save=args.save)
