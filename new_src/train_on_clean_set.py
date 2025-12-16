import torch
import os, sys
from torchvision import transforms
import argparse
from torch import nn
from utils import tools
from src import config


parser = argparse.ArgumentParser()
parser.add_argument('-dataset', type=str, required=False, default=config.parser_default['dataset'],
                    choices=config.parser_choices['dataset'])
parser.add_argument('-log', default=False, action='store_true')
parser.add_argument('-seed', type=int, required=False, default=config.seed)

args = parser.parse_args()

tools.setup_seed(args.seed)
# os.environ["CUDA_VISIBLE_DEVICES"] = "%s" % args.devices
if args.log:
    out_path = 'logs'
    if not os.path.exists(out_path):
        os.mkdir(out_path)
    out_path = os.path.join(out_path, '%s_seed=%s' % (args.dataset, args.seed))
    if not os.path.exists(out_path):
        os.mkdir(out_path)
    fout = open(out_path, 'w')
    ferr = open('/dev/null', 'a')
    sys.stdout = fout
    sys.stderr = ferr

batch_size = 128
kwargs = {'num_workers': 12, 'pin_memory': True, 'persistent_workers': True}



if args.dataset == 'cifar10':

    num_classes = 10

    data_transform_aug = transforms.Compose([
                                    transforms.RandomHorizontalFlip(),
                                    transforms.RandomCrop(32, 4),
                                    transforms.ToTensor(),
                                    transforms.Normalize([0.4914, 0.4822, 0.4465], [0.247, 0.243, 0.261]),
                                ])

    data_transform_no_aug = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.4914, 0.4822, 0.4465], [0.247, 0.243, 0.261]),
    ])

    trigger_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.4914, 0.4822, 0.4465], [0.247, 0.243, 0.261])
    ])

    momentum = 0.9
    weight_decay = 1e-4
    milestones = [100, 150]
    epochs = 200
    learning_rate = 0.1

elif args.dataset == 'gtsrb':

    num_classes = 43

    data_transform_aug = transforms.Compose([
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize((0.3337, 0.3064, 0.3171), (0.2672, 0.2564, 0.2629))
    ])

    data_transform_no_aug = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.3337, 0.3064, 0.3171), (0.2672, 0.2564, 0.2629))
    ])

    trigger_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.3337, 0.3064, 0.3171), (0.2672, 0.2564, 0.2629))
    ])

    momentum = 0.9
    weight_decay = 1e-4
    epochs = 100
    milestones = [40, 80]
    learning_rate = 0.1

else:
    raise Exception("Invalid Dataset")


def load_dataloaders(args):
    train_set_dir = os.path.join('clean_data', args.dataset, 'train')
    train_set = tools.IMG_Dataset(
        data_dir=os.path.join(train_set_dir, 'data'),
        label_path=os.path.join(train_set_dir, 'labels'),
        transforms=data_transform_aug,
    )
    train_loader = torch.utils.data.DataLoader(
        train_set,
        batch_size=batch_size, shuffle=True, **kwargs,
    )

    test_set_dir = os.path.join('clean_data', args.dataset, 'test')
    test_set_img_dir = os.path.join(test_set_dir, 'data')
    test_set_label_path = os.path.join(test_set_dir, 'labels')
    test_set = tools.IMG_Dataset(data_dir=test_set_img_dir, label_path=test_set_label_path,
                                    transforms=data_transform_no_aug)
    test_set_loader = torch.utils.data.DataLoader(
        test_set,
        batch_size=batch_size, shuffle=True, **kwargs)

    return train_loader, test_set_loader


def load_model(args):
    arch = config.arch[args.dataset]

    model = arch(num_classes=num_classes)
    # model = nn.DataParallel(model)
    model = model.cuda()
    model_dir = os.path.join('models', args.dataset, 'clean_model.pth')
    print(f"Will save to '{model_dir}'.")
    if os.path.exists(model_dir): # exit if there is an already trained model
        tools.test(model=model, test_loader=test_set_loader, poison_test=False, num_classes=num_classes, source_classes=None)
        raise ValueError("there is already a trained model")

    return model, model_dir


if __name__ == "__main__":
    train_loader, test_set_loader = load_dataloaders(args)
    model, model_dir = load_model(args)

    criterion = nn.CrossEntropyLoss().cuda()
    optimizer = torch.optim.SGD(model.parameters(), learning_rate, momentum=momentum, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones)

    for epoch in range(1, epochs+1):

        loss_epoch = 0
        model.train()
        for batch_idx, (data, target) in enumerate(train_loader):
            optimizer.zero_grad()
            data, target = data.cuda(), target.cuda()  # train set batch
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            loss_epoch += loss.item() / len(train_loader)
        scheduler.step()
        print('[Epoch]:%d, Loss:%f' % (epoch, loss_epoch))

        if epoch % 20 == 0:
            # Test
            tools.test(model=model, test_loader=test_set_loader, poison_test=False, num_classes=num_classes, source_classes=None)
            torch.save(model.state_dict(), model_dir)

    torch.save(model.state_dict(), model_dir)
