""""""

import os
from math import ceil
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
import torchvision.transforms as transforms
from torchvision.datasets import CIFAR10, CIFAR100, FashionMNIST, SVHN


# 工具类与辅助函数
def _ensure_dir(path: str):
    """确保路径存在"""
    os.makedirs(os.path.dirname(path), exist_ok=True)


def _download_data(dataset_name: str, root: str = "./dataset"):
    """下载并返回指定数据集及其 transform"""
    if dataset_name == "CIFAR100":
        mean, std = (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)
        dataset_cls = CIFAR100
        dataset_type = "cifar"
    elif dataset_name == "CIFAR10":
        mean, std = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
        dataset_cls = CIFAR10
        dataset_type = "cifar"
    elif dataset_name == "FashionMNIST":
        mean, std = (0.2860,), (0.3530,)
        dataset_cls = FashionMNIST
        dataset_type = "mnist"
    elif dataset_name == "SVHN":
        mean, std = (0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970)
        dataset_cls = SVHN
        dataset_type = "svhn"
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    # 根据图片类型设置增强
    if dataset_type in ["cifar", "svhn"]:

        transform_train = transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )

    else:  # FashionMNIST

        transform_train = transforms.Compose(
            [
                transforms.RandomCrop(28, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )


    transform_test = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )

    # 下载数据
    if dataset_type == "svhn":

        trainset = dataset_cls(
            root=root,
            split="train",
            download=True,
            transform=None
        )

        testset = dataset_cls(
            root=root,
            split="test",
            download=True,
            transform=None
        )

        # 兼容 CIFAR/Fashion 的接口
        trainset.targets = trainset.labels
        testset.targets = testset.labels

    else:

        trainset = dataset_cls(
            root=root,
            train=True,
            download=True,
            transform=None
        )

        testset = dataset_cls(
            root=root,
            train=False,
            download=True,
            transform=None
        )

    return trainset, testset, transform_train, transform_test


class TransformSubset(Dataset):
    """支持自定义 transform 的 Dataset 子集"""

    def __init__(self, subset: Subset, transform=None):
        self.subset = subset
        self.transform = transform

    def __getitem__(self, idx):
        x, y = self.subset[idx]
        return (self.transform(x) if self.transform else x), y

    def __len__(self):
        return len(self.subset)


# 主类：DatasetManager
class DatasetManager:

    def __init__(
        self,
        root="./dataset",
        dataset_name="CIFAR10",
        save_path="./shared/splits.npz",
    ):
        self.root = root
        self.dataset_name = dataset_name
        self.save_path = save_path

        self.trainset, self.testset, self.transform_train, self.transform_test = (
            _download_data(dataset_name, root)
        )

    def _split_indices(self, rng, indices, ratio):
        """通用划分函数"""
        indices = np.array(indices, copy=True)
        n = int(len(indices) * ratio)
        rng.shuffle(indices)
        return indices[:n], indices[n:]

    def _split_dirichlet(self, rng, indices, num_partition, alpha):
        """
        Sample-level Dirichlet non-IID partition.
        Each client samples data according to its own Dirichlet class distribution.
        """
        targets = np.asarray(self.trainset.targets, dtype=np.int64)
        num_classes = targets.max() + 1
        partitions = [[] for _ in range(num_partition)]

        # 按类别组织全局索引池
        class_indices = [
            indices[targets[indices] == c].tolist() for c in range(num_classes)
        ]

        for c in range(num_classes):
            rng.shuffle(class_indices[c])

        # 每个 client 一个类别分布
        client_class_probs = rng.dirichlet(
            alpha=np.full(num_classes, alpha), size=num_partition
        )  # (K, C)

        # 记录每个 client 还需要多少样本
        total_samples = len(indices)
        avg_size = total_samples // num_partition
        client_sizes = [avg_size] * num_partition

        # 把剩余样本随机分配
        for i in range(total_samples - avg_size * num_partition):
            client_sizes[i % num_partition] += 1

        # 逐 client 抽样
        for k in range(num_partition):
            probs = client_class_probs[k]
            probs = probs / probs.sum()

            for _ in range(client_sizes[k]):
                # 按类别分布选一个 class
                c = rng.choice(num_classes, p=probs)

                # 如果该类已经空了，退化为全局随机
                if len(class_indices[c]) == 0:
                    non_empty = [
                        i for i in range(num_classes) if len(class_indices[i]) > 0
                    ]
                    c = rng.choice(non_empty)

                idx = class_indices[c].pop()
                partitions[k].append(idx)

        return [np.asarray(p, dtype=np.int64) for p in partitions]

    # 主划分逻辑
    def partition_data(
        self,
        num_partition=10,
        partition_method="iid",
        alpha=0.5,
        central_val=True,
        central_val_ratio=0.1,
        public=True,
        public_ratio=0.05,
        overwrite=False,
        seed=42,
    ):
        rng = np.random.default_rng(seed)

        _ensure_dir(self.save_path)
        if os.path.exists(self.save_path) and not overwrite:
            print(f"[data] Found existing split: {self.save_path}")
            return

        print(f"[data] Generating partitions ({partition_method})")

        # 全体样本索引
        all_indices = np.arange(len(self.trainset), dtype=np.int64)
        rng.shuffle(all_indices)

        # 公共数据集
        public_idx = np.array([], dtype=np.int64)
        remain = all_indices

        if public:
            public_idx, remain = self._split_indices(rng, remain, public_ratio)
            print(f"[data] Public samples: {len(public_idx)}")

        # 中央验证集
        central_idx = np.array([], dtype=np.int64)
        if central_val:
            central_idx, remain = self._split_indices(rng, remain, central_val_ratio)
            print(f"[data] Central validation samples: {len(central_idx)}")

        # 客户端划分
        remain = np.asarray(remain, dtype=np.int64)  # defensive

        if partition_method == "dirichlet":
            train_parts = self._split_dirichlet(rng, remain, num_partition, alpha)
        else:
            raise ValueError(f"Unknown partition method: {partition_method}")

        # 保存
        train_parts = [np.asarray(p, dtype=np.int64) for p in train_parts]

        np.savez(
            self.save_path,
            train_partitions=np.array(train_parts, dtype=object),
            public_indices=np.asarray(public_idx, dtype=np.int64),
            central_val_indices=np.asarray(central_idx, dtype=np.int64),
        )
        print(f"[data] Split saved → {self.save_path}")

    def _load_split_file(self):
        if not os.path.exists(self.save_path):
            raise FileNotFoundError(f"[data] Split file not found: {self.save_path}")
        return np.load(self.save_path, allow_pickle=True)

    def load_partition(self, cid, batch_size=64):
        """加载指定客户端的 train 数据"""
        data = self._load_split_file()
        train_idx = data["train_partitions"][cid]

        train_ds = TransformSubset(
            Subset(self.trainset, train_idx),
            transform=self.transform_train,
        )

        return (
            DataLoader(train_ds, batch_size=batch_size, shuffle=True),
            ceil(len(train_ds) / batch_size),
        )

    def load_public(self, batch_size=64, num_batches=None, shuffle=False):
        """加载公共数据集"""
        data = self._load_split_file()
        idx = data.get("public_indices", None)
        if idx is None or len(idx) == 0:
            print("[warn] No public dataset found.")
            return None
        ds = TransformSubset(Subset(self.trainset, idx), transform=self.transform_train)
        if num_batches:
            batch_size = ceil(len(ds) / num_batches)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    def load_central_val(self, batch_size=64, shuffle=False):
        """加载中央验证集"""
        data = self._load_split_file()
        idx = data.get("central_val_indices", None)
        if idx is None or len(idx) == 0:
            print("[warn] No central validation dataset found.")
            return None
        ds = TransformSubset(Subset(self.trainset, idx), transform=self.transform_test)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    def print_split_distribution(self, show_public=True):
        """打印各客户端 / 公共集 / 中央验证集的类别分布"""
        data = self._load_split_file()
        targets = np.asarray(self.trainset.targets, dtype=np.int64)
        num_classes = int(targets.max() + 1)

        print("\n===== Dataset Split Distribution =====")

        # --- 客户端训练集 ---
        train_parts = data["train_partitions"]
        for cid, idxs in enumerate(train_parts):
            idxs = np.asarray(idxs, dtype=np.int64)
            if len(idxs) == 0:
                print(f"Client {cid:2d} | n=   0 | Class dist=[]")
                continue

            labels = targets[idxs]
            counts = np.bincount(labels, minlength=num_classes)
            dist = counts / counts.sum()
            print(
                f"Client {cid:2d} | n={len(idxs):4d} | Class dist={np.round(dist, 3).tolist()}"
            )

        # --- 公共集 ---
        if show_public and "public_indices" in data and len(data["public_indices"]) > 0:
            pub_idx = np.asarray(data["public_indices"], dtype=np.int64)
            labels = targets[pub_idx]
            counts = np.bincount(labels, minlength=num_classes)
            dist = counts / counts.sum()
            print(f"\n[Public] n={len(pub_idx):4d} | Dist={np.round(dist, 3).tolist()}")

        # --- 中央验证集 ---
        if "central_val_indices" in data and len(data["central_val_indices"]) > 0:
            val_idx = np.asarray(data["central_val_indices"], dtype=np.int64)
            labels = targets[val_idx]
            counts = np.bincount(labels, minlength=num_classes)
            dist = counts / counts.sum()
            print(
                f"[Central Val] n={len(val_idx):4d} | Dist={np.round(dist, 3).tolist()}"
            )

        print("=======================================\n")

    def get_trainset(self):
        return self.trainset, self.transform_train

    def get_testset(self):
        return self.testset, self.transform_test

    def get_dataset_name(self):
        return self.dataset_name

    def get_save_path(self):
        return self.save_path

    def delete_split_file(self):
        if os.path.exists(self.save_path):
            os.remove(self.save_path)
            print(f"[data] Deleted split file → {self.save_path}")


def data_partition(
    num_clients: int,
    data_config: dict,
    seed: int
):
    # partition data
    dm = DatasetManager(dataset_name=data_config["name"])
    dm.partition_data(
        num_partition=num_clients,
        partition_method=data_config["partition-method"],
        alpha=data_config["alpha"],
        central_val=data_config["central-val"],
        central_val_ratio=data_config["central-val-ratio"],
        public=data_config["public"],
        public_ratio=data_config["public-ratio"],
        overwrite=data_config["overwrite"],
        seed=seed,
    )
    publicloader = dm.load_public()

    dm.print_split_distribution()

    return dm, publicloader


def load_datasets(cid: int, name: str):
    """Load local datasets for given client."""
    dm = DatasetManager(dataset_name=name)
    trainloader, _ = dm.load_partition(cid=cid)
    return trainloader


def load_public(name: str):
    dm = DatasetManager(dataset_name=name)
    publicloader = dm.load_public()
    return publicloader


def load_client_valloader(
    dataset_name: str, client_trainloader, batch_size: int = 64
):
    """
    为单个客户端生成本地测试集（valloader）。

    参数：
        dataset_name: str, 数据集名称，如 "CIFAR10"
        client_trainloader: DataLoader, 客户端本地训练集
        batch_size: int, 测试集 DataLoader batch_size

    返回：
        client_valloader: DataLoader, 客户端本地测试集，只包含客户端拥有的类别
    """
    # 1. 加载全局测试集
    dm = DatasetManager(dataset_name=dataset_name)
    testset, transform_test = dm.get_testset()
    testset.transform = transform_test

    # 2. 找到客户端拥有的类别
    client_classes = set()
    for _, y in client_trainloader:
        client_classes.update(y.tolist())

    # 3. 从全局测试集中挑选客户端类别的样本索引
    indices = [i for i, (_, y) in enumerate(testset) if y in client_classes]

    # 4. 构建客户端测试子集
    client_testset = Subset(testset, indices)

    # 5. 构建 DataLoader
    client_valloader = DataLoader(client_testset, batch_size=batch_size, shuffle=False)

    return client_valloader