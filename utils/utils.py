"""Just put it here without knowing where to place it."""

import random
import math

import numpy as np
import torch


def unflatten_config(flat_cfg):
    nested = {}
    for k, v in flat_cfg.items():
        keys = k.split(".")
        d = nested
        for kk in keys[:-1]:
            if kk not in d:
                d[kk] = {}
            d = d[kk]
        d[keys[-1]] = v
    return nested


def write_config(logs, config_dict, indent=0):
    """递归打印配置字典"""
    for k, v in config_dict.items():
        if isinstance(v, dict):
            logs.write(" " * indent + f"[{k}]\n")
            write_config(logs, v, indent + 2)
        else:
            logs.write(" " * indent + f"{k} = {v}\n")


def sample_clients(
    num_clients: int, num_nodes: int, selected_clients: list[int] = None
) -> tuple[list[int]]:

    all_clients = list(range(num_clients))
    if selected_clients is not None:
        remaining_clients = [c for c in all_clients if c not in selected_clients]
        if len(remaining_clients) < num_nodes:
            # 如果剩余数量不足
            # print(
            #     f"[sample_clients] Warning: only {len(remaining_clients)} remaining clients."
            # )
            sampled_clients = remaining_clients
        else:
            sampled_clients = random.sample(remaining_clients, num_nodes)

        selected_clients.extend(sampled_clients)
    else:
        sampled_clients = random.sample(all_clients, num_nodes)

    return sampled_clients


def cosine_lr_decay(t, T, lr_max=0.01, lr_min=0.001):
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * t / T))


def exp_lr_decay(t, lr0=0.01, gamma=0.998):
    return lr0 * (gamma ** t)


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
