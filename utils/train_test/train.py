"""train"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.optim import SGD, Optimizer


EPS = 1e-8


# ===== Train Method =====


# FedAvg
def train(net, trainloader, epochs, lr, device):
    """Standard training function."""

    net.to(device)
    criterion = torch.nn.CrossEntropyLoss().to(device)

    optimizer = torch.optim.SGD(
        net.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4
    )

    net.train()
    # print(f"[train] Start training for {epochs} epochs on {device}")

    total_loss = 0.0
    total_batches = len(trainloader)

    for epoch in range(epochs):
        for images, labels in trainloader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = net(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

    avg_loss = total_loss / (epochs * total_batches)

    return avg_loss


# FedProx
def train_fedprox(net, trainloader, epochs, lr, device, mu=0.01):
    """
    FedProx local training.
    net: local model
    mu: FedProx coefficient
    """

    net.to(device)
    criterion = torch.nn.CrossEntropyLoss().to(device)

    optimizer = torch.optim.SGD(
        net.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4
    )

    # 固定全局模型参数（不更新）
    global_params = {
        name: param.detach().clone() for name, param in net.named_parameters()
    }

    net.train()

    total_loss = 0.0
    total_batches = len(trainloader)

    for epoch in range(epochs):
        for images, labels in trainloader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = net(images)
            ce_loss = criterion(outputs, labels)

            # proximal term
            prox_loss = 0.0
            for name, param in net.named_parameters():
                prox_loss += torch.norm((param - global_params[name]) ** 2)

            loss = ce_loss + (mu / 2.0) * prox_loss
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

    avg_loss = total_loss / (epochs * total_batches)

    return avg_loss


# SCAFFOLD
class ScaffoldOptimizer(SGD):
    """Implements SGD optimizer step function as defined in the SCAFFOLD paper."""

    def __init__(self, grads, step_size, momentum, weight_decay, param_to_name):
        super().__init__(
            grads, lr=step_size, momentum=momentum, weight_decay=weight_decay
        )
        self.param_to_name = param_to_name

    def step_custom(self, server_cv, client_cv):
        """Implement the custom step function fo SCAFFOLD."""
        # y_i = y_i - \eta * (g_i + c - c_i)  -->
        # y_i = y_i - \eta*(g_i + \mu*b_{t}) - \eta*(c - c_i)
        self.step()
        for group in self.param_groups:
            for par in group["params"]:
                name = self.param_to_name[par]
                par.data.add_(server_cv[name] - client_cv[name], alpha=-group["lr"])


def train_scaffold(net, trainloader, epochs, lr, device, server_c, c_i):
    """SCAFFOLD local training (with optimizer, minimal version)"""

    net.to(device)
    criterion = torch.nn.CrossEntropyLoss().to(device)

    param_to_name = {p: name for name, p in net.named_parameters()}

    optimizer = ScaffoldOptimizer(net.parameters(), lr, 0.9, 5e-4, param_to_name)

    # move control variates to device
    server_c = {k: v.to(device) for k, v in server_c.items()}
    c_i = {k: v.to(device) for k, v in c_i.items()}

    # 保存初始 global model
    w_old = {k: p.detach().clone() for k, p in net.named_parameters()}

    net.train()

    total_loss = 0.0
    steps = 0
    for epoch in range(epochs):
        for images, labels in trainloader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()

            outputs = net(images)
            loss = criterion(outputs, labels)
            loss.backward()

            optimizer.step_custom(server_c, c_i)

            steps += 1
            total_loss += loss.item()

    K = steps

    # update client control variate c_i_1 = c_i - c + 1/eta*K (x - y_i)
    new_c_i = {}
    for name, p in net.named_parameters():
        new_c_i[name] = (
            c_i[name] - server_c[name] + (1.0 / (K * lr)) * (w_old[name] - p.detach())
        ).cpu()

    # delta c
    delta_c = {k: (new_c_i[k] - c_i[k]).cpu() for k in new_c_i}

    avg_loss = total_loss / K

    return avg_loss, delta_c, new_c_i


# FedDyn
def update_prev_grads(alpha, net, prev_grads, global_params):
    """Update prev_grads for FedDyn."""
    for k, param in net.named_parameters():
        curr_param = param.detach().clone().flatten()
        prev_grads[k] = prev_grads[k] - alpha * (curr_param - global_params[k])
        prev_grads[k] = prev_grads[k].to(torch.device(torch.device("cpu")))

    return prev_grads


def train_feddyn(net, trainloader, epochs, lr, device, prev_grads: dict, alpha: float):

    net.to(device)
    criterion = torch.nn.CrossEntropyLoss().to(device)

    optimizer = torch.optim.SGD(
        net.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4
    )

    global_params = {
        k: val.detach().clone().flatten() for (k, val) in net.named_parameters()
    }

    for k, _ in net.named_parameters():
        prev_grads[k] = prev_grads[k].to(device)

    net.train()

    total_loss = 0.0
    total_batches = len(trainloader)

    for epoch in range(epochs):
        for images, labels in trainloader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = net(images)

            # CE loss L_k(theta)
            loss = criterion(outputs, labels)

            for k, param in net.named_parameters():
                curr_param = param.flatten()

                lin_penalty = torch.dot(curr_param, prev_grads[k])
                loss -= lin_penalty

                quad_penalty = (
                    alpha / 2.0 * torch.sum(torch.square(curr_param - global_params[k]))
                )
                loss += quad_penalty

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

    avg_loss = total_loss / (epochs * total_batches)

    new_v_i = update_prev_grads(alpha, net, prev_grads, global_params)

    return avg_loss, new_v_i


# ===== Distill Method =====


def gen_logits_from_publicloader(net, publicloader, device):
    """
    生成公共数据集的 logits

    返回：
        logits_np: (N_public, num_classes)
        顺序 == publicloader 的遍历顺序
    """
    # print(f"[gen_logits] Generating public logits...")
    net.eval()
    all_logits = []

    with torch.no_grad():
        for x, _ in publicloader:
            x = x.to(device)
            logits = net(x).cpu().numpy()
            all_logits.append(logits)

    # (N_public, num_classes)
    if all_logits:
        logits_np = np.vstack(all_logits)
    else:
        logits_np = np.empty((0,))

    return logits_np


class KDModule:
    def _kd(self, s_logits: torch.Tensor, t_logits: torch.Tensor, T: float):
        ps = F.log_softmax(s_logits / T, dim=1)
        pt = F.softmax(t_logits / T, dim=1)
        return F.kl_div(ps, pt, reduction="batchmean") * (T**2)


class LogitKD(KDModule):
    def __init__(self, T: float, alpha: float):
        super().__init__()
        self.T = T
        self.alpha = alpha

    def __call__(self, s_logits, t_logits):
        return self.alpha * self._kd(s_logits, t_logits, self.T)


class DualLogitKD(KDModule):
    def __init__(self, T: float, beta: float, alpha: float):
        super().__init__()
        self.T = T
        self.beta = beta
        self.alpha = alpha

    def __call__(self, s_logits, cluster_logits, server_logits):
        loss_c = self._kd(s_logits, cluster_logits, self.T)
        loss_s = self._kd(s_logits, server_logits, self.T)
        return self.alpha * (self.beta * loss_c + (1.0 - self.beta) * loss_s)


class MSELogitKD:
    def __init__(self, alpha: float):
        self.alpha = alpha

    def __call__(self, s_logits, t_logits):
        return self.alpha * F.mse_loss(
            s_logits,
            t_logits,
            reduction="mean",
        )
    

def distill_feddf(
    net,
    publicloader,
    client_logits,
    epochs: int,
    lr: float,
    T: float,
    alpha: float,
    device,   
):
    net.to(device)
    optimizer = torch.optim.SGD(
        net.parameters(), lr=lr, momentum=0.9, weight_decay=1e-3
    )

    client_logits = torch.from_numpy(client_logits).to(device).detach()

    kd = MSELogitKD(alpha=alpha)

    net.train()

    for epoch in range(epochs):
        total_loss = 0.0
        total_samples = 0

        idx_start = 0
        for x, _ in publicloader:

            x = x.to(device)
            bsz = x.size(0)

            optimizer.zero_grad()
            logits_student = net(x)

            t_client = client_logits[idx_start : idx_start + bsz]
            idx_start += bsz
            
            loss = kd(logits_student, t_client)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * bsz
            total_samples += bsz

        avg_loss = total_loss / max(total_samples, 1)
        print(f"[Epoch {epoch+1}/{epochs}] Avg KD loss: {avg_loss:.4f}")

# mtd
def distill_mtd(
    net,
    publicloader,
    cluster_logits,
    server_logits,
    epochs: int,
    lr: float,
    T: float,
    kd_type: str,
    alpha: float,
    beta: float,
    device,
):
    net.to(device)
    optimizer = torch.optim.SGD(
        net.parameters(), lr=lr, momentum=0.9, weight_decay=1e-3
    )

    cluster_logits = torch.from_numpy(cluster_logits).to(device).detach()
    server_logits = torch.from_numpy(server_logits).to(device).detach()

    if kd_type == "mix":
        kd = DualLogitKD(T=T, beta=beta, alpha=alpha)
    else:
        kd = LogitKD(T=T, alpha=alpha)

    net.train()

    for epoch in range(epochs):
        total_loss = 0.0
        total_samples = 0

        idx_start = 0
        for x, _ in publicloader:

            x = x.to(device)
            bsz = x.size(0)

            optimizer.zero_grad()
            logits_student = net(x)

            t_cluster = cluster_logits[idx_start : idx_start + bsz]
            t_server = server_logits[idx_start : idx_start + bsz]
            idx_start += bsz

            if kd_type == "mix":
                loss = kd(logits_student, t_cluster, t_server)
            else:
                loss = kd(logits_student, t_cluster)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * bsz
            total_samples += bsz

        avg_loss = total_loss / max(total_samples, 1)
        print(f"[Epoch {epoch+1}/{epochs}] Avg KD loss: {avg_loss:.4f}")