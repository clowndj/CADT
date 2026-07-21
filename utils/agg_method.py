"""Aggregation method"""

import copy
from collections import OrderedDict, defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from flwr.app import (
    Array,
    ArrayRecord,
    RecordDict,
)

# Local modules
from utils.cluster_method import (
    cluster_disue,
    cluster_cadt,
    flatten_params,
)
from utils.distillation.logits_aggregation import (
    aggregate_logits_dispersion,
    aggregate_logits,
    evaluate_probs_numpy,
    softmax_numpy
)
from utils.model.manager import load_model
from utils.train_test.train import (
    distill_mtd,
    distill_feddf,
    gen_logits_from_publicloader,
)

import numpy as np


# FedAvg / Fedprox
def agg_fedavg(
    records: list[RecordDict],
    array_name: str,
    weighted_name: str,
):
    global_params = {}
    total_weight = 0

    for record in records:
        # Get the first (and only) MetricRecord in the record
        metric = next(iter(record.metric_records.values()))
        weight = float(metric[weighted_name])

        if array_name in record.array_records:
            array_dict = record.array_records[array_name]

            for key, arr in array_dict.items():
                v = arr.numpy()

                global_params.setdefault(key, np.zeros_like(v))
                global_params[key] += v * weight

            total_weight += weight

    if total_weight > 0:
        for key in global_params:
            global_params[key] /= total_weight

    arrays = ArrayRecord(
        OrderedDict({k: Array(np.asarray(v)) for k, v in global_params.items()})
    )

    global_arrays = arrays

    return global_arrays


# SCAFFOLD
def agg_scaffold(
    records: list[RecordDict],
    array_name: str,
    weighted_name: str,
    # SCAFFOLD
    server_c,
    total_clients: int,
):
    global_params = {}
    total_weight = 0

    # 用于累计 Δc
    delta_c_sum = {}

    for record in records:
        # Get the first (and only) MetricRecord in the record
        metric = next(iter(record.metric_records.values()))
        weight = float(metric[weighted_name])

        if array_name in record.array_records:
            array_dict = record.array_records[array_name]

            for key, arr in array_dict.items():
                v = arr.numpy()

                global_params.setdefault(key, np.zeros_like(v))
                global_params[key] += v * weight

            total_weight += weight

        if "delta_c" in record.array_records:
            delta_dict = record.array_records["delta_c"]

            for key, arr in delta_dict.items():
                v = arr.numpy()

                delta_c_sum.setdefault(key, np.zeros_like(v))
                delta_c_sum[key] += v

    if total_weight > 0:
        for key in global_params:
            global_params[key] /= total_weight

    arrays = ArrayRecord(
        OrderedDict({k: Array(np.asarray(v)) for k, v in global_params.items()})
    )

    # update
    for key, arr in server_c.items():
        delta_avg = delta_c_sum[key] / total_clients
        server_c[key] = Array(arr.numpy() + delta_avg)

    global_arrays = arrays

    return global_arrays, server_c


# FedDyn
def agg_feddyn(
    records: list[RecordDict],
    array_name: str,
    weighted_name: str,
    # FedDyn
    alpha: float,
    H_dict: dict,
    prev_global,
    total_clients: int,
):
    global_params = {}
    total_weight = 0

    for record in records:
        # Get the first (and only) MetricRecord in the record
        metric = next(iter(record.metric_records.values()))
        weight = float(metric[weighted_name])

        if array_name in record.array_records:
            array_dict = record.array_records[array_name]

            for key, arr in array_dict.items():
                v = arr.numpy()

                global_params.setdefault(key, np.zeros_like(v))
                global_params[key] += v * weight

            total_weight += weight

    train_fraction = len(records) / total_clients

    if total_weight > 0:
        for key in global_params:
            global_params[key] /= total_weight

            H_dict[key] = H_dict[key] - alpha * train_fraction * (
                global_params[key] - prev_global[key]
            )

            global_params[key] -= H_dict[key] / alpha

    arrays = ArrayRecord(
        OrderedDict({k: Array(np.asarray(v)) for k, v in global_params.items()})
    )

    prev_global = {k: v.copy() for k, v in global_params.items()}

    return arrays, H_dict, prev_global


# FedDF
def agg_feddf(
    records: list[RecordDict],
    array_name: str,
    weighted_name: str,
    # distill
    use_distill: bool,
    distill_config: dict,
    model_name: str,
    num_classes: int,
    publicloader,
    # device
    device,        
):
    # params aggregation
    server_params = {}
    total_weight = 0

    client_logits_list = []
    client_weight_list = []

    for record in records:
        # Get the first (and only) MetricRecord in the record
        metric = next(iter(record.metric_records.values()))
        client_weight = float(metric[weighted_name])

        if array_name in record.array_records:
            array_dict = record.array_records[array_name]

            for key, arr in array_dict.items():
                v = arr.numpy()

                server_params.setdefault(key, np.zeros_like(v))
                server_params[key] += v * client_weight

            total_weight += client_weight

            if use_distill:
                client_model = load_model(
                    model_name=model_name,
                    num_classes=num_classes,
                    arrays=array_dict,
                    device=device
                )
                client_logits = gen_logits_from_publicloader(
                    net = client_model, publicloader=publicloader, device=device
                )
                client_logits_list.append(client_logits)
                client_weight_list.append(client_weight)

    if total_weight > 0:
        for key in server_params:
            server_params[key] /= total_weight

    server_arrays = ArrayRecord(
        OrderedDict({k: Array(np.asarray(v)) for k, v in server_params.items()})
    )
    global_arrays = server_arrays

    # distill
    if use_distill:

        # server model (student)
        server_model = load_model(
            model_name=model_name,
            num_classes=num_classes,
            arrays=server_arrays,
            device=device,
        )

        # server logits
        server_logits = gen_logits_from_publicloader(
            net=server_model, publicloader=publicloader, device=device
        )

        client_logits = aggregate_logits(
            client_logits_list, client_weight_list
        )

        # distill
        distill_mtd(
            net=server_model,
            publicloader=publicloader,
            cluster_logits=client_logits,
            server_logits=server_logits,
            epochs=distill_config["epochs"],
            lr=distill_config["lr"],
            T=distill_config["T"],
            kd_type=distill_config["kd-type"],
            alpha=distill_config["alpha"],
            beta=distill_config["beta"],
            device=device,
        )

        distill_model = ArrayRecord(server_model.state_dict())

        eta = distill_config["eta"]
        global_arrays = ArrayRecord(
            OrderedDict(
                {
                    k: Array((1 - eta) * arr.numpy() + eta * distill_model[k].numpy())
                    for k, arr in server_arrays.items()
                }
            )
        )

    return global_arrays


# FedFTG
def generate_labels(number, cls_num):
    labels = np.arange(number)
    proportions = cls_num / cls_num.sum()
    proportions = (np.cumsum(proportions) * number).astype(int)[:-1]
    labels_split = np.split(labels, proportions)
    for i in range(len(labels_split)):
        labels_split[i].fill(i)
    labels = np.concatenate(labels_split)
    np.random.shuffle(labels)
    return labels.astype(int)


def get_batch_weight(labels, cls_clnt_weight):
    bs = labels.size
    num_clients = cls_clnt_weight.shape[1]
    batch_weight = np.zeros((bs, num_clients))
    batch_weight[np.arange(bs), :] = cls_clnt_weight[labels, :]
    return batch_weight


def compute_backward_flow_G_dis(
    z,  # 生成器输入的随机噪声（latent vector）
    y_onehot,  # 生成器类别条件（one-hot）
    labels,  # 伪标签（对应 y_onehot 的索引形式）
    generator,  # 生成器 G
    student,  # 全局模型（global model）
    teacher,  # 客户端模型（teacher ensemble）
    weight,  # 样本加权系数（按客户端权重或样本重要性）
    num_clients,  # 客户端数量，用于规范化 diversity loss
    device="cpu",
):
    lambda_cls = 1.0
    lambda_dis = 1.0

    cls_criterion = nn.CrossEntropyLoss(reduction="mean").cuda()
    diversity_criterion = DiversityLoss(metric="l1").to(device)

    y = torch.tensor(labels, dtype=torch.long, device=device)

    fake = generator(z, y_onehot)

    t_logit = teacher(fake)
    s_logit = student(fake)

    loss_md = -torch.mean(
        torch.mean(torch.abs(s_logit - t_logit.detach()), dim=1) * weight
    )

    loss_cls = torch.mean(cls_criterion(t_logit, y) * weight.squeeze())
    loss_ap = diversity_criterion(z.view(z.shape[0], -1), fake)
    loss = loss_md + lambda_cls * loss_cls + lambda_dis * loss_ap / num_clients
    loss.backward()

    return loss, loss_md, loss_cls, loss_ap


class DiversityLoss(nn.Module):
    """
    Diversity loss for improving the performance.
    """

    def __init__(self, metric):
        """
        Class initializer.
        """
        super().__init__()
        self.metric = metric
        self.cosine = nn.CosineSimilarity(dim=2)

    def compute_distance(self, tensor1, tensor2, metric):
        """
        Compute the distance between two tensors.
        """
        if metric == "l1":
            return torch.abs(tensor1 - tensor2).mean(dim=(2,))
        elif metric == "l2":
            return torch.pow(tensor1 - tensor2, 2).mean(dim=(2,))
        elif metric == "cosine":
            return 1 - self.cosine(tensor1, tensor2)
        else:
            raise ValueError(metric)

    def pairwise_distance(self, tensor, how):
        """
        Compute the pairwise distances between a Tensor's rows.
        """
        n_data = tensor.size(0)
        tensor1 = tensor.expand((n_data, n_data, tensor.size(1)))
        tensor2 = tensor.unsqueeze(dim=1)
        return self.compute_distance(tensor1, tensor2, how)

    def forward(self, noises, layer):
        """
        Forward propagation.
        """
        if len(layer.shape) > 2:
            layer = layer.view((layer.size(0), -1))
        layer_dist = self.pairwise_distance(layer, how=self.metric)
        noise_dist = self.pairwise_distance(noises, how="l2")
        return torch.exp(torch.mean(-noise_dist * layer_dist))


def agg_fedftg(
    records: list[RecordDict],
    array_name: str,
    weighted_name: str,
    # FedFTG
    enable_distill: bool,
    generator,
    model_name: str,
    num_classes=10,
    latent_dim: int = 100,
    batch_size: int = 64,
    iterations=10,
    steps_gen=1,
    steps_model=5,
    lr_gen=0.01,
    lr_model=0.01,
    # device
    device="cpu",
):
    global_params = {}
    total_weight = 0

    client_models = []
    client_label = []

    for record in records:
        # Get the first (and only) MetricRecord in the record
        metric = next(iter(record.metric_records.values()))
        weight = float(metric[weighted_name])

        if enable_distill:
            # Get the first (and only) ConfigRecord in the record
            config = next(iter(record.config_records.values()))
            client_label.append(config["label"])

        if array_name in record.array_records:
            array_dict = record.array_records[array_name]

            if enable_distill:
                model = load_model(
                    model_name=model_name,
                    num_classes=num_classes,
                    arrays=array_dict,
                    device=device,
                )
                model.eval()
                client_models.append(model)

            for key, arr in array_dict.items():
                v = arr.numpy()

                global_params.setdefault(key, np.zeros_like(v))
                global_params[key] += v * weight

            total_weight += weight

    if total_weight > 0:
        for key in global_params:
            global_params[key] /= total_weight

    arrays = ArrayRecord(
        OrderedDict({k: Array(np.asarray(v)) for k, v in global_params.items()})
    )

    if enable_distill:
        server_model = load_model(
            model_name=model_name, num_classes=num_classes, arrays=arrays, device=device
        )
        for params in server_model.parameters():
            params.requires_grad = True

        server_model = server_model.to(device)
        generator = generator.to(device)

        # Adam for generator, SGD for global model
        opt_G = torch.optim.Adam(generator.parameters(), lr=lr_gen)
        opt_S = torch.optim.SGD(
            server_model.parameters(), lr=lr_model, momentum=0.9, weight_decay=1e-3
        )

        num_clients = len(client_models)

        clnt_cls_num = np.array(client_label)  # (num_clients , num_classes)
        # 每个类别总数
        cls_num = np.sum(clnt_cls_num, axis=0)  # (num_classes,)
        # client-class 权重
        cls_clnt_weight = clnt_cls_num / (cls_num + 1e-6)
        # 转置
        cls_clnt_weight = cls_clnt_weight.T  # (num_classes , num_clients)

        labels_all = generate_labels(iterations * batch_size, cls_num)

        for e in range(iterations):

            labels = labels_all[e * batch_size : (e * batch_size + batch_size)]
            batch_weight = torch.tensor(
                get_batch_weight(labels, cls_clnt_weight), device=device
            )

            onehot = np.zeros((batch_size, num_classes))
            onehot[np.arange(batch_size), labels] = 1
            y_onehot = torch.tensor(onehot, device=device, dtype=torch.float32)
            z = torch.randn((batch_size, latent_dim, 1, 1), device=device)

            # train generator
            server_model.eval()
            generator.train()
            loss_G = 0
            loss_md_total = 0
            loss_cls_total = 0
            loss_ap_total = 0

            for _ in range(steps_gen):
                for client_id in range(num_clients):

                    t_model = client_models[client_id]
                    opt_G.zero_grad()

                    loss, loss_md, loss_cls, loss_ap = compute_backward_flow_G_dis(
                        z=z,
                        y_onehot=y_onehot,
                        labels=labels,
                        generator=generator,
                        student=server_model,
                        teacher=t_model,
                        weight=batch_weight[:, client_id],
                        num_clients=num_clients,
                        device=device,
                    )

                    loss_G += loss
                    loss_md_total += loss_md
                    loss_cls_total += loss_cls
                    loss_ap_total += loss_ap
                    opt_G.step()

            # train server model
            server_model.train()
            generator.eval()
            for _ in range(steps_model):

                opt_S.zero_grad()
                fake = generator(z, y_onehot).detach()

                s_logit = server_model(fake)
                t_logit_merge = torch.zeros_like(s_logit)

                for client_id in range(num_clients):
                    t_model = client_models[client_id]
                    t_logit = t_model(fake).detach()
                    prob = F.softmax(t_logit, dim=1)

                    t_logit_merge += prob * batch_weight[:, client_id].unsqueeze(1)

                loss_D = torch.mean(-F.log_softmax(s_logit, dim=1) * t_logit_merge)
                loss_D.backward()
                opt_S.step()

        arrays = ArrayRecord(server_model.state_dict())

    global_arrays = arrays

    return global_arrays, generator


# DISUE
def agg_disue(
    records: list[RecordDict],
    array_name: str,
    weighted_name: str,
    # DISUE
    prev_model,
    use_distill: bool,
    generator,
    model_name: str,
    num_classes=10,
    latent_dim: int = 100,
    batch_size: int = 64,
    iterations=10,
    steps_gen=1,
    steps_model=5,
    lr_gen=0.01,
    lr_model=0.01,
    # device
    device="cpu",
):
    # server model
    server_params = {}
    total_weight = 0

    for record in records:
        # Get the first (and only) MetricRecord in the record
        metric = next(iter(record.metric_records.values()))
        weight = float(metric[weighted_name])

        if array_name in record.array_records:
            array_dict = record.array_records[array_name]

            for key, arr in array_dict.items():
                v = arr.numpy()

                server_params.setdefault(key, np.zeros_like(v))
                server_params[key] += v * weight

            total_weight += weight

    if total_weight > 0:
        for key in server_params:
            server_params[key] /= total_weight

    server_arrays = ArrayRecord(
        OrderedDict({k: Array(np.asarray(v)) for k, v in server_params.items()})
    )
    global_arrays = server_arrays

    if use_distill:
        # Initialize
        cluster_info = defaultdict(
            lambda: {
                "arrays": ArrayRecord(),
                "params": {},
                "weights": 0,
                "model": None,
                "hist": np.zeros(num_classes),
            }
        )

        # Clustering
        client_to_cluster = cluster_disue(
            records=records,
            array_name=array_name,
            global_model=prev_model,
        )
        print(client_to_cluster)

        # --- Collect cluster info --- #
        for record in records:
            # Get the first (and only) MetricRecord in the record
            metric = next(iter(record.metric_records.values()))
            weight = float(metric[weighted_name])

            # Get the first (and only) ConfigRecord in the record
            config = next(iter(record.config_records.values()))
            cid = config["cid"]

            # Get cluster
            cluster_id = str(client_to_cluster[int(cid)])
            c_info = cluster_info[cluster_id]

            c_info["hist"] += np.array(config["label"])

            if array_name in record.array_records:
                array_dict = record.array_records[array_name]

                for key, arr in array_dict.items():
                    v = arr.numpy()

                    c_info["params"].setdefault(key, np.zeros_like(v))
                    c_info["params"][key] += v * weight

                c_info["weights"] += weight

        # --- Aggregation --- #
        for id, c_info in cluster_info.items():

            # params
            params = c_info["params"]
            weights = c_info["weights"]

            if weights > 0:
                for key in params:
                    params[key] = params[key] / weights

            c_info["arrays"] = ArrayRecord(
                OrderedDict({k: Array(np.asarray(v)) for k, v in params.items()})
            )

            model = load_model(
                model_name=model_name,
                num_classes=num_classes,
                arrays=c_info["arrays"],
                device=device,
            )
            model.eval()
            c_info["model"] = model

        # load server model
        server_model = load_model(
            model_name=model_name,
            num_classes=num_classes,
            arrays=server_arrays,
            device=device,
        )
        for params in server_model.parameters():
            params.requires_grad = True

        server_model = server_model.to(device)
        generator = generator.to(device)

        # Adam for generator, SGD for global model
        opt_G = torch.optim.Adam(generator.parameters(), lr=lr_gen)
        opt_S = torch.optim.SGD(
            server_model.parameters(), lr=lr_model, momentum=0.9, weight_decay=1e-3
        )

        cluster_ids = sorted(cluster_info.keys())
        num_clusters = len(cluster_info)

        # GLS
        global_hist = np.zeros(num_classes)
        for id, c_info in cluster_info.items():
            global_hist += c_info["hist"]

        # GWS
        cluster_hists = np.array(
            [cluster_info[cid]["hist"] for cid in cluster_ids]
        )  # shape: [num_clusters, num_classes]
        # sum over clusters (per class)
        class_total = cluster_hists.sum(axis=0)
        alpha = cluster_hists / (class_total + 1e-12)

        labels_all = generate_labels(iterations * batch_size, global_hist)

        for e in range(iterations):

            labels = labels_all[e * batch_size : (e * batch_size + batch_size)]
            batch_weight = torch.tensor(
                alpha[:, labels].T, device=device  # shape: [batch_size, num_clusters]
            )

            onehot = np.zeros((batch_size, num_classes))
            onehot[np.arange(batch_size), labels] = 1
            y_onehot = torch.tensor(onehot, device=device, dtype=torch.float32)
            z = torch.randn((batch_size, latent_dim, 1, 1), device=device)

            # train generator
            server_model.eval()
            generator.train()
            loss_G = 0
            loss_md_total = 0
            loss_cls_total = 0
            loss_ap_total = 0

            for _ in range(steps_gen):
                for k, cid in enumerate(cluster_ids):

                    t_model = cluster_info[cid]["model"]
                    opt_G.zero_grad()

                    loss, loss_md, loss_cls, loss_ap = compute_backward_flow_G_dis(
                        z=z,
                        y_onehot=y_onehot,
                        labels=labels,
                        generator=generator,
                        student=server_model,
                        teacher=t_model,
                        weight=batch_weight[:, k],
                        num_clients=num_clusters,
                        device=device,
                    )

                    loss_G += loss
                    loss_md_total += loss_md
                    loss_cls_total += loss_cls
                    loss_ap_total += loss_ap
                    opt_G.step()

            # train server model
            server_model.train()
            generator.eval()
            for _ in range(steps_model):

                opt_S.zero_grad()
                fake = generator(z, y_onehot).detach()

                s_logit = server_model(fake)
                t_logit_merge = torch.zeros_like(s_logit)

                for k, cid in enumerate(cluster_ids):
                    t_model = cluster_info[cid]["model"]
                    t_logit = t_model(fake).detach()
                    prob = F.softmax(t_logit, dim=1)

                    weight = batch_weight[:, k].unsqueeze(1)  # α_y^k
                    t_logit_merge += prob * weight

                loss_D = torch.mean(-F.log_softmax(s_logit, dim=1) * t_logit_merge)
                loss_D.backward()
                opt_S.step()

        arrays = ArrayRecord(server_model.state_dict())

        global_arrays = arrays

    return global_arrays, copy.deepcopy(global_arrays), generator


# CADT
def cadt_intra(
    records: list[RecordDict],
    array_name: str,
    weighted_name: str,
    client_to_cluster: dict,
    g_cluster_state: dict,
):
    cluster_state = defaultdict(
        lambda: {
            "params": {},
            "weight_sum": 0,
        }
    )

    for record in records:
        # Get the first (and only) MetricRecord in the record
        metric = next(iter(record.metric_records.values()))
        client_weight = float(metric[weighted_name])

        # Get the first (and only) ConfigRecord in the record
        config = next(iter(record.config_records.values()))
        cid = int(config["cid"])

        # Get cluster
        cluster_id = client_to_cluster[cid]
        state = cluster_state[cluster_id]

        if array_name in record.array_records:
            array_dict = record.array_records[array_name]

            for key, arr in array_dict.items():
                v = arr.numpy()

                state["params"].setdefault(key, np.zeros_like(v))
                state["params"][key] += v * client_weight

            state["weight_sum"] += client_weight

    for cluster_id, g_state in g_cluster_state.items():

        state = cluster_state[cluster_id]
        params = state["params"]
        weight_sum = state["weight_sum"]

        if weight_sum > 0:
            for key in params:
                params[key] /= weight_sum

                g_state["arrays"] = ArrayRecord(
                    OrderedDict({k: Array(np.asarray(v)) for k, v in params.items()})
                )

            g_state["weight_sum"] = weight_sum
        else:
            g_state["weight_sum"] = g_state["weight_sum"] * 0.3


def cadt_inter(
    server_arrays,
    cluster_state: defaultdict,
    distill_config: dict,
    model_name: str,
    num_classes: int,
    publicloader,
    device,
):
    # server model (student)
    server_model = load_model(
        model_name=model_name,
        num_classes=num_classes,
        arrays=server_arrays,
        device=device,
    )

    # server logits
    server_logits = gen_logits_from_publicloader(
        net=server_model, publicloader=publicloader, device=device
    )

    # cluster logits
    cluster_logits_list = []
    cluster_weight_list = []

    for cluster_id, state in cluster_state.items():
        if state["weight_sum"] > 0:
            cluster_model = load_model(
                model_name=model_name,
                num_classes=num_classes,
                arrays=state["arrays"],
                device=device,
            )
            cluster_logits = gen_logits_from_publicloader(
                net=cluster_model, publicloader=publicloader, device=device
            )
            cluster_logits_list.append(cluster_logits)
            cluster_weight_list.append(state["weight_sum"])

    # agg cluster logits
    cluster_logits = aggregate_logits_dispersion(
        cluster_logits_list, cluster_weight_list
    )

    # distill
    distill_mtd(
        net=server_model,
        publicloader=publicloader,
        cluster_logits=cluster_logits,
        server_logits=server_logits,
        epochs=distill_config["epochs"],
        lr=distill_config["lr"],
        T=distill_config["T"],
        kd_type=distill_config["kd-type"],
        alpha=distill_config["alpha"],
        beta=distill_config["beta"],
        device=device,
    )

    distill_model = ArrayRecord(server_model.state_dict())

    eta = distill_config["eta"]
    global_arrays = ArrayRecord(
        OrderedDict(
            {
                k: Array((1 - eta) * arr.numpy() + eta * distill_model[k].numpy())
                for k, arr in server_arrays.items()
            }
        )
    )

    return global_arrays


def agg_cadt(
    records: list[RecordDict],
    array_name: str,
    weighted_name: str,
    # cluster
    use_cluster: bool,
    prev_global_model,
    client_to_cluster: dict,
    client_state: dict,
    cluster_state: dict,
    # distill
    use_distill: bool,
    distill_config: dict,
    model_name: str,
    num_classes: int,
    publicloader,
    # device
    device,
):
    # params aggregation
    server_params = {}
    total_weight = 0

    prev_fc_params = {"fc.weight": prev_global_model["fc.weight"].numpy()}
    prev_fc_vec = flatten_params(prev_fc_params)

    for record in records:
        # Get the first (and only) MetricRecord in the record
        metric = next(iter(record.metric_records.values()))
        client_weight = float(metric[weighted_name])

        # Get the first (and only) ConfigRecord in the record
        config = next(iter(record.config_records.values()))
        cid = int(config["cid"])

        if array_name in record.array_records:
            array_dict = record.array_records[array_name]

            for key, arr in array_dict.items():
                v = arr.numpy()

                server_params.setdefault(key, np.zeros_like(v))
                server_params[key] += v * client_weight

            total_weight += client_weight

        if "cluster_arrays" in record.array_records:
            c_array_dict = record.array_records["cluster_arrays"]

            client_params = {"fc.weight": c_array_dict["fc.weight"].numpy()}
            vec = flatten_params(client_params)
            delta_vec = vec - prev_fc_vec

            state = client_state[cid]
            state["fc_vec"] = delta_vec
            state["update"] = False

    if total_weight > 0:
        for key in server_params:
            server_params[key] /= total_weight

    server_arrays = ArrayRecord(
        OrderedDict({k: Array(np.asarray(v)) for k, v in server_params.items()})
    )
    global_arrays = server_arrays

    # distill
    if use_distill:
        # Clustering
        if use_cluster:
            client_to_cluster = cluster_cadt(client_state)
            print(client_to_cluster)

            for cid, cluster_id in client_to_cluster.items():
                if cluster_id not in cluster_state:
                    cluster_state[cluster_id] = {
                        "arrays": ArrayRecord(),
                        "weight_sum": 0,
                    }

        cadt_intra(
            records=records,
            array_name=array_name,
            weighted_name=weighted_name,
            client_to_cluster=client_to_cluster,
            g_cluster_state=cluster_state,
        )

        global_arrays = cadt_inter(
            server_arrays=server_arrays,
            cluster_state=cluster_state,
            distill_config=distill_config,
            model_name=model_name,
            num_classes=num_classes,
            publicloader=publicloader,
            device=device,
        )

    return global_arrays, client_to_cluster


# CADT_SCAFFOLD
def agg_cadt_scaffold(
    records: list[RecordDict],
    array_name: str,
    weighted_name: str,
    # cluster
    use_cluster: bool,
    prev_global_model,
    client_to_cluster: dict,
    client_state: dict,
    cluster_state: dict,
    # distill
    use_distill: bool,
    distill_config: dict,
    model_name: str,
    num_classes: int,
    publicloader,
    # SCAFFOLD
    server_c,
    total_clients: int,
    # device
    device,
):
    # params aggregation
    server_params = {}
    total_weight = 0

    # 用于累计 Δc
    delta_c_sum = {}

    prev_fc_params = {"fc.weight": prev_global_model["fc.weight"].numpy()}
    prev_fc_vec = flatten_params(prev_fc_params)

    for record in records:
        # Get the first (and only) MetricRecord in the record
        metric = next(iter(record.metric_records.values()))
        client_weight = float(metric[weighted_name])

        # Get the first (and only) ConfigRecord in the record
        config = next(iter(record.config_records.values()))
        cid = int(config["cid"])

        if array_name in record.array_records:
            array_dict = record.array_records[array_name]

            for key, arr in array_dict.items():
                v = arr.numpy()

                server_params.setdefault(key, np.zeros_like(v))
                server_params[key] += v * client_weight

            total_weight += client_weight

        if "cluster_arrays" in record.array_records:
            c_array_dict = record.array_records["cluster_arrays"]

            client_params = {"fc.weight": c_array_dict["fc.weight"].numpy()}
            vec = flatten_params(client_params)
            delta_vec = vec - prev_fc_vec

            state = client_state[cid]
            state["fc_vec"] = delta_vec
            state["update"] = False

        if "delta_c" in record.array_records:
            delta_dict = record.array_records["delta_c"]

            for key, arr in delta_dict.items():
                v = arr.numpy()

                delta_c_sum.setdefault(key, np.zeros_like(v))
                delta_c_sum[key] += v

    if total_weight > 0:
        for key in server_params:
            server_params[key] /= total_weight

    server_arrays = ArrayRecord(
        OrderedDict({k: Array(np.asarray(v)) for k, v in server_params.items()})
    )

    # update
    for key, arr in server_c.items():
        delta_avg = delta_c_sum[key] / total_clients
        server_c[key] = Array(arr.numpy() + delta_avg)

    global_arrays = server_arrays

    # distill
    if use_distill:
        # Clustering
        if use_cluster:
            client_to_cluster = cluster_cadt(client_state)
            print(client_to_cluster)

            for cid, cluster_id in client_to_cluster.items():
                if cluster_id not in cluster_state:
                    cluster_state[cluster_id] = {
                        "arrays": ArrayRecord(),
                        "weight_sum": 0,
                    }

        cadt_intra(
            records=records,
            array_name=array_name,
            weighted_name=weighted_name,
            client_to_cluster=client_to_cluster,
            g_cluster_state=cluster_state,
        )

        global_arrays = cadt_inter(
            server_arrays=server_arrays,
            cluster_state=cluster_state,
            distill_config=distill_config,
            model_name=model_name,
            num_classes=num_classes,
            publicloader=publicloader,
            device=device,
        )

    return global_arrays, client_to_cluster, server_c


# CADT_FEDDYN
def agg_cadt_feddyn(
    records: list[RecordDict],
    array_name: str,
    weighted_name: str,
    # cluster
    use_cluster: bool,
    prev_global_model,
    client_to_cluster: dict,
    client_state: dict,
    cluster_state: dict,
    # distill
    use_distill: bool,
    distill_config: dict,
    model_name: str,
    num_classes: int,
    publicloader,
    # FedDyn
    alpha: float,
    H_dict: dict,
    prev_global,
    total_clients: int,
    # device
    device,
):
    # params aggregation
    server_params = {}
    total_weight = 0

    prev_fc_params = {"fc.weight": prev_global_model["fc.weight"].numpy()}
    prev_fc_vec = flatten_params(prev_fc_params)

    for record in records:
        # Get the first (and only) MetricRecord in the record
        metric = next(iter(record.metric_records.values()))
        client_weight = float(metric[weighted_name])

        # Get the first (and only) ConfigRecord in the record
        config = next(iter(record.config_records.values()))
        cid = int(config["cid"])

        if array_name in record.array_records:
            array_dict = record.array_records[array_name]

            for key, arr in array_dict.items():
                v = arr.numpy()

                server_params.setdefault(key, np.zeros_like(v))
                server_params[key] += v * client_weight

            total_weight += client_weight

        if "cluster_arrays" in record.array_records:
            c_array_dict = record.array_records["cluster_arrays"]

            client_params = {"fc.weight": c_array_dict["fc.weight"].numpy()}
            vec = flatten_params(client_params)
            delta_vec = vec - prev_fc_vec

            state = client_state[cid]
            state["fc_vec"] = delta_vec
            state["update"] = False

    train_fraction = len(records) / total_clients

    if total_weight > 0:
        for key in server_params:
            server_params[key] /= total_weight

            H_dict[key] = H_dict[key] - alpha * train_fraction * (
                server_params[key] - prev_global[key]
            )

            server_params[key] -= H_dict[key] / alpha

    server_arrays = ArrayRecord(
        OrderedDict({k: Array(np.asarray(v)) for k, v in server_params.items()})
    )
    global_arrays = server_arrays

    # distill
    if use_distill:
        # Clustering
        if use_cluster:
            client_to_cluster = cluster_cadt(client_state)
            print(client_to_cluster)

            for cid, cluster_id in client_to_cluster.items():
                if cluster_id not in cluster_state:
                    cluster_state[cluster_id] = {
                        "arrays": ArrayRecord(),
                        "weight_sum": 0,
                    }

        cadt_intra(
            records=records,
            array_name=array_name,
            weighted_name=weighted_name,
            client_to_cluster=client_to_cluster,
            g_cluster_state=cluster_state,
        )

        global_arrays = cadt_inter(
            server_arrays=server_arrays,
            cluster_state=cluster_state,
            distill_config=distill_config,
            model_name=model_name,
            num_classes=num_classes,
            publicloader=publicloader,
            device=device,
        )

    prev_global = {k: v.numpy() for k, v in global_arrays.items()}

    return global_arrays, client_to_cluster, H_dict, prev_global


def cadt_inter_t(
    server_arrays,
    round:int,
    cluster_state: defaultdict,
    distill_config: dict,
    model_name: str,
    num_classes: int,
    publicloader,
    device,
):
    # server model (student)
    server_model = load_model(
        model_name=model_name,
        num_classes=num_classes,
        arrays=server_arrays,
        device=device,
    )

    # server logits
    server_logits = gen_logits_from_publicloader(
        net=server_model, publicloader=publicloader, device=device
    )
    server_probs = softmax_numpy(server_logits)
    evaluate_probs_numpy(server_probs, publicloader, title="server", round_idx=round,)

    # cluster logits
    cluster_logits_list = []
    cluster_weight_list = []

    for cluster_id, state in cluster_state.items():
        if state["weight_sum"] > 0:
            cluster_model = load_model(
                model_name=model_name,
                num_classes=num_classes,
                arrays=state["arrays"],
                device=device,
            )
            cluster_logits = gen_logits_from_publicloader(
                net=cluster_model, publicloader=publicloader, device=device
            )
            cluster_logits_list.append(cluster_logits)
            cluster_weight_list.append(state["weight_sum"])

    # agg cluster logits
    cluster_logits = aggregate_logits_dispersion(
        cluster_logits_list, cluster_weight_list
    )
    cluster_probs = softmax_numpy(cluster_logits)
    evaluate_probs_numpy(cluster_probs, publicloader, title="cluster", round_idx=round,)

    # distill
    distill_mtd(
        net=server_model,
        publicloader=publicloader,
        cluster_logits=cluster_logits,
        server_logits=server_logits,
        epochs=distill_config["epochs"],
        lr=distill_config["lr"],
        T=distill_config["T"],
        kd_type=distill_config["kd-type"],
        alpha=distill_config["alpha"],
        beta=distill_config["beta"],
        device=device,
    )

    distill_model = ArrayRecord(server_model.state_dict())

    eta = distill_config["eta"]
    global_arrays = ArrayRecord(
        OrderedDict(
            {
                k: Array((1 - eta) * arr.numpy() + eta * distill_model[k].numpy())
                for k, arr in server_arrays.items()
            }
        )
    )

    return global_arrays


def agg_cadt_feddyn_t(
    records: list[RecordDict],
    array_name: str,
    weighted_name: str,
    round: int,
    # cluster
    use_cluster: bool,
    prev_global_model,
    client_to_cluster: dict,
    client_state: dict,
    cluster_state: dict,
    # distill
    use_distill: bool,
    distill_config: dict,
    model_name: str,
    num_classes: int,
    publicloader,
    # FedDyn
    alpha: float,
    H_dict: dict,
    prev_global,
    total_clients: int,
    # device
    device,
):
    # params aggregation
    server_params = {}
    total_weight = 0

    client_logits_list = []
    client_weight_list = []

    prev_fc_params = {"fc.weight": prev_global_model["fc.weight"].numpy()}
    prev_fc_vec = flatten_params(prev_fc_params)

    for record in records:
        # Get the first (and only) MetricRecord in the record
        metric = next(iter(record.metric_records.values()))
        client_weight = float(metric[weighted_name])

        # Get the first (and only) ConfigRecord in the record
        config = next(iter(record.config_records.values()))
        cid = int(config["cid"])

        if array_name in record.array_records:
            array_dict = record.array_records[array_name]

            for key, arr in array_dict.items():
                v = arr.numpy()

                server_params.setdefault(key, np.zeros_like(v))
                server_params[key] += v * client_weight

            total_weight += client_weight

            if use_distill:
                client_model = load_model(
                    model_name=model_name,
                    num_classes=num_classes,
                    arrays=array_dict,
                    device=device
                )
                client_logits = gen_logits_from_publicloader(
                    net = client_model, publicloader=publicloader, device=device
                )
                client_logits_list.append(client_logits)
                client_weight_list.append(client_weight)

        if "cluster_arrays" in record.array_records:
            c_array_dict = record.array_records["cluster_arrays"]

            client_params = {"fc.weight": c_array_dict["fc.weight"].numpy()}
            vec = flatten_params(client_params)
            delta_vec = vec - prev_fc_vec

            state = client_state[cid]
            state["fc_vec"] = delta_vec
            state["update"] = False

    train_fraction = len(records) / total_clients

    if total_weight > 0:
        for key in server_params:
            server_params[key] /= total_weight

            H_dict[key] = H_dict[key] - alpha * train_fraction * (
                server_params[key] - prev_global[key]
            )

            server_params[key] -= H_dict[key] / alpha

    server_arrays = ArrayRecord(
        OrderedDict({k: Array(np.asarray(v)) for k, v in server_params.items()})
    )
    global_arrays = server_arrays

    # distill
    if use_distill:
        # Clustering
        if use_cluster:
            client_to_cluster = cluster_cadt(client_state)
            print(client_to_cluster)

            for cid, cluster_id in client_to_cluster.items():
                if cluster_id not in cluster_state:
                    cluster_state[cluster_id] = {
                        "arrays": ArrayRecord(),
                        "weight_sum": 0,
                    }

        client_logits = aggregate_logits_dispersion(
            client_logits_list, client_weight_list
        )
        client_probs = softmax_numpy(client_logits)
        evaluate_probs_numpy(client_probs, publicloader, title="client", round_idx=round,)

        cadt_intra(
            records=records,
            array_name=array_name,
            weighted_name=weighted_name,
            client_to_cluster=client_to_cluster,
            g_cluster_state=cluster_state,
        )

        global_arrays = cadt_inter_t(
            server_arrays=server_arrays,
            round=round,
            cluster_state=cluster_state,
            distill_config=distill_config,
            model_name=model_name,
            num_classes=num_classes,
            publicloader=publicloader,
            device=device,
        )

    prev_global = {k: v.numpy() for k, v in global_arrays.items()}

    return global_arrays, client_to_cluster, H_dict, prev_global


def cadt_inter_d(
    server_arrays,
    cluster_state: defaultdict,
    distill_config: dict,
    model_name: str,
    num_classes: int,
    publicloader,
    device,
):
    # server model (student)
    server_model = load_model(
        model_name=model_name,
        num_classes=num_classes,
        arrays=server_arrays,
        device=device,
    )

    # server logits
    server_logits = gen_logits_from_publicloader(
        net=server_model, publicloader=publicloader, device=device
    )

    # cluster logits
    cluster_logits_list = []
    cluster_weight_list = []

    for cluster_id, state in cluster_state.items():
        if state["weight_sum"] > 0:
            cluster_model = load_model(
                model_name=model_name,
                num_classes=num_classes,
                arrays=state["arrays"],
                device=device,
            )
            cluster_logits = gen_logits_from_publicloader(
                net=cluster_model, publicloader=publicloader, device=device
            )
            cluster_logits_list.append(cluster_logits)
            cluster_weight_list.append(state["weight_sum"])

    # agg cluster logits
    cluster_logits = aggregate_logits(
        cluster_logits_list, cluster_weight_list
    )

    # distill
    distill_mtd(
        net=server_model,
        publicloader=publicloader,
        cluster_logits=cluster_logits,
        server_logits=server_logits,
        epochs=distill_config["epochs"],
        lr=distill_config["lr"],
        T=distill_config["T"],
        kd_type=distill_config["kd-type"],
        alpha=distill_config["alpha"],
        beta=distill_config["beta"],
        device=device,
    )

    distill_model = ArrayRecord(server_model.state_dict())

    eta = distill_config["eta"]
    global_arrays = ArrayRecord(
        OrderedDict(
            {
                k: Array((1 - eta) * arr.numpy() + eta * distill_model[k].numpy())
                for k, arr in server_arrays.items()
            }
        )
    )

    return global_arrays

# CADT_FEDDYN_D
def agg_cadt_feddyn_d(
    records: list[RecordDict],
    array_name: str,
    weighted_name: str,
    # cluster
    use_cluster: bool,
    prev_global_model,
    client_to_cluster: dict,
    client_state: dict,
    cluster_state: dict,
    # distill
    use_distill: bool,
    distill_config: dict,
    model_name: str,
    num_classes: int,
    publicloader,
    # FedDyn
    alpha: float,
    H_dict: dict,
    prev_global,
    total_clients: int,
    # device
    device,
):
    # params aggregation
    server_params = {}
    total_weight = 0

    prev_fc_params = {"fc.weight": prev_global_model["fc.weight"].numpy()}
    prev_fc_vec = flatten_params(prev_fc_params)

    for record in records:
        # Get the first (and only) MetricRecord in the record
        metric = next(iter(record.metric_records.values()))
        client_weight = float(metric[weighted_name])

        # Get the first (and only) ConfigRecord in the record
        config = next(iter(record.config_records.values()))
        cid = int(config["cid"])

        if array_name in record.array_records:
            array_dict = record.array_records[array_name]

            for key, arr in array_dict.items():
                v = arr.numpy()

                server_params.setdefault(key, np.zeros_like(v))
                server_params[key] += v * client_weight

            total_weight += client_weight

        if "cluster_arrays" in record.array_records:
            c_array_dict = record.array_records["cluster_arrays"]

            client_params = {"fc.weight": c_array_dict["fc.weight"].numpy()}
            vec = flatten_params(client_params)
            delta_vec = vec - prev_fc_vec

            state = client_state[cid]
            state["fc_vec"] = delta_vec
            state["update"] = False

    train_fraction = len(records) / total_clients

    if total_weight > 0:
        for key in server_params:
            server_params[key] /= total_weight

            H_dict[key] = H_dict[key] - alpha * train_fraction * (
                server_params[key] - prev_global[key]
            )

            server_params[key] -= H_dict[key] / alpha

    server_arrays = ArrayRecord(
        OrderedDict({k: Array(np.asarray(v)) for k, v in server_params.items()})
    )
    global_arrays = server_arrays

    # distill
    if use_distill:
        # Clustering
        if use_cluster:
            client_to_cluster = cluster_cadt(client_state)
            print(client_to_cluster)

            for cid, cluster_id in client_to_cluster.items():
                if cluster_id not in cluster_state:
                    cluster_state[cluster_id] = {
                        "arrays": ArrayRecord(),
                        "weight_sum": 0,
                    }

        cadt_intra(
            records=records,
            array_name=array_name,
            weighted_name=weighted_name,
            client_to_cluster=client_to_cluster,
            g_cluster_state=cluster_state,
        )

        global_arrays = cadt_inter_d(
            server_arrays=server_arrays,
            cluster_state=cluster_state,
            distill_config=distill_config,
            model_name=model_name,
            num_classes=num_classes,
            publicloader=publicloader,
            device=device,
        )

    prev_global = {k: v.numpy() for k, v in global_arrays.items()}

    return global_arrays, client_to_cluster, H_dict, prev_global


# CADT_FEDDYN_C
def agg_cadt_feddyn_c(
    records: list[RecordDict],
    array_name: str,
    weighted_name: str,
    # cluster
    use_cluster: bool,
    prev_global_model,
    client_to_cluster: dict,
    client_state: dict,
    cluster_state: dict,
    # distill
    use_distill: bool,
    distill_config: dict,
    model_name: str,
    num_classes: int,
    publicloader,
    # FedDyn
    alpha: float,
    H_dict: dict,
    prev_global,
    total_clients: int,
    # device
    device,
):
    # params aggregation
    server_params = {}
    total_weight = 0

    prev_fc_params = {
        k: v.numpy()
        for k, v in prev_global_model.items()
    }
    prev_fc_vec = flatten_params(prev_fc_params)

    for record in records:
        # Get the first (and only) MetricRecord in the record
        metric = next(iter(record.metric_records.values()))
        client_weight = float(metric[weighted_name])

        # Get the first (and only) ConfigRecord in the record
        config = next(iter(record.config_records.values()))
        cid = int(config["cid"])

        if array_name in record.array_records:
            array_dict = record.array_records[array_name]

            for key, arr in array_dict.items():
                v = arr.numpy()

                server_params.setdefault(key, np.zeros_like(v))
                server_params[key] += v * client_weight

            total_weight += client_weight

        if "cluster_arrays" in record.array_records:
            c_array_dict = record.array_records["cluster_arrays"]

            client_params = {
                k: v.numpy()
                for k, v in c_array_dict.items()
            }
            vec = flatten_params(client_params)
            delta_vec = vec - prev_fc_vec

            state = client_state[cid]
            state["fc_vec"] = delta_vec
            state["update"] = False

    train_fraction = len(records) / total_clients

    if total_weight > 0:
        for key in server_params:
            server_params[key] /= total_weight

            H_dict[key] = H_dict[key] - alpha * train_fraction * (
                server_params[key] - prev_global[key]
            )

            server_params[key] -= H_dict[key] / alpha

    server_arrays = ArrayRecord(
        OrderedDict({k: Array(np.asarray(v)) for k, v in server_params.items()})
    )
    global_arrays = server_arrays

    # distill
    if use_distill:
        # Clustering
        if use_cluster:
            client_to_cluster = cluster_cadt(client_state)
            print(client_to_cluster)

            for cid, cluster_id in client_to_cluster.items():
                if cluster_id not in cluster_state:
                    cluster_state[cluster_id] = {
                        "arrays": ArrayRecord(),
                        "weight_sum": 0,
                    }

        cadt_intra(
            records=records,
            array_name=array_name,
            weighted_name=weighted_name,
            client_to_cluster=client_to_cluster,
            g_cluster_state=cluster_state,
        )

        global_arrays = cadt_inter(
            server_arrays=server_arrays,
            cluster_state=cluster_state,
            distill_config=distill_config,
            model_name=model_name,
            num_classes=num_classes,
            publicloader=publicloader,
            device=device,
        )

    prev_global = {k: v.numpy() for k, v in global_arrays.items()}

    return global_arrays, client_to_cluster, H_dict, prev_global


def cadt_a_intra(
    records: list[RecordDict],
    array_name: str,
    weighted_name: str,
    client_to_cluster: dict,
):
    cluster_state = defaultdict(
        lambda: {
            "arrays": ArrayRecord(),
            "params": {},
            "weight_sum": 0,
        }
    )

    for record in records:
        # Get the first (and only) MetricRecord in the record
        metric = next(iter(record.metric_records.values()))
        client_weight = float(metric[weighted_name])

        # Get the first (and only) ConfigRecord in the record
        config = next(iter(record.config_records.values()))
        cid = int(config["cid"])

        # Get cluster
        cluster_id = client_to_cluster[cid]
        state = cluster_state[cluster_id]

        if array_name in record.array_records:
            array_dict = record.array_records[array_name]

            for key, arr in array_dict.items():
                v = arr.numpy()

                state["params"].setdefault(key, np.zeros_like(v))
                state["params"][key] += v * client_weight

            state["weight_sum"] += client_weight
    
    for id, c_info in cluster_state.items():

        # params
        params = c_info["params"]
        weights = c_info["weight_sum"]

        if weights > 0:
            for key in params:
                params[key] = params[key] / weights

        c_info["arrays"] = ArrayRecord(
            OrderedDict({k: Array(np.asarray(v)) for k, v in params.items()})
        )

    return cluster_state

# CADT_FEDDYN_A
def agg_cadt_feddyn_a(
    records: list[RecordDict],
    array_name: str,
    weighted_name: str,
    # cluster
    use_cluster: bool,
    prev_global_model,
    client_to_cluster: dict,
    client_state: dict,
    # distill
    use_distill: bool,
    distill_config: dict,
    model_name: str,
    num_classes: int,
    publicloader,
    # FedDyn
    alpha: float,
    H_dict: dict,
    prev_global,
    total_clients: int,
    # device
    device,
):
    # params aggregation
    server_params = {}
    total_weight = 0

    prev_fc_params = {"fc.weight": prev_global_model["fc.weight"].numpy()}
    prev_fc_vec = flatten_params(prev_fc_params)

    for record in records:
        # Get the first (and only) MetricRecord in the record
        metric = next(iter(record.metric_records.values()))
        client_weight = float(metric[weighted_name])

        # Get the first (and only) ConfigRecord in the record
        config = next(iter(record.config_records.values()))
        cid = int(config["cid"])

        if array_name in record.array_records:
            array_dict = record.array_records[array_name]

            client_params = {"fc.weight": array_dict["fc.weight"].numpy()}
            vec = flatten_params(client_params)
            delta_vec = vec - prev_fc_vec

            state = client_state[cid]
            state["fc_vec"] = delta_vec

            for key, arr in array_dict.items():
                v = arr.numpy()

                server_params.setdefault(key, np.zeros_like(v))
                server_params[key] += v * client_weight

            total_weight += client_weight

    train_fraction = len(records) / total_clients

    if total_weight > 0:
        for key in server_params:
            server_params[key] /= total_weight

            H_dict[key] = H_dict[key] - alpha * train_fraction * (
                server_params[key] - prev_global[key]
            )

            server_params[key] -= H_dict[key] / alpha

    server_arrays = ArrayRecord(
        OrderedDict({k: Array(np.asarray(v)) for k, v in server_params.items()})
    )
    global_arrays = server_arrays

    # distill
    if use_distill:
        # Clustering
        if use_cluster:
            client_to_cluster = cluster_cadt(client_state)
            print(client_to_cluster)

        cluster_state = cadt_a_intra(
            records=records,
            array_name=array_name,
            weighted_name=weighted_name,
            client_to_cluster=client_to_cluster,
        )

        global_arrays = cadt_inter(
            server_arrays=server_arrays,
            cluster_state=cluster_state,
            distill_config=distill_config,
            model_name=model_name,
            num_classes=num_classes,
            publicloader=publicloader,
            device=device,
        )

    prev_global = {k: v.numpy() for k, v in global_arrays.items()}

    return global_arrays, client_to_cluster, H_dict, prev_global


def agg_cadtclient(
    records: list[RecordDict],
    array_name: str,
    weighted_name: str,
    # distill
    use_distill: bool,
    distill_config: dict,
    model_name: str,
    num_classes: int,
    publicloader,
    # FedDyn
    alpha: float,
    H_dict: dict,
    prev_global,
    total_clients: int,
    # device
    device,
):
    # params aggregation
    server_params = {}
    total_weight = 0

    client_logits_list = []
    client_weight_list = []

    for record in records:
        # Get the first (and only) MetricRecord in the record
        metric = next(iter(record.metric_records.values()))
        client_weight = float(metric[weighted_name])

        if array_name in record.array_records:
            array_dict = record.array_records[array_name]

            for key, arr in array_dict.items():
                v = arr.numpy()

                server_params.setdefault(key, np.zeros_like(v))
                server_params[key] += v * client_weight

            total_weight += client_weight

            if use_distill:
                client_model = load_model(
                    model_name=model_name,
                    num_classes=num_classes,
                    arrays=array_dict,
                    device=device
                )
                client_logits = gen_logits_from_publicloader(
                    net = client_model, publicloader=publicloader, device=device
                )
                client_logits_list.append(client_logits)
                client_weight_list.append(client_weight)

    train_fraction = len(records) / total_clients

    if total_weight > 0:
        for key in server_params:
            server_params[key] /= total_weight

            H_dict[key] = H_dict[key] - alpha * train_fraction * (
                server_params[key] - prev_global[key]
            )

            server_params[key] -= H_dict[key] / alpha

    server_arrays = ArrayRecord(
        OrderedDict({k: Array(np.asarray(v)) for k, v in server_params.items()})
    )
    global_arrays = server_arrays

    # distill
    if use_distill:
        # server model (student)
        server_model = load_model(
            model_name=model_name,
            num_classes=num_classes,
            arrays=server_arrays,
            device=device,
        )

        # server logits
        server_logits = gen_logits_from_publicloader(
            net=server_model, publicloader=publicloader, device=device
        )

        client_logits = aggregate_logits(
            client_logits_list, client_weight_list
        )
        
        # distill
        distill_mtd(
            net=server_model,
            publicloader=publicloader,
            cluster_logits=client_logits,
            server_logits=server_logits,
            epochs=distill_config["epochs"],
            lr=distill_config["lr"],
            T=distill_config["T"],
            kd_type=distill_config["kd-type"],
            alpha=distill_config["alpha"],
            beta=distill_config["beta"],
            device=device,
        )

        distill_model = ArrayRecord(server_model.state_dict())

        eta = distill_config["eta"]
        global_arrays = ArrayRecord(
            OrderedDict(
                {
                    k: Array((1 - eta) * arr.numpy() + eta * distill_model[k].numpy())
                    for k, arr in server_arrays.items()
                }
            )
        )

    prev_global = {k: v.numpy() for k, v in global_arrays.items()}

    return global_arrays, H_dict, prev_global


def cadt_fedftg_intra(
    records: list[RecordDict],
    array_name: str,
    weighted_name: str,
    client_to_cluster: dict,
    g_cluster_state: dict,
    num_classes: int
):
    cluster_state = defaultdict(
        lambda: {
            "params": {},
            "weight_sum": 0,
            "hist": np.zeros(num_classes)
        }
    )

    for record in records:
        # Get the first (and only) MetricRecord in the record
        metric = next(iter(record.metric_records.values()))
        client_weight = float(metric[weighted_name])

        # Get the first (and only) ConfigRecord in the record
        config = next(iter(record.config_records.values()))
        cid = int(config["cid"])

        # Get cluster
        cluster_id = client_to_cluster[cid]
        state = cluster_state[cluster_id]

        state["hist"] += np.array(config["label"])

        if array_name in record.array_records:
            array_dict = record.array_records[array_name]

            for key, arr in array_dict.items():
                v = arr.numpy()

                state["params"].setdefault(key, np.zeros_like(v))
                state["params"][key] += v * client_weight

            state["weight_sum"] += client_weight

    for cluster_id, g_state in g_cluster_state.items():

        state = cluster_state[cluster_id]
        params = state["params"]
        weight_sum = state["weight_sum"]
        hist = state["hist"]

        if weight_sum > 0:
            for key in params:
                params[key] /= weight_sum

                g_state["arrays"] = ArrayRecord(
                    OrderedDict({k: Array(np.asarray(v)) for k, v in params.items()})
                )

            g_state["weight_sum"] = weight_sum
            g_state["hist"] = hist
        else:
            g_state["weight_sum"] = g_state["weight_sum"] * 0.3


def cadt_fedftg_inter(
    generator,
    server_arrays,
    model_name: str,
    num_classes: int,
    latent_dim,
    batch_size,
    iterations,
    steps_gen,
    steps_model,
    lr_gen,
    lr_model,
    device,
):
    # server model (student)
    server_model = load_model(
        model_name=model_name,
        num_classes=num_classes,
        arrays=server_arrays,
        device=device,
    )
    for params in server_model.parameters():
        params.requires_grad = True

    server_model = server_model.to(device)
    generator = generator.to(device)

    # Adam for generator, SGD for global model
    opt_G = torch.optim.Adam(generator.parameters(), lr=lr_gen)
    opt_S = torch.optim.SGD(
        server_model.parameters(), lr=lr_model, momentum=0.9, weight_decay=1e-3
    )

    for e in range(iterations):
        # train generator
        server_model.eval()
        generator.train()
        loss_G = 0
        loss_md_total = 0
        loss_cls_total = 0
        loss_ap_total = 0

        for _ in range(steps_gen):
            pass
        
        # train server model
        server_model.train()
        generator.eval()
        
        for _ in range(steps_model):
            pass


# CADT_FedFTG
def agg_cadt_fedftg(
    records: list[RecordDict],
    array_name: str,
    weighted_name: str,
    # cluster
    use_cluster: bool,
    prev_global_model,
    client_to_cluster: dict,
    client_state: dict,
    cluster_state: dict,
    # FedFTG
    beta: float,
    enable_distill: bool,
    generator,
    model_name: str,
    num_classes=10,
    latent_dim: int = 100,
    batch_size: int = 64,
    iterations=10,
    steps_gen=1,
    steps_model=5,
    lr_gen=0.01,
    lr_model=0.01,
    # device
    device="cpu",
):
    # params aggregation
    server_params = {}
    total_weight = 0

    prev_fc_params = {"fc.weight": prev_global_model["fc.weight"].numpy()}
    prev_fc_vec = flatten_params(prev_fc_params)

    for record in records:
        # Get the first (and only) MetricRecord in the record
        metric = next(iter(record.metric_records.values()))
        client_weight = float(metric[weighted_name])

        # Get the first (and only) ConfigRecord in the record
        config = next(iter(record.config_records.values()))
        cid = int(config["cid"])

        if array_name in record.array_records:
            array_dict = record.array_records[array_name]

            for key, arr in array_dict.items():
                v = arr.numpy()

                server_params.setdefault(key, np.zeros_like(v))
                server_params[key] += v * client_weight

            total_weight += client_weight

        if "cluster_arrays" in record.array_records:
            c_array_dict = record.array_records["cluster_arrays"]

            client_params = {"fc.weight": c_array_dict["fc.weight"].numpy()}
            vec = flatten_params(client_params)
            delta_vec = vec - prev_fc_vec

            state = client_state[cid]
            state["fc_vec"] = delta_vec
            state["update"] = False

    if total_weight > 0:
        for key in server_params:
            server_params[key] /= total_weight

    server_arrays = ArrayRecord(
        OrderedDict({k: Array(np.asarray(v)) for k, v in server_params.items()})
    )
    global_arrays = server_arrays

    # distill
    if enable_distill:
        # Clustering
        if use_cluster:
            client_to_cluster = cluster_cadt(client_state)
            print(client_to_cluster)

            for cid, cluster_id in client_to_cluster.items():
                if cluster_id not in cluster_state:
                    cluster_state[cluster_id] = {
                        "arrays": ArrayRecord(),
                        "weight_sum": 0,
                        "hist": np.zeros(num_classes)
                    }

        cadt_fedftg_intra(
            records=records,
            array_name=array_name,
            weighted_name=weighted_name,
            client_to_cluster=client_to_cluster,
            g_cluster_state=cluster_state,
            num_classes=num_classes,
        )

        global_arrays = cadt_fedftg_inter(
            server_arrays=server_arrays,
            cluster_state=cluster_state,
            model_name=model_name,
            num_classes=num_classes,
            device=device,
        )

    return global_arrays


