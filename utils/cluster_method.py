"""clustering"""

import os
import numpy as np

from sklearn.cluster import AffinityPropagation
from sklearn.metrics.pairwise import cosine_similarity


EPS = 1e-12


def flatten_params(param_dict):
    """将一个 dict 的所有参数 flatten 并 concat 成一个大向量"""
    vecs = []
    for key in sorted(param_dict.keys()):
        vecs.append(param_dict[key].ravel())
    return np.concatenate(vecs, axis=0)


def cosine(a, b):
    """计算两个向量 a 和 b 的余弦相似度。"""
    return (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + EPS)


def cluster_cadt(client_state):
    """
    client_state: {cid: {"fc_vec": np.ndarray}}
    """

    client_ids = list(client_state.keys())
    full_labels = {int(cid): -1 for cid in client_ids}
    client_vectors = np.stack(
        [client_state[cid]["fc_vec"] for cid in client_ids], axis=0
    )
    if client_vectors.shape[0] <= 1:
        return full_labels

    # normalize
    norms = np.linalg.norm(client_vectors, axis=1, keepdims=True)
    mask = norms.squeeze() > EPS

    client_ids = np.array(client_ids)[mask]
    client_vectors = client_vectors[mask]
    if client_vectors.shape[0] <= 1:
        return full_labels
    
    norms = norms[mask]
    client_vectors = client_vectors / norms

    # cosine similarity
    cosine_sim = cosine_similarity(client_vectors)
    cosine_sim = (cosine_sim + 1) / 2

    # preference
    sim_no_diag = cosine_sim.copy()
    np.fill_diagonal(sim_no_diag, np.nan)
    preference = np.nanmedian(sim_no_diag)

    # Affinity Propagation
    ap = AffinityPropagation(
        affinity="precomputed",
        random_state=42,
        preference=preference,
        damping=0.7,
    )
    ap.fit(cosine_sim)

    labels = ap.labels_

    # fill
    for cid, label in zip(client_ids, labels):
        full_labels[int(cid)] = int(label)

    # # ===== 保存用于t-SNE的数据 =====
    # save_dir = "./tsne_data"
    # os.makedirs(save_dir, exist_ok=True)

    # client_ids_all = sorted(client_state.keys())

    # features = np.stack(
    #     [client_state[cid]["fc_vec"] for cid in client_ids_all],
    #     axis=0
    # )

    # # 与聚类保持一致：L2归一化
    # norm = np.linalg.norm(features, axis=1, keepdims=True)
    # norm[norm == 0] = 1
    # features = features / norm

    # labels = np.array(
    #     [full_labels[cid] for cid in client_ids_all]
    # )

    # client_ids = np.array(client_ids_all)

    # np.save(os.path.join(save_dir, "fc_features.npy"), features)
    # np.save(os.path.join(save_dir, "cluster_labels.npy"), labels)
    # np.save(os.path.join(save_dir, "client_ids.npy"), client_ids)

    # print("t-SNE features saved.")

    return full_labels


# DISUE
def cluster_disue(records, array_name: str, global_model):

    # Flatten 客户端参数
    client_vectors = []
    client_ids = []

    global_params = {
        k: arr.numpy() for k, arr in global_model.items()
    }
    global_vector = flatten_params(global_params)

    for record in records:
        config = next(iter(record.config_records.values()))
        cid = int(config["cid"])
        client_params = {}

        if array_name in record.array_records:
            array_dict = record.array_records[array_name]

            client_params = {
                k: arr.numpy() for k, arr in array_dict.items()
            }
            vec = flatten_params(client_params)

            delta = vec - global_vector

            client_vectors.append(delta)
            client_ids.append(cid)

    full_labels = {int(cid): -1 for cid in client_ids}

    client_vectors = np.stack(client_vectors, axis=0)  # [num_clients, dim]

    norms = np.linalg.norm(client_vectors, axis=1, keepdims=True)
    mask = norms.squeeze() > EPS

    client_vectors = client_vectors[mask]
    client_ids = np.array(client_ids)[mask]

    client_vectors = client_vectors / norms[mask]

    if client_vectors.shape[0] <= 1:
        return full_labels

    # 计算余弦相似度矩阵
    cosine_sim = cosine_similarity(client_vectors)
    cosine_sim = (cosine_sim + 1) / 2

    # 计算 preference（不含对角）
    sim_no_diag = cosine_sim.copy()
    np.fill_diagonal(sim_no_diag, np.nan)
    preference = np.nanmedian(sim_no_diag)

    ap = AffinityPropagation(
        affinity="precomputed",
        random_state=42,
        preference=preference,
        damping=0.7,
    )
    ap.fit(cosine_sim)

    labels = ap.labels_

    for cid, label in zip(client_ids, labels):
        full_labels[int(cid)] = int(label)

    # 返回 {cid: cluster_id}
    return full_labels

