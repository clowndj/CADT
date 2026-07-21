"""Server for CADT_FEDDYN_A"""

import io
import os
from datetime import datetime

from pathlib import Path
import numpy as np
import torch
from flwr.app import ArrayRecord, ConfigRecord, Context
from flwr.serverapp import Grid, ServerApp

# Local modules
from masters.cadt_feddyn_a.custom_strategy import CustomStrategy
from utils.data.manager import data_partition
from utils.model.manager import load_model
from utils.train_test.test import get_evaluate_fn
from utils.utils import write_config, unflatten_config, set_seed


def init_v_list(model):
    return {k: torch.zeros(v.numel()) for (k, v) in model.named_parameters()}


def init_H_dict(model):
    return {
        name: np.zeros_like(param.detach().cpu().numpy(), dtype=np.float32)
        for name, param in model.named_parameters()
    }


# 初始化 prev_global，为每个参数创建 NumPy 副本
def init_prev_global(model):
    return {
        name: param.detach().cpu().numpy().copy()
        for name, param in model.named_parameters()
    }


def prepare_strategy(
    model_name: str,
    num_classes: int,
    num_clients: int,
    fraction_clients: float,
    distill_config: dict,
    publicloader,
    alpha: float,
    client_file_path: str,
):
    """Initialize global model and FL strategy."""
    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

    model = load_model(
        model_name=model_name,
        num_classes=num_classes,
        arrays=None,
        device=device,
    )
    arrays = ArrayRecord(model.state_dict())

    server_h = init_H_dict(model)
    prev_global = init_prev_global(model)

    strategy = CustomStrategy(
        num_clients=num_clients,
        fraction_clients=fraction_clients,
        devcie=device,
        distill_config=distill_config,
        model_name=model_name,
        num_classes=num_classes,
        publicloader=publicloader,
        server_h=server_h,
        prev_global=prev_global,
        alpha=alpha
    )

    v_i = init_v_list(model)
    client_dir = Path(client_file_path)
    client_dir.mkdir(parents=True, exist_ok=True)

    for cid in range(num_clients):
        full_path = client_dir / f"client_{cid}_vi.pt"
        torch.save(v_i, full_path)

    return arrays, strategy


def prepare_server(config):
    dm, publicloader = data_partition(
        num_clients=config["training"]["num-clients"],
        data_config=config["data"],
        seed=config["global"]["seed"]
    )

    arrays, strategy = prepare_strategy(
        model_name=config["model"]["model-name"],
        num_classes=config["model"]["num-classes"],
        num_clients=config["training"]["num-clients"],
        fraction_clients=config["training"]["fraction-clients"],
        distill_config=config["distill"],
        publicloader=publicloader,
        alpha=config["training"]["feddyn-alpha"],
        client_file_path=config["path"]["client-file-path"],
    )

    return arrays, strategy, dm


# Server App Definition
app = ServerApp()


@app.main()
def main(grid: Grid, context: Context):
    """Main entry point for the ServerApp"""
    now_str = datetime.now().strftime("%Y-%m-%d_%H:%M:%S")

    # Load configs
    config = unflatten_config(context.run_config)

    # set seed
    set_seed(config["global"]["seed"])

    arrays, strategy, dm = prepare_server(config)

    # Start FL training
    print("\n----- Start CADT_FEDDYN_A -----\n")
    result, use_time = strategy.start(
        grid=grid,
        initial_arrays=arrays,
        num_rounds=config["training"]["num-server-rounds"],
        train_config=ConfigRecord({
            "lr": config["training"]["lr"],
            "lr_max": config["training"]["lr-max"],
            "lr_min": config["training"]["lr-min"]
        }),
        evaluate_fn=get_evaluate_fn(
            model_name=config["model"]["model-name"],
            num_classes=config["model"]["num-classes"],
            total_round=config["training"]["num-server-rounds"],
            dm=dm,
        ),
    )

    # region Save
    print("\n[Server] Saving results...")
    save_dir = f"{config['path']['log-path']}/{now_str}"
    os.makedirs(save_dir, exist_ok=True)
    file_name = os.path.join(save_dir, "result.txt")
    os.makedirs(os.path.dirname(file_name), exist_ok=True)

    with open(file_name, "a") as logs:
        logs.write("[CONFIG]\n")
        write_config(logs, config)

        logs.write(f"\n[time]:{use_time}\n")

        logs.write("\n[RESULT]\n")
        for line in io.StringIO(str(result)):
            logs.write(line.rstrip("\n") + "\n")
    # endregion

    print("\n[Server] ServerApp finished successfully.")
