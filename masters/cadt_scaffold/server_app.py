"""Server for CADT_SCAFFOLD"""

import io
import os
from datetime import datetime
from collections import OrderedDict

from pathlib import Path
import torch
from flwr.app import Array, ArrayRecord, ConfigRecord, Context
from flwr.serverapp import Grid, ServerApp

# Local modules
from masters.cadt_scaffold.custom_strategy import CustomStrategy
from utils.data.manager import data_partition
from utils.model.manager import load_model
from utils.train_test.test import get_evaluate_fn
from utils.utils import write_config, unflatten_config, set_seed


def prepare_strategy(
    model_name: str,
    num_classes: int,
    num_clients: int,
    fraction_clients: float,
    distill_config: dict,
    publicloader,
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

    server_c = ArrayRecord(
        OrderedDict(
            (
                name,
                Array(param.detach().clone().cpu().numpy())
            )
            for name, param in model.named_parameters()
        )
    )

    strategy = CustomStrategy(
        num_clients=num_clients,
        fraction_clients=fraction_clients,
        devcie=device,
        distill_config=distill_config,
        model_name=model_name,
        num_classes=num_classes,
        publicloader=publicloader,
        server_c=server_c,
    )

    c_i = {
        name: param.detach().clone().to("cpu")
        for name, param in model.named_parameters()
    }
    client_dir = Path(client_file_path)
    client_dir.mkdir(parents=True, exist_ok=True)

    for cid in range(num_clients):
        full_path = client_dir / f"client_{cid}_ci.pt"
        torch.save(c_i, full_path)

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
    print("\n----- Start CADT_SCAFFOLD -----\n")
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
