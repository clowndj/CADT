"""Client for CADT_SCAFFOLD"""

import utils.env_setup

from collections import OrderedDict
from pathlib import Path

import torch
from flwr.app import (
    Array,
    ArrayRecord,
    Context,
    ConfigRecord,
    Message,
    MetricRecord,
    RecordDict,
)
from flwr.clientapp import ClientApp

# Local modules
from utils.data.manager import load_datasets
from utils.model.manager import load_model
from utils.train_test.train import train_scaffold as train_fn
from utils.train_test.train import train as cluster_train_fn
from utils.utils import unflatten_config, set_seed

# Client App Definition
app = ClientApp()


def load_ci(path, cid):
    client_dir = Path(path)
    full_path = client_dir / f"client_{cid}_ci.pt"

    if not full_path.exists():
        raise FileNotFoundError(f"{full_path} does not exist")

    c_i = torch.load(full_path, map_location="cpu")

    return c_i, full_path


def prepare_client(cid: int, msg: Message, config: dict):
    train_config = {}
    scaffold_config = {
        "server_c": {},
        "c_i": {},
        "full_path": "",
    }

    # Device setup
    device = "cpu"

    # Load model
    model = load_model(
        model_name=config["model"]["model-name"],
        num_classes=config["model"]["num-classes"],
        arrays=msg.content["arrays"],
        device=device,
    )

    train_config["epochs"] = config["training"]["local-epochs"]
    train_config["lr"] = msg.content["config"]["lr"]
    train_config["device"] = device
    
    server_c = msg.content["server_c"]
    scaffold_config["server_c"] = {k: torch.from_numpy(v.numpy()).to(device) for k, v in server_c.items()}

    path = config["path"]["client-file-path"]
    scaffold_config["c_i"], scaffold_config["full_path"] = load_ci(path, cid)

    return model, train_config, scaffold_config


@app.train()
def train(msg: Message, context: Context):
    """Train the model on local data."""

    # Load the client information
    config = unflatten_config(context.run_config)
    cid = msg.content["config"]["cid"]

    # set seed
    round = msg.content["config"]["server-round"]
    base_seed = config["global"]["seed"]
    seed = base_seed + cid * 1000 + round
    set_seed(seed)

    # Load data
    trainloader = load_datasets(
        cid=cid, name=config["data"]["name"]
    )
    num_examples = len(trainloader.dataset)

    model, train_config, scaffold_config = prepare_client(cid, msg, config)

    # Train
    train_loss, delta_c, new_c_i = train_fn(
        net=model,
        trainloader=trainloader,
        epochs=train_config["epochs"],
        lr=train_config["lr"],
        device=train_config["device"],
        server_c=scaffold_config["server_c"],
        c_i=scaffold_config["c_i"],
    )

    torch.save(new_c_i, scaffold_config["full_path"])

    is_cluster = msg.content["config"]["cluster"]
    if is_cluster:
        cluster_model = load_model(
            model_name=config["model"]["model-name"],
            num_classes=config["model"]["num-classes"],
            arrays=msg.content["cluster_arrays"],
            device=train_config["device"],
        )

        loss = cluster_train_fn(
            net=cluster_model,
            trainloader=trainloader,
            epochs=train_config["epochs"],
            lr=train_config["lr"],
            device=train_config["device"],
        )
        cluster_record = ArrayRecord(cluster_model.state_dict())

    # Construct and return reply Message
    model_record = ArrayRecord(model.state_dict())

    c_record = ArrayRecord(
        OrderedDict({k: Array(v.numpy()) for k, v in delta_c.items()})
    )

    metrics = {
        "train_loss": train_loss,
        "num-examples": num_examples,
    }

    cfg = {
        "cid": cid,
    }

    reply_content = RecordDict(
        {
            "delta_c": c_record,
            "arrays": model_record,
            "metrics": MetricRecord(metrics),
            "config": ConfigRecord(cfg),
        }
    )

    if is_cluster:
        reply_content["cluster_arrays"] = cluster_record

    return Message(content=reply_content, reply_to=msg)
