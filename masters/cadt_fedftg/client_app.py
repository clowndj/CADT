"""Client for CADT"""

import utils.env_setup

from flwr.app import (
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
from utils.train_test.train import train as train_fn
from utils.utils import unflatten_config, set_seed

# Client App Definition
app = ClientApp()


def prepare_client(msg: Message, config: dict):
    train_config = {}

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

    return model, train_config


def collect_label_hist(trainloader, num_classes):

    hist = [0] * num_classes

    for _, labels in trainloader:
        labels = labels.tolist()
        for l in labels:
            hist[l] += 1
    return hist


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

    label_hist = collect_label_hist(trainloader, config["model"]["num-classes"])

    model, train_config = prepare_client(msg, config)

    # Train
    train_loss = train_fn(
        net=model,
        trainloader=trainloader,
        epochs=train_config["epochs"],
        lr=train_config["lr"],
        device=train_config["device"],
    )

    is_cluster = msg.content["config"]["cluster"]
    if is_cluster:
        cluster_model = load_model(
            model_name=config["model"]["model-name"],
            num_classes=config["model"]["num-classes"],
            arrays=msg.content["cluster_arrays"],
            device=train_config["device"],
        )

        loss = train_fn(
            net=cluster_model,
            trainloader=trainloader,
            epochs=train_config["epochs"],
            lr=train_config["lr"],
            device=train_config["device"],
        )
        cluster_record = ArrayRecord(cluster_model.state_dict())

    # Construct and return reply Message
    model_record = ArrayRecord(model.state_dict())

    metrics = {
        "train_loss": train_loss,
        "num-examples": num_examples,
    }

    cfg = {
        "cid": cid,
        "label": label_hist
    }

    reply_content = RecordDict(
        {
            "arrays": model_record,
            "metrics": MetricRecord(metrics),
            "config": ConfigRecord(cfg),
        }
    )

    if is_cluster:
        reply_content["cluster_arrays"] = cluster_record

    return Message(content=reply_content, reply_to=msg)
