"""test"""

import torch
from torch.utils.data import DataLoader
from flwr.app import ArrayRecord, MetricRecord

from utils.data.manager import DatasetManager
from utils.model.manager import ModelManager


def test(net, testloader, device):
    """Evaluate model on a dataset."""
    net.to(device)
    criterion = torch.nn.CrossEntropyLoss().to(device)

    total_loss = 0.0
    correct = 0
    total = 0

    # print(f"[test] Evaluating on {len(testloader.dataset)} samples...")

    net.eval()
    
    with torch.no_grad():
        for images, labels in testloader:
            images, labels = images.to(device), labels.to(device)
            outputs = net(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item()
            _, preds = torch.max(outputs, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    avg_loss = total_loss / len(testloader)
    accuracy = correct / total
    # print(f"[test] Loss: {avg_loss:.6f}, Accuracy: {accuracy * 100:.2f}%")

    return avg_loss, accuracy


# server evaluate
def get_evaluate_fn(
    model_name: str, num_classes: int, total_round: int, dm: DatasetManager
):
    """Create a server-side evaluation function."""

    def central_evaluate(server_round: int, arrays: ArrayRecord) -> MetricRecord:
        """Evaluate model on central validation set."""

        # Load model
        model_manager = ModelManager()
        model = model_manager.create_model(model_name, 3, num_classes, 5)
        model.load_state_dict(arrays.to_torch_state_dict())
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        model.to(device)

        testset, transform_test = dm.get_testset()
        testset.transform = transform_test
        testloader = DataLoader(testset, batch_size=64)
        t_loss, t_acc = test(model, testloader, device)

        return MetricRecord({"loss": t_loss, "accuracy": t_acc})

    return central_evaluate

