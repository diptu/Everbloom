"""Simple GPU-ready CIFAR-10 training and evaluation script."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
from torchvision.transforms import v2

CLASSES = (
    "plane", "car", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)


class Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def imshow(img: torch.Tensor, save_path: Path | None = None, show: bool = False) -> None:
    img = (img / 2 + 0.5).clamp(0, 1)
    npimg = img.cpu().numpy()
    plt.figure(figsize=(6, 6))
    plt.imshow(np.transpose(npimg, (1, 2, 0)))
    plt.axis("off")
    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
    if show:
        plt.show()
    plt.close()


def train(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    epochs: int = 10,
    log_every: int = 100,
) -> None:
    use_cuda = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = use_cuda
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        for i, (inputs, labels) in enumerate(loader):
            inputs = inputs.to(device, non_blocking=use_cuda)
            labels = labels.to(device, non_blocking=use_cuda)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                outputs = model(inputs)
                loss = criterion(outputs, labels)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            running_loss += loss.item()
            if (i + 1) % log_every == 0:
                print(f"[{epoch + 1}/{epochs}, {i + 1:4d}/{len(loader)}] loss: {running_loss / log_every:.3f}")
                running_loss = 0.0

    print("Finished Training")


def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> None:
    model.eval()
    correct = 0
    total = 0
    correct_pred = {name: 0 for name in CLASSES}
    total_pred = {name: 0 for name in CLASSES}

    use_cuda = device.type == "cuda"
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=use_cuda)
            labels = labels.to(device, non_blocking=use_cuda)

            outputs = model(images)
            _, predictions = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predictions == labels).sum().item()

            for label, pred in zip(labels.tolist(), predictions.tolist()):
                classname = CLASSES[label]
                total_pred[classname] += 1
                if label == pred:
                    correct_pred[classname] += 1

    overall_acc = 100.0 * correct / total
    print(f"Accuracy on {total} test images: {overall_acc:.2f}%")
    for classname in CLASSES:
        acc = 100.0 * correct_pred[classname] / max(total_pred[classname], 1)
        print(f"  {classname:6s}: {acc:.1f}%")


def main() -> None:
    device = get_device()
    print(f"Using device: {device}")

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    transform = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    batch_size = 128 if device.type != "cpu" else 32
    num_workers = 4 if device.type == "cuda" else 2
    pin_memory = device.type == "cuda"

    trainset = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transform
    )
    testset = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=transform
    )

    trainloader = torch.utils.data.DataLoader(
        trainset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )
    testloader = torch.utils.data.DataLoader(
        testset,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )

    sample_images, sample_labels = next(iter(trainloader))
    imshow(
        torchvision.utils.make_grid(sample_images[:16], nrow=4),
        save_path=Path("train_preview.png"),
        show=False,
    )
    print("Sample batch:", " ".join(f"{CLASSES[sample_labels[j]]:6s}" for j in range(min(4, len(sample_labels)))))

    model = Net().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

    train(model, trainloader, criterion, optimizer, device=device, epochs=10, log_every=100)

    ckpt_path = Path("cifar_net.pt")
    torch.save(model.state_dict(), ckpt_path)

    # Reload and verify inference on the same device
    loaded_model = Net().to(device)
    loaded_model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    loaded_model.eval()

    test_images, test_labels = next(iter(testloader))
    with torch.inference_mode():
        outputs = loaded_model(test_images.to(device, non_blocking=pin_memory))
        _, predicted = torch.max(outputs, 1)

    print("GroundTruth:", " ".join(f"{CLASSES[test_labels[j]]:6s}" for j in range(4)))
    print("Predicted:  ", " ".join(f"{CLASSES[predicted[j]]:6s}" for j in range(4)))

    evaluate(loaded_model, testloader, device=device)


if __name__ == "__main__":
    main()