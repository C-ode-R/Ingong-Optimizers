import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np

BATCH_SIZE = 64
EPOCHS = 20
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)

print(f"Using device: {DEVICE}")

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST('./data', train=False, transform=transform)

train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1000, shuffle=False)

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)

        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)

        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)

        x = self.conv2(x)
        x = F.relu(x)

        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)

        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout2(x)

        x = self.fc2(x)
        return F.log_softmax(x, dim=1)


def train_and_evaluate(optimizer_name, learning_rate=0.01):
    model = CNN().to(DEVICE)

    if optimizer_name == "SGD":
        optimizer = optim.SGD(model.parameters(), lr=learning_rate)
    elif optimizer_name == "Momentum":
        optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9)
    elif optimizer_name == "AdaGrad":
        optimizer = optim.Adagrad(model.parameters(), lr=learning_rate)
    elif optimizer_name == "RMSProp":
        lr = 0.001
        optimizer = optim.RMSprop(model.parameters(), lr=lr)
    elif optimizer_name == "Adam":
        lr = 0.001
        optimizer = optim.Adam(model.parameters(), lr=lr)

    loss_history = []
    acc_history = []

    print(f"Training with {optimizer_name}...")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(DEVICE), target.to(DEVICE)
            optimizer.zero_grad()
            output = model(data)
            loss = F.nll_loss(output, target)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        avg_loss = train_loss / len(train_loader)
        loss_history.append(avg_loss)

        model.eval()
        correct = 0
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(DEVICE), target.to(DEVICE)
                output = model(data)
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()

        acc = 100. * correct / len(test_loader.dataset)
        acc_history.append(acc)

        print(f"  Epoch {epoch}: Loss={avg_loss:.4f}, Acc={acc:.2f}%")

    return loss_history, acc_history


optimizers_to_test = ["SGD", "Momentum", "AdaGrad", "RMSProp", "Adam"]
results = {}

for opt_name in optimizers_to_test:
    loss_hist, acc_hist = train_and_evaluate(opt_name, learning_rate=0.01)
    results[opt_name] = {"loss": loss_hist, "acc": acc_hist}

epochs_range = range(1, EPOCHS + 1)
plt.figure(figsize=(14, 6))

# 학습 손실 곡선
plt.subplot(1, 2, 1)
for opt_name in optimizers_to_test:
    plt.plot(epochs_range, results[opt_name]["loss"], marker='o', label=opt_name)

plt.title("Training Loss per Epoch", fontsize=15)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.legend()

# 정확도
plt.subplot(1, 2, 2)
for opt_name in optimizers_to_test:
    plt.plot(epochs_range, results[opt_name]["acc"], marker='s', label=opt_name)

plt.title("Test Accuracy per Epoch", fontsize=15)
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.show()