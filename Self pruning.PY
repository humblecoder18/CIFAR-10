import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np

# custom linear layer with gates
class PrunableLinear(nn.Module):
    def __init__(self, in_f, out_f):
        super().__init__()
        self.weight = nn.Parameter(torch.Tensor(out_f, in_f))
        self.bias = nn.Parameter(torch.Tensor(out_f))
        self.gate_scores = nn.Parameter(torch.Tensor(out_f, in_f))

        # init weights
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))
        nn.init.zeros_(self.bias)
        nn.init.zeros_(self.gate_scores)  # sigmoid(0) = 0.5, neutral start

    def forward(self, x):
        gates = torch.sigmoid(self.gate_scores)
        w = self.weight * gates  # pruned weights
        return nn.functional.linear(x, w, self.bias)


# main network
class PruningNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = PrunableLinear(3072, 512)
        self.fc2 = PrunableLinear(512, 256)
        self.fc3 = PrunableLinear(256, 128)
        self.fc4 = PrunableLinear(128, 10)
        self.relu = nn.ReLU()
        self.bn1 = nn.BatchNorm1d(512)
        self.bn2 = nn.BatchNorm1d(256)
        self.bn3 = nn.BatchNorm1d(128)

    def forward(self, x):
        x = x.view(x.size(0), -1)  # flatten
        x = self.relu(self.bn1(self.fc1(x)))
        x = self.relu(self.bn2(self.fc2(x)))
        x = self.relu(self.bn3(self.fc3(x)))
        x = self.fc4(x)
        return x


def sparsity_loss(model):
    # L1 norm of all gate values across prunable layers
    loss = 0
    for m in model.modules():
        if isinstance(m, PrunableLinear):
            loss += torch.sigmoid(m.gate_scores).sum()
    return loss


def get_loaders(bs=128):
    tfm_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))
    ])
    tfm_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))
    ])
    train_ds = torchvision.datasets.CIFAR10('./data', train=True, download=True, transform=tfm_train)
    test_ds  = torchvision.datasets.CIFAR10('./data', train=False, download=True, transform=tfm_test)
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=2)
    test_loader  = torch.utils.data.DataLoader(test_ds,  batch_size=bs, shuffle=False, num_workers=2)
    return train_loader, test_loader


def train_epoch(model, loader, optimizer, criterion, lam, device):
    model.train()
    correct, total = 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        out = model(imgs)
        loss = criterion(out, labels) + lam * sparsity_loss(model)
        loss.backward()
        optimizer.step()
        correct += out.argmax(1).eq(labels).sum().item()
        total += labels.size(0)
    return 100 * correct / total


def test_acc(model, loader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            out = model(imgs)
            correct += out.argmax(1).eq(labels).sum().item()
            total += labels.size(0)
    return 100 * correct / total


def get_sparsity(model, thresh=1e-2):
    total, pruned = 0, 0
    for m in model.modules():
        if isinstance(m, PrunableLinear):
            g = torch.sigmoid(m.gate_scores).detach()
            total += g.numel()
            pruned += (g < thresh).sum().item()
    return 100 * pruned / total


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)

    train_loader, test_loader = get_loaders()

    lambdas = [1e-5, 1e-4, 1e-3]
    results = {}

    for lam in lambdas:
        print(f"\nTraining with lambda = {lam}")
        model = PruningNet().to(device)
        optimizer = optim.Adam(model.parameters(), lr=1e-3)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(1, 16):
            acc = train_epoch(model, train_loader, optimizer, criterion, lam, device)
            scheduler.step()
            if epoch % 5 == 0:
                sp = get_sparsity(model)
                print(f"  epoch {epoch} | train acc: {acc:.2f}% | sparsity: {sp:.2f}%")

        final_acc = test_acc(model, test_loader, device)
        final_sp  = get_sparsity(model)
        results[lam] = (final_acc, final_sp, model)
        print(f"  Test acc: {final_acc:.2f}% | Sparsity: {final_sp:.2f}%")

    # results table
    print("\nLambda | Test Acc | Sparsity")
    for lam, (acc, sp, _) in results.items():
        print(f"{lam:.0e}  |  {acc:.2f}%  |  {sp:.2f}%")

    # plot gate distribution for best model (medium lambda)
    best_model = results[1e-4][2]
    all_gates = []
    for m in best_model.modules():
        if isinstance(m, PrunableLinear):
            all_gates.append(torch.sigmoid(m.gate_scores).detach().cpu().numpy().flatten())
    all_gates = np.concatenate(all_gates)

    plt.figure(figsize=(9, 4))
    plt.hist(all_gates, bins=100, color='steelblue', edgecolor='white')
    plt.axvline(0.01, color='red', linestyle='--', label='threshold')
    plt.xlabel("Gate value")
    plt.ylabel("Count")
    plt.title("Gate distribution (lambda=1e-4)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("gate_distribution.png", dpi=150)
    plt.close()
    print("Plot saved.")