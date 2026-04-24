"""
Self-Pruning Neural Network for CIFAR-10 Classification
========================================================
Tredence AI Engineering Intern - Case Study Solution

This script implements a feed-forward neural network with learnable gate
parameters that allow the network to prune itself during training via L1
sparsity regularization on sigmoid-gated weights.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
import time

# ─────────────────────────────────────────────
# PART 1: PrunableLinear Layer
# ─────────────────────────────────────────────

class PrunableLinear(nn.Module):
    """
    A custom linear layer augmented with learnable gate_scores.

    Each weight w_ij has a corresponding gate score g_ij. During the forward
    pass, gate scores are passed through a Sigmoid to produce gates in (0, 1),
    then element-wise multiplied with weights before the standard linear
    operation. This allows the optimizer to push gate scores to large
    negative values, causing the corresponding gates → 0 and effectively
    pruning those weights.

    Gradients flow through both self.weight and self.gate_scores via standard
    autograd, since all operations (sigmoid, elementwise multiply, F.linear)
    are differentiable.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Standard weight and bias parameters
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))

        # Gate scores: same shape as weight; initialized near 0 so
        # sigmoid(gate_scores) ≈ 0.5 — neither open nor closed at start.
        self.gate_scores = nn.Parameter(torch.zeros(out_features, in_features))

        # Kaiming uniform init for the weight (standard PyTorch default)
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Step 1: Convert gate_scores → gates ∈ (0, 1) via Sigmoid
        gates = torch.sigmoid(self.gate_scores)

        # Step 2: Element-wise mask the weights
        pruned_weights = self.weight * gates

        # Step 3: Standard linear operation with pruned weights
        # F.linear computes x @ pruned_weights.T + bias
        return F.linear(x, pruned_weights, self.bias)

    def get_gates(self) -> torch.Tensor:
        """Return current gate values (detached from graph) for analysis."""
        return torch.sigmoid(self.gate_scores).detach()

    def sparsity_loss(self) -> torch.Tensor:
        """L1 norm of gate values for this layer."""
        return torch.sigmoid(self.gate_scores).sum()

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}"


# ─────────────────────────────────────────────
# Network Definition
# ─────────────────────────────────────────────

class SelfPruningNet(nn.Module):
    """
    Feed-forward network for CIFAR-10 (32×32×3 = 3072 input dims, 10 classes).
    All linear layers use PrunableLinear so every weight has a learnable gate.
    BatchNorm and ReLU are kept as standard modules.
    """

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            PrunableLinear(3072, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            PrunableLinear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            PrunableLinear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            PrunableLinear(256, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)   # flatten spatial dims
        return self.net(x)

    def sparsity_loss(self) -> torch.Tensor:
        """
        Aggregate L1 sparsity loss over ALL PrunableLinear layers.
        SparsityLoss = Σ (sum of gate values across all layers)
        """
        total = torch.tensor(0.0, device=next(self.parameters()).device)
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                total = total + module.sparsity_loss()
        return total

    def all_gate_values(self) -> np.ndarray:
        """Collect all gate values across every PrunableLinear layer."""
        gates = []
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                gates.append(module.get_gates().cpu().numpy().ravel())
        return np.concatenate(gates)

    def sparsity_level(self, threshold: float = 1e-2) -> float:
        """
        Percentage of weights whose gate value < threshold.
        High sparsity ↔ successful pruning.
        """
        gates = self.all_gate_values()
        return float((gates < threshold).mean()) * 100.0


# ─────────────────────────────────────────────
# Data Loading
# ─────────────────────────────────────────────

def get_dataloaders(batch_size: int = 128):
    """Download CIFAR-10 and return train / test DataLoaders."""
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2023, 0.1994, 0.2010)

    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_set = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True, transform=train_transform
    )
    test_set = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=test_transform
    )

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_set,  batch_size=256,        shuffle=False,
                              num_workers=2, pin_memory=True)
    return train_loader, test_loader


# ─────────────────────────────────────────────
# PART 2 & 3: Training Loop + Evaluation
# ─────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, device, lam):
    """
    One full pass over the training set.

    Total Loss = CrossEntropyLoss + λ * SparsityLoss
    Both the classification loss and the sparsity loss update ALL parameters
    (weights, biases, gate_scores) via a single backward pass.
    """
    model.train()
    total_loss = total_cls_loss = total_sp_loss = 0.0
    correct = n = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        logits = model(images)

        cls_loss = F.cross_entropy(logits, labels)
        sp_loss  = model.sparsity_loss()
        loss     = cls_loss + lam * sp_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss     += loss.item()     * images.size(0)
        total_cls_loss += cls_loss.item() * images.size(0)
        total_sp_loss  += sp_loss.item()  * images.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        n       += images.size(0)

    return (total_loss / n, total_cls_loss / n,
            total_sp_loss / n, correct / n * 100)


@torch.no_grad()
def evaluate(model, loader, device):
    """Return test accuracy (%) over the full loader."""
    model.eval()
    correct = n = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        correct += (model(images).argmax(1) == labels).sum().item()
        n       += images.size(0)
    return correct / n * 100.0


def run_experiment(lam: float, train_loader, test_loader,
                   device, epochs: int = 30):
    """
    Train a fresh SelfPruningNet with a given λ and return final metrics.
    Returns: (test_accuracy, sparsity_level, gate_values_array)
    """
    print(f"\n{'='*60}")
    print(f"  λ = {lam:.4f}   ({epochs} epochs)")
    print(f"{'='*60}")

    model = SelfPruningNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        loss, cls_l, sp_l, train_acc = train_one_epoch(
            model, train_loader, optimizer, device, lam
        )
        scheduler.step()
        elapsed = time.time() - t0

        if epoch % 5 == 0 or epoch == 1:
            test_acc   = evaluate(model, test_loader, device)
            sparsity   = model.sparsity_level()
            print(
                f"  Epoch {epoch:3d}/{epochs} | "
                f"Loss {loss:.4f} (cls {cls_l:.4f} + sp {sp_l:.4f}) | "
                f"Train {train_acc:.1f}% | Test {test_acc:.1f}% | "
                f"Sparsity {sparsity:.1f}% | {elapsed:.1f}s"
            )

    final_test_acc = evaluate(model, test_loader, device)
    final_sparsity = model.sparsity_level()
    gate_vals      = model.all_gate_values()

    print(f"\n  ✓ Final Test Accuracy : {final_test_acc:.2f}%")
    print(f"  ✓ Final Sparsity Level: {final_sparsity:.2f}%")

    return final_test_acc, final_sparsity, gate_vals


# ─────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────

def plot_gate_distributions(results: dict, best_lam: float):
    """
    Plot gate-value histograms for all λ values, highlighting the best one.
    A successful result shows a large spike at 0 and a cluster away from 0.
    """
    lambdas = sorted(results.keys())
    ncols   = len(lambdas)
    fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 5), sharey=False)
    if ncols == 1:
        axes = [axes]

    for ax, lam in zip(axes, lambdas):
        gates   = results[lam]["gates"]
        acc     = results[lam]["accuracy"]
        spar    = results[lam]["sparsity"]
        color   = "#2196F3" if lam == best_lam else "#90CAF9"
        outline = "black"   if lam == best_lam else "none"

        ax.hist(gates, bins=80, range=(0, 1), color=color,
                edgecolor=outline, linewidth=0.3)
        ax.set_title(
            f"λ = {lam}\nAcc: {acc:.1f}%  |  Sparsity: {spar:.1f}%",
            fontsize=12, fontweight="bold" if lam == best_lam else "normal"
        )
        ax.set_xlabel("Gate Value", fontsize=11)
        ax.set_ylabel("Count",      fontsize=11)
        ax.set_xlim(0, 1)
        if lam == best_lam:
            ax.annotate("★ Best Model", xy=(0.65, 0.92),
                        xycoords="axes fraction",
                        fontsize=10, color="black",
                        bbox=dict(boxstyle="round,pad=0.3",
                                  facecolor="#FFF176", alpha=0.9))

    fig.suptitle("Distribution of Final Gate Values — Self-Pruning Network",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig("gate_distributions.png", dpi=150, bbox_inches="tight")
    print("\n  ✓ Gate distribution plot saved → gate_distributions.png")
    plt.show()


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    torch.manual_seed(42)
    if device.type == "cuda":
        torch.cuda.manual_seed(42)

    train_loader, test_loader = get_dataloaders(batch_size=128)

    # Three λ values: low / medium / high
    lambda_values = [1e-5, 1e-4, 1e-3]
    EPOCHS        = 30            # increase to 50–60 for better accuracy

    results = {}
    for lam in lambda_values:
        acc, spar, gates = run_experiment(
            lam, train_loader, test_loader, device, epochs=EPOCHS
        )
        results[lam] = {"accuracy": acc, "sparsity": spar, "gates": gates}

    # ── Summary Table ──────────────────────────────────────────────────────
    print("\n" + "="*55)
    print(f"{'λ':>10}  {'Test Accuracy':>15}  {'Sparsity Level':>15}")
    print("-"*55)
    for lam in lambda_values:
        r = results[lam]
        print(f"{lam:>10.0e}  {r['accuracy']:>14.2f}%  {r['sparsity']:>14.2f}%")
    print("="*55)

    # Pick best model as the one with highest accuracy
    best_lam = max(results, key=lambda l: results[l]["accuracy"])
    print(f"\n  Best accuracy achieved with λ = {best_lam}")

    # ── Gate Distribution Plot ─────────────────────────────────────────────
    plot_gate_distributions(results, best_lam)


if __name__ == "__main__":
    main()
