"""
Self-Pruning Neural Network for CIFAR-10 Classification
========================================================
Tredence AI Engineering Intern - Case Study Solution

A feed-forward neural network with learnable gate parameters that prune
themselves during training via L1 sparsity regularization on sigmoid-gated
weights.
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
    Custom linear layer with one learnable gate_score per weight.

    Forward pass:
        gates          = sigmoid(gate_scores)          # ∈ (0, 1)
        pruned_weights = weight * gates                # element-wise mask
        output         = x @ pruned_weights.T + bias

    The L1 sparsity penalty on gates encourages gate_scores → -∞,
    which drives sigmoid(gate_scores) → 0, pruning those connections.

    All three parameters (weight, gate_scores, bias) are nn.Parameters,
    so PyTorch autograd flows gradients through them in a single backward().
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features

        self.weight      = nn.Parameter(torch.empty(out_features, in_features))
        self.bias        = nn.Parameter(torch.zeros(out_features))

        # Initialize gate_scores at 0  →  sigmoid(0) = 0.5
        # This gives the optimizer equal room to push gates up OR down.
        # Large positive init (e.g. +1) makes gates start near 0.73 and
        # requires a much larger gradient to close them.
        self.gate_scores = nn.Parameter(torch.zeros(out_features, in_features))

        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gates          = torch.sigmoid(self.gate_scores)
        pruned_weights = self.weight * gates
        return F.linear(x, pruned_weights, self.bias)

    def get_gates(self) -> torch.Tensor:
        """Return detached gate values (for analysis only)."""
        return torch.sigmoid(self.gate_scores).detach()

    def sparsity_loss(self) -> torch.Tensor:
        """
        L1 penalty = mean of all gate values in this layer.
        Mean keeps scale in (0,1) regardless of layer size.
        """
        return torch.sigmoid(self.gate_scores).mean()

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}"


# ─────────────────────────────────────────────
# Network Definition
# ─────────────────────────────────────────────

class SelfPruningNet(nn.Module):
    """
    3-hidden-layer MLP for CIFAR-10: 3072 → 512 → 256 → 128 → 10
    All linear layers are PrunableLinear.
    """

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            PrunableLinear(3072, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            PrunableLinear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            PrunableLinear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            PrunableLinear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.view(x.size(0), -1))

    def sparsity_loss(self) -> torch.Tensor:
        """
        Average mean-gate across all PrunableLinear layers.
        Range: (0, 1). Directly comparable to CrossEntropyLoss scale.
        """
        vals = [m.sparsity_loss()
                for m in self.modules()
                if isinstance(m, PrunableLinear)]
        return torch.stack(vals).mean()

    def all_gate_values(self) -> np.ndarray:
        return np.concatenate([
            m.get_gates().cpu().numpy().ravel()
            for m in self.modules()
            if isinstance(m, PrunableLinear)
        ])

    def sparsity_level(self, threshold: float = 0.5) -> float:
        """
        % of gates below threshold.
        We use 0.5 (the sigmoid midpoint) as the natural pruning threshold:
        gate < 0.5  ↔  gate_score < 0  ↔  the network 'wants' to prune it.
        """
        g = self.all_gate_values()
        return float((g < threshold).mean()) * 100.0


# ─────────────────────────────────────────────
# Data Loading
# ─────────────────────────────────────────────

def get_dataloaders(batch_size: int = 128):
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2023, 0.1994, 0.2010)

    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_set = torchvision.datasets.CIFAR10(
        root="./data", train=True,  download=True, transform=train_tf)
    test_set  = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=test_tf)

    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_set, batch_size=batch_size,
                              shuffle=True,  num_workers=2, pin_memory=pin)
    test_loader  = DataLoader(test_set,  batch_size=256,
                              shuffle=False, num_workers=2, pin_memory=pin)
    return train_loader, test_loader


# ─────────────────────────────────────────────
# PART 2 & 3: Training + Evaluation
# ─────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, device, lam):
    """
    Total Loss = CrossEntropyLoss + λ * SparsityLoss
    SparsityLoss = mean gate value across all layers  ∈ (0,1)

    A single backward() updates weights, biases, AND gate_scores together.
    The sparsity gradient pushes gate_scores negative → gates → 0 → pruned.
    """
    model.train()
    total_loss = cls_sum = sp_sum = correct = n = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        logits   = model(images)
        cls_loss = F.cross_entropy(logits, labels)
        sp_loss  = model.sparsity_loss()           # ∈ (0,1)
        loss     = cls_loss + lam * sp_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        bs          = images.size(0)
        total_loss += loss.item()     * bs
        cls_sum    += cls_loss.item() * bs
        sp_sum     += sp_loss.item()  * bs
        correct    += (logits.argmax(1) == labels).sum().item()
        n          += bs

    return total_loss/n, cls_sum/n, sp_sum/n, correct/n*100


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = n = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        correct += (model(images).argmax(1) == labels).sum().item()
        n       += images.size(0)
    return correct / n * 100.0


def run_experiment(lam, train_loader, test_loader, device, epochs=30):
    print(f"\n{'='*60}")
    print(f"  λ = {lam}   ({epochs} epochs)")
    print(f"{'='*60}")

    model     = SelfPruningNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=0)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        loss, cls_l, sp_l, tr_acc = train_one_epoch(
            model, train_loader, optimizer, device, lam)
        scheduler.step()

        if epoch % 5 == 0 or epoch == 1:
            te_acc   = evaluate(model, test_loader, device)
            sparsity = model.sparsity_level()
            # also show raw mean gate so we can see movement even before 0.5
            mean_gate = model.all_gate_values().mean()
            print(
                f"  Epoch {epoch:3d}/{epochs} | "
                f"Loss {loss:.4f} (cls {cls_l:.4f} + λ·sp {lam*sp_l:.4f}) | "
                f"Train {tr_acc:.1f}% | Test {te_acc:.1f}% | "
                f"MeanGate {mean_gate:.3f} | Sparsity {sparsity:.1f}% | "
                f"{time.time()-t0:.1f}s"
            )

    final_acc      = evaluate(model, test_loader, device)
    final_sparsity = model.sparsity_level()
    gate_vals      = model.all_gate_values()
    mean_gate      = gate_vals.mean()

    print(f"\n  ✓ Final Test Accuracy  : {final_acc:.2f}%")
    print(f"  ✓ Mean Gate Value      : {mean_gate:.4f}")
    print(f"  ✓ Final Sparsity Level : {final_sparsity:.2f}%  (gates < 0.5)")
    return final_acc, final_sparsity, gate_vals


# ─────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────

def plot_gate_distributions(results, best_lam):
    lambdas = sorted(results.keys())
    fig, axes = plt.subplots(1, len(lambdas),
                             figsize=(6*len(lambdas), 5), sharey=False)
    if len(lambdas) == 1:
        axes = [axes]

    for ax, lam in zip(axes, lambdas):
        r     = results[lam]
        color = "#1565C0" if lam == best_lam else "#90CAF9"
        ax.hist(r["gates"], bins=100, range=(0, 1),
                color=color, edgecolor="none", alpha=0.85)
        ax.axvline(0.5, color="red", linestyle="--",
                   linewidth=1.2, label="Prune threshold (0.5)")
        ax.set_title(
            f"λ = {lam}\nAcc: {r['accuracy']:.1f}%  |  "
            f"Sparsity: {r['sparsity']:.1f}%",
            fontsize=12,
            fontweight="bold" if lam == best_lam else "normal"
        )
        ax.set_xlabel("Gate Value", fontsize=11)
        ax.set_ylabel("Count",      fontsize=11)
        ax.set_xlim(0, 1)
        ax.legend(fontsize=9)
        if lam == best_lam:
            ax.annotate("★ Best Model", xy=(0.58, 0.88),
                        xycoords="axes fraction", fontsize=10,
                        bbox=dict(boxstyle="round,pad=0.3",
                                  facecolor="#FFF176", alpha=0.9))

    fig.suptitle(
        "Distribution of Final Gate Values — Self-Pruning Network",
        fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig("gate_distributions.png", dpi=150, bbox_inches="tight")
    print("\n  ✓ Plot saved → gate_distributions.png")
    plt.show()


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    torch.manual_seed(42)

    train_loader, test_loader = get_dataloaders(batch_size=128)

    # λ values: low / medium / high sparsity pressure
    # SparsityLoss ∈ (0,1), CrossEntropyLoss ≈ 1.5–2.0 at start
    # so λ=0.5 already applies meaningful pressure
    lambda_values = [0.5, 2.0, 8.0]
    EPOCHS        = 30

    results = {}
    for lam in lambda_values:
        acc, spar, gates = run_experiment(
            lam, train_loader, test_loader, device, epochs=EPOCHS)
        results[lam] = {"accuracy": acc, "sparsity": spar, "gates": gates}

    # ── Summary Table ──────────────────────────────────────────────
    print("\n" + "="*55)
    print(f"{'λ':>8}  {'Test Accuracy':>15}  {'Sparsity (gates<0.5)':>20}")
    print("-"*55)
    for lam in lambda_values:
        r = results[lam]
        print(f"{lam:>8.1f}  {r['accuracy']:>14.2f}%  {r['sparsity']:>19.2f}%")
    print("="*55)

    best_lam = max(results, key=lambda l: results[l]["accuracy"])
    print(f"\n  Best model: λ = {best_lam}")

    plot_gate_distributions(results, best_lam)


if __name__ == "__main__":
    main()