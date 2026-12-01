import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# Controls how aggressively rare moves are up-weighted:
# 0.0 = standard unweighted loss, 0.5 = sqrt inverse frequency (recommended), 1.0 = full inverse frequency
WEIGHT_POWER = 0.5


class VGCBehaviorCloningNet(nn.Module):
    def __init__(self, state_dim, num_actions):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
        )
        self.action_head = nn.Linear(64, num_actions)

    def forward(self, state):
        features = self.encoder(state)
        logits = self.action_head(features)
        return logits


def compute_accuracies(logits, targets, k=3):
    with torch.no_grad():
        preds_top1 = torch.argmax(logits, dim=1)
        top1_acc = (preds_top1 == targets).float().mean().item() * 100.0

        actual_k = min(k, logits.shape[1])
        _, topk_preds = logits.topk(actual_k, dim=1, largest=True, sorted=True)
        topk_correct = topk_preds.eq(targets.view(-1, 1).expand_as(topk_preds))
        topk_acc = topk_correct.any(dim=1).float().mean().item() * 100.0

        return top1_acc, topk_acc


def compute_class_weights(y_train_np, num_actions, power=0.5):
    """Compute normalized inverse-frequency class weights from training labels only."""
    counts = np.bincount(y_train_np, minlength=num_actions).astype(np.float32)

    # Avoid division by zero if any action never appears in the training split
    weights = np.zeros(num_actions, dtype=np.float32)
    nonzero = counts > 0
    weights[nonzero] = 1.0 / (counts[nonzero] ** power)

    # Normalize so the average weight across present classes is 1.0 (keeps loss scale stable)
    if np.any(nonzero):
        weights[nonzero] /= weights[nonzero].mean()

    return torch.tensor(weights, dtype=torch.float32)

def calibrate_temperature(val_logits, val_targets, device):
    """Fit a single positive temperature scalar T on validation logits (Guo et al., 2017)."""
    # Optimize log_temp so T = exp(log_temp) is always strictly positive
    log_temp = nn.Parameter(torch.zeros(1, device=device))
    nll_criterion = nn.CrossEntropyLoss()  # Unweighted NLL for true probability calibration
    optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=50)

    def closure():
        optimizer.zero_grad()
        temp = torch.exp(log_temp)
        loss = nll_criterion(val_logits / temp, val_targets)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(torch.exp(log_temp).item())


def compute_ece(confidences, accuracies, n_bins=10):
    """Compute Expected Calibration Error (lower is better)."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = len(confidences)
    for i in range(n_bins):
        if i == 0:
            mask = (confidences >= bins[i]) & (confidences <= bins[i + 1])
        else:
            mask = (confidences > bins[i]) & (confidences <= bins[i + 1])
        if np.any(mask):
            ece += (mask.sum() / total) * abs(accuracies[mask].mean() - confidences[mask].mean())
    return float(ece)

def run_training():
    dataset_path = "data/processed_dataset.npz"
    if not os.path.exists(dataset_path):
        print(f"Error: {dataset_path} not found. Please run '2_parse_to_dataset.py' first.")
        return

    # Load dataset
    data = np.load(dataset_path)
    X = data["X"]
    y = data["y"]

    num_samples, state_dim = X.shape
    num_actions = int(np.max(y) + 1)

    print("=" * 55)
    print("VGC BEHAVIOR CLONING PIPELINE (CLASS-WEIGHTED)")
    print("=" * 55)
    print(f"Total Samples:     {num_samples}")
    print(f"State Dimension:   {state_dim}")
    print(f"Unique Actions:    {num_actions}")
    print(f"Weight Power:      {WEIGHT_POWER}")

    # Set device & seed
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Hardware Device:   {device}")

    # 70% Train / 15% Validation / 15% Test Split
    indices = np.random.permutation(num_samples)
    train_end = int(0.70 * num_samples)
    val_end = int(0.85 * num_samples)

    train_idx = indices[:train_end]
    val_idx = indices[train_end:val_end]
    test_idx = indices[val_end:]

    print(f"Split Breakdown:   Train={len(train_idx)} | Val={len(val_idx)} | Test={len(test_idx)}")

    # Compute class weights from y_train only
    class_weights = compute_class_weights(y[train_idx], num_actions, power=WEIGHT_POWER).to(device)
    print(f"Class Weights:     min={class_weights[class_weights > 0].min():.3f} | max={class_weights.max():.3f}")

    # Convert to PyTorch Tensors
    X_train = torch.tensor(X[train_idx], dtype=torch.float32)
    y_train = torch.tensor(y[train_idx], dtype=torch.long)

    X_val = torch.tensor(X[val_idx], dtype=torch.float32)
    y_val = torch.tensor(y[val_idx], dtype=torch.long)

    X_test = torch.tensor(X[test_idx], dtype=torch.float32)
    y_test = torch.tensor(y[test_idx], dtype=torch.long)

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=32, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=64, shuffle=False)
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=64, shuffle=False)

    # Initialize model, weighted loss, optimizer
    model = VGCBehaviorCloningNet(state_dim=state_dim, num_actions=num_actions).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    epochs = 20
    print("\nStarting Training...\n")
    print(f"{'Epoch':<6} | {'Train Loss':<12} | {'Val Loss':<10} | {'Val Top-1 (%)':<15} | {'Val Top-3 (%)':<15}")
    print("-" * 65)

    best_val_loss = float("inf")

    train_loss_history = []
    val_loss_history = []
    val_top1_history = []
    val_top3_history = []

    for epoch in range(1, epochs + 1):
        # Training Phase
        model.train()
        train_loss_accum = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            train_loss_accum += loss.item() * len(batch_y)

        train_loss = train_loss_accum / len(train_loader.dataset)

        # Validation Phase
        model.eval()
        val_loss_accum = 0.0
        val_logits_list = []
        val_targets_list = []

        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                logits = model(batch_x)
                loss = criterion(logits, batch_y)
                val_loss_accum += loss.item() * len(batch_y)
                val_logits_list.append(logits)
                val_targets_list.append(batch_y)

        val_loss = val_loss_accum / len(val_loader.dataset)
        val_top1, val_top3 = compute_accuracies(
            torch.cat(val_logits_list), torch.cat(val_targets_list), k=3
        )

        print(f"{epoch:<6} | {train_loss:<12.4f} | {val_loss:<10.4f} | {val_top1:<15.2f} | {val_top3:<15.2f}")

        train_loss_history.append(train_loss)
        val_loss_history.append(val_loss)
        val_top1_history.append(val_top1)
        val_top3_history.append(val_top3)

        # Save checkpoint if best validation loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "vgc_bc_model.pt")

    # Save training history JSON for plotting
    os.makedirs("data", exist_ok=True)
    history = {
        "epochs": list(range(1, epochs + 1)),
        "train_loss": train_loss_history,
        "val_loss": val_loss_history,
        "val_top1": val_top1_history,
        "val_top3": val_top3_history,
    }
    with open("data/training_history.json", "w") as f:
        json.dump(history, f)

    print("\n" + "=" * 55)
    print("CALIBRATION & FINAL TEST EVALUATION (vgc_bc_model.pt)")
    print("=" * 55)
    model.load_state_dict(torch.load("vgc_bc_model.pt", map_location=device))
    model.eval()

    # 1. Collect validation logits from best checkpoint and fit optimal Temperature T
    best_val_logits = []
    best_val_targets = []
    with torch.no_grad():
        for batch_x, batch_y in val_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            best_val_logits.append(model(batch_x))
            best_val_targets.append(batch_y)

    best_val_logits = torch.cat(best_val_logits)
    best_val_targets = torch.cat(best_val_targets)

    optimal_temp = calibrate_temperature(best_val_logits, best_val_targets, device)
    with open("data/calibration_config.json", "w", encoding="utf-8") as f:
        json.dump({"temperature": optimal_temp}, f, indent=2)

    # 2. Evaluate on Test Set (compare uncalibrated vs. temperature-scaled)
    test_loss_accum = 0.0
    test_logits_list = []
    test_targets_list = []

    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            logits = model(batch_x)
            test_loss_accum += criterion(logits, batch_y).item() * len(batch_y)
            test_logits_list.append(logits)
            test_targets_list.append(batch_y)

    test_logits = torch.cat(test_logits_list)
    test_targets = torch.cat(test_targets_list)

    test_loss = test_loss_accum / len(test_loader.dataset)
    test_top1, test_top3 = compute_accuracies(test_logits, test_targets, k=3)

    # Uncalibrated probabilities
    raw_probs = torch.softmax(test_logits, dim=1)
    raw_conf, raw_preds = torch.max(raw_probs, dim=1)
    raw_acc = (raw_preds == test_targets).cpu().numpy().astype(int)
    raw_ece = compute_ece(raw_conf.cpu().numpy(), raw_acc)

    # Calibrated probabilities (divided by learned T)
    cal_probs = torch.softmax(test_logits / optimal_temp, dim=1)
    cal_conf, cal_preds = torch.max(cal_probs, dim=1)
    cal_acc = (cal_preds == test_targets).cpu().numpy().astype(int)
    cal_ece = compute_ece(cal_conf.cpu().numpy(), cal_acc)

    # Save calibrated probabilities for 5_plot_calibration.py
    np.savez(
        "data/calibration_data.npz",
        accuracies=cal_acc,
        confidences=cal_conf.cpu().numpy(),
        raw_confidences=raw_conf.cpu().numpy(),
        temperature=optimal_temp,
    )

    print(f"Learned Temperature:   {optimal_temp:.4f}")
    print(f"Test Loss (Weighted):  {test_loss:.4f}")
    print(f"Test Top-1 Accuracy:   {test_top1:.2f}%")
    print(f"Test Top-3 Accuracy:   {test_top3:.2f}%")
    print(f"Test ECE (Before):     {raw_ece:.4f}")
    print(f"Test ECE (After):      {cal_ece:.4f}")
    print("Saved 'vgc_bc_model.pt' and 'data/calibration_config.json'.")


if __name__ == "__main__":
    run_training()