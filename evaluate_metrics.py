"""
SENTINEL AI // Academic Evaluation & Statistical Validation Suite
Computes publication-grade metrics on the unseen test dataset:
- Normalized Confusion Matrix (PNG)
- ROC-AUC Curve & Optimal Threshold Analysis (PNG)
- Precision, Recall, Specificity, F1-Score & Accuracy
- Inference Latency Benchmark on NVIDIA RTX 5060 Tensor Cores
- Formatted Markdown / LaTeX Tables for academic thesis
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    precision_recall_fscore_support
)
import matplotlib.pyplot as plt


def evaluate_model(weights_path: str = "drowsiness_model_convnext.pth", test_dir: str = "data/mrl_clean/test", batch_size: int = 128):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("=" * 70)
    print("SENTINEL AI // SCIENTIFIC EVALUATION SUITE")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print(f"Evaluating Model: {weights_path}")
    print(f"Dataset Directory: {test_dir}")
    print("=" * 70)

    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Model checkpoint not found at {weights_path}")
    if not os.path.exists(test_dir):
        raise FileNotFoundError(f"Test directory not found at {test_dir}")

    # 1. Load ConvNeXt-Tiny Model
    model = models.convnext_tiny(weights=None)
    in_features = model.classifier[2].in_features
    model.classifier[2] = nn.Linear(in_features, 2)
    state_dict = torch.load(weights_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    # 2. Data Transforms (Same normalization as training/inference)
    test_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    test_dataset = datasets.ImageFolder(test_dir, transform=test_transforms)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    class_names = test_dataset.classes  # e.g. ['Close-Eyes', 'Open-Eyes']
    if "Close-Eyes" in class_names:
        close_idx = class_names.index("Close-Eyes")
    elif "sleepy" in class_names:
        close_idx = class_names.index("sleepy")
    else:
        close_idx = 0
    print(f"Classes: {class_names} (Positive/Closed index={close_idx}) | Total Test Samples: {len(test_dataset):,}", flush=True)

    y_true = []    # 1 = Close-Eyes (Positive), 0 = Open-Eyes (Negative)
    y_pred = []    # 1 = Close-Eyes (Positive), 0 = Open-Eyes (Negative)
    y_scores = []  # P(Close-Eyes)

    latencies = []
    is_cuda = (device.type == "cuda")

    print(f"\nRunning inference across {len(test_dataset):,} test samples with FP16 Tensor Cores...", flush=True)
    t0 = time.time()
    total_batches = len(test_loader)

    with torch.inference_mode():
        for b_idx, (inputs, targets) in enumerate(test_loader):
            inputs = inputs.to(device, non_blocking=is_cuda)
            
            t_batch_start = time.perf_counter()
            if is_cuda:
                with torch.amp.autocast('cuda', dtype=torch.float16):
                    outputs = model(inputs)
            else:
                outputs = model(inputs)
            if is_cuda:
                torch.cuda.synchronize()
            t_batch_end = time.perf_counter()
            
            latencies.append((t_batch_end - t_batch_start) / inputs.size(0))

            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(probs, dim=1)

            y_true.extend((targets.cpu().numpy() == close_idx).astype(int))
            y_pred.extend((preds.cpu().numpy() == close_idx).astype(int))
            y_scores.extend(probs[:, close_idx].cpu().numpy())

            if (b_idx + 1) % 25 == 0 or (b_idx + 1) == total_batches:
                processed = min((b_idx + 1) * batch_size, len(test_dataset))
                print(f"  Processed [{processed:,} / {len(test_dataset):,}] images ({processed/len(test_dataset)*100:.1f}%)...", flush=True)

    total_eval_time = time.time() - t0
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_scores = np.array(y_scores)

    # 3. Statistical Calculations
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0  # Sensitivity
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)
    avg_latency_ms = np.mean(latencies) * 1000.0

    print("\n" + "=" * 70)
    print("STATISTICAL PERFORMANCE REPORT (TEST DATASET)")
    print("=" * 70)
    print(f"Total Evaluated Images:  {len(y_true):,}")
    print(f"Evaluation Total Time:   {total_eval_time:.2f} seconds ({len(y_true)/total_eval_time:.1f} FPS)")
    print(f"Avg Single-Sample Lat:   {avg_latency_ms:.2f} ms (FP16 Tensor Cores)")
    print("-" * 70)
    print(f"Overall Accuracy:        {accuracy * 100:.2f}%")
    print(f"Sensitivity / Recall:    {recall * 100:.2f}% (Sleepy detection rate)")
    print(f"Specificity:             {specificity * 100:.2f}% (Awake non-alarm rate)")
    print(f"Precision:               {precision * 100:.2f}%")
    print(f"F1-Score:                {f1:.4f}")
    print(f"ROC-AUC Score:           {roc_auc:.4f}")
    print("-" * 70)
    print("Confusion Matrix Breakdown:")
    print(f"  True Negatives (Awake correct):    {tn:,} ({tn/(tn+fp)*100:.2f}%)")
    print(f"  False Positives (Awake false alarm): {fp:,} ({fp/(tn+fp)*100:.2f}%)")
    print(f"  False Negatives (Missed sleepy):     {fn:,} ({fn/(fn+tp)*100:.2f}%)")
    print(f"  True Positives (Sleepy correct):    {tp:,} ({tp/(fn+tp)*100:.2f}%)")
    print("-" * 70)
    print("\nFull Scikit-Learn Classification Report:")
    print(classification_report(y_true, y_pred, target_names=["Open-Eyes (Awake)", "Close-Eyes (Sleepy)"], digits=4))

    # 4. Generate Publication Figures
    plt.style.use('dark_background')

    # Figure 1: Confusion Matrix
    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=300)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    cax = ax.matshow(cm_norm, cmap='Blues', alpha=0.9)
    plt.colorbar(cax)

    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            pct = cm_norm[i, j] * 100
            txt_color = 'black' if pct > 50 else 'white'
            ax.text(j, i, f"{val:,}\n({pct:.2f}%)", ha='center', va='center', color=txt_color, fontsize=13, weight='bold')

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(['Open-Eyes', 'Close-Eyes'], fontsize=11, weight='bold')
    ax.set_yticklabels(['Open-Eyes', 'Close-Eyes'], fontsize=11, weight='bold')
    ax.set_xlabel('Predicted Label (Sentinel AI)', fontsize=12, labelpad=10)
    ax.set_ylabel('Ground Truth Label', fontsize=12, labelpad=10)
    ax.set_title(f"ConvNeXt-Tiny Subject-Disjoint Confusion Matrix\nAccuracy: {accuracy*100:.2f}% | Unseen Test Samples: {len(y_true):,}", fontsize=11.5, pad=16, weight='bold')
    plt.tight_layout()
    cm_path = "confusion_matrix.png"
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f"[Artifact] Saved Confusion Matrix to {cm_path}")

    # Figure 2: ROC-AUC Curve
    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=300)
    ax.plot(fpr, tpr, color='#00F2FE', lw=2.5, label=f'ConvNeXt-Tiny (AUC = {roc_auc:.4f})')
    ax.plot([0, 1], [0, 1], color='#64748B', lw=1.5, linestyle='--', label='Random Chance (AUC = 0.50)')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate (1 - Specificity)', fontsize=11)
    ax.set_ylabel('True Positive Rate (Sensitivity / Recall)', fontsize=11)
    ax.set_title('Receiver Operating Characteristic (ROC) Curve\nEuro NCAP Fatigue Discrimination', fontsize=12, pad=14, weight='bold')
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, linestyle=':', alpha=0.4)
    plt.tight_layout()
    roc_path = "roc_curve.png"
    plt.savefig(roc_path, dpi=300)
    plt.close()
    print(f"[Artifact] Saved ROC Curve to {roc_path}")

    # 5. Formatted LaTeX / Markdown Table Output
    md_table = f"""
### Scientific Evaluation Summary (ConvNeXt-Tiny)
| Metric | Value |
| :--- | :--- |
| **Test Dataset Size** | {len(y_true):,} samples |
| **Overall Accuracy** | **{accuracy * 100:.2f}%** |
| **Sensitivity / Recall** | **{recall * 100:.2f}%** |
| **Specificity** | **{specificity * 100:.2f}%** |
| **Precision** | **{precision * 100:.2f}%** |
| **F1-Score** | **{f1:.4f}** |
| **ROC Area Under Curve (AUC)** | **{roc_auc:.4f}** |
| **Tensor Core FP16 Latency** | **{avg_latency_ms:.2f} ms** |
"""
    print("\n" + md_table)
    print("=" * 70)
    print("Evaluation completed successfully. All artifacts ready for thesis inclusion.")
    print("=" * 70)


if __name__ == "__main__":
    evaluate_model()
