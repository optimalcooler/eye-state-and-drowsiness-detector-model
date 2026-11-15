"""
SENTINEL // Autonomous Driver Fatigue Monitoring Suite
High-Performance ConvNeXt-Tiny Training & Subject-Independent Evaluation Pipeline
Trained on data/mrl_clean/train and data/mrl_clean/val with AMP FP16.
Evaluated on data/mrl_clean/test across unseen subjects with CPU latency benchmarking.
"""

import os
import time
import argparse
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision import datasets, transforms, models


def build_convnext_model(num_classes: int = 2) -> nn.Module:
    """
    Builds and initializes ConvNeXt-Tiny with modern Vision Transformer-style
    depthwise separable convolutions.
    """
    weights = models.ConvNeXt_Tiny_Weights.DEFAULT
    model = models.convnext_tiny(weights=weights)

    # In torchvision ConvNeXt, classifier is:
    # Sequential(LayerNorm2d, Flatten, Linear(in_features, 1000))
    in_features = model.classifier[2].in_features
    model.classifier[2] = nn.Linear(in_features, num_classes)
    return model


def evaluate_test_set(
    model: nn.Module,
    test_dir: str = "data/mrl_clean/test",
    batch_size: int = 64,
    device: torch.device = None
):
    """
    Evaluates model on test split:
    1. 2x2 Confusion Matrix ([[TN, FP], [FN, TP]]) + Precision & Recall for Close-Eyes.
    2. Per-subject Recall on Close-Eyes for the 6 test subjects (s0005, s0009, s0017, s0018, s0025, s0026).
    3. CPU inference latency at batch size = 1 across 200 warmup + 500 timed passes.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n" + "=" * 75, flush=True)
    print("SENTINEL // TEST SET EVALUATION (SUBJECT-INDEPENDENT BENCHMARK)", flush=True)
    print(f"Test Directory: {test_dir}", flush=True)
    print(f"Evaluation Device: {device}", flush=True)
    print("=" * 75, flush=True)

    if not os.path.exists(test_dir):
        raise FileNotFoundError(f"Test directory not found at {test_dir}")

    test_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    test_dataset = datasets.ImageFolder(root=test_dir, transform=test_transforms)
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    class_names = test_dataset.classes
    print(f"Detected Classes: {class_names} | Total Test Samples: {len(test_dataset):,}", flush=True)

    # Identify index for Close-Eyes
    if "Close-Eyes" in test_dataset.class_to_idx:
        close_idx = test_dataset.class_to_idx["Close-Eyes"]
        open_idx = test_dataset.class_to_idx["Open-Eyes"]
    else:
        close_idx = 0
        open_idx = 1

    model.to(device)
    model.eval()

    all_preds = []
    all_targets = []

    print("\nRunning test inference...", flush=True)
    with torch.inference_mode():
        for batch_idx, (inputs, targets) in enumerate(test_loader):
            inputs = inputs.to(device, non_blocking=True)
            if device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    outputs = model(inputs)
            else:
                outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.numpy())

            if (batch_idx + 1) % 40 == 0 or (batch_idx + 1) == len(test_loader):
                processed = min((batch_idx + 1) * batch_size, len(test_dataset))
                print(f"  Processed {processed:,} / {len(test_dataset):,} test samples...", flush=True)

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    # -------------------------------------------------------------
    # 1. 2x2 Confusion Matrix ([[TN, FP], [FN, TP]]) for Close-Eyes
    # -------------------------------------------------------------
    # Positive (P) = Close-Eyes
    # Negative (N) = Open-Eyes
    is_close_true = (all_targets == close_idx)
    is_close_pred = (all_preds == close_idx)

    tp = int(np.sum((is_close_true) & (is_close_pred)))   # Ground Truth Close, Pred Close
    fn = int(np.sum((is_close_true) & (~is_close_pred)))  # Ground Truth Close, Pred Open
    fp = int(np.sum((~is_close_true) & (is_close_pred)))  # Ground Truth Open, Pred Close
    tn = int(np.sum((~is_close_true) & (~is_close_pred)))  # Ground Truth Open, Pred Open

    confusion_matrix_2x2 = [
        [tn, fp],
        [fn, tp]
    ]

    precision_close = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall_close = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    accuracy = (tp + tn) / len(all_targets) if len(all_targets) > 0 else 0.0

    print("\n" + "-" * 75, flush=True)
    print("1. CONFUSION MATRIX & CLOSE-EYES METRICS", flush=True)
    print("-" * 75, flush=True)
    print("2x2 Confusion Matrix ([[TN, FP], [FN, TP]]):", flush=True)
    print(f"  [[{tn:>6,}, {fp:>6,}],", flush=True)
    print(f"   [{fn:>6,}, {tp:>6,}]]", flush=True)
    print(f"\nBreakdown (Positive = Close-Eyes, Negative = Open-Eyes):", flush=True)
    print(f"  True Negatives  (TN - Open-Eyes correctly identified):  {tn:>6,} ({tn/(tn+fp)*100:.2f}%)", flush=True)
    print(f"  False Positives (FP - Open-Eyes falsely flagged closed): {fp:>6,} ({fp/(tn+fp)*100:.2f}%)", flush=True)
    print(f"  False Negatives (FN - Close-Eyes missed / flagged open): {fn:>6,} ({fn/(fn+tp)*100:.2f}%)", flush=True)
    print(f"  True Positives  (TP - Close-Eyes correctly detected):    {tp:>6,} ({tp/(fn+tp)*100:.2f}%)", flush=True)
    print(f"\n  Overall Test Accuracy:     {accuracy * 100:.2f}%", flush=True)
    print(f"  Precision (Close-Eyes):    {precision_close * 100:.2f}%", flush=True)
    print(f"  Recall (Close-Eyes):       {recall_close * 100:.2f}%", flush=True)

    # -------------------------------------------------------------
    # 2. Per-Subject Recall on Close-Eyes for each of the 6 test subjects
    # -------------------------------------------------------------
    # Test subjects: s0005, s0009, s0017, s0018, s0025, s0026
    target_test_subjects = ["s0005", "s0009", "s0017", "s0018", "s0025", "s0026"]
    subject_stats = defaultdict(lambda: {"close_total": 0, "close_correct": 0})

    for idx, (path, target) in enumerate(test_dataset.samples):
        fname = os.path.basename(path)
        subject_id = fname.split('_')[0]
        if target == close_idx:
            subject_stats[subject_id]["close_total"] += 1
            if all_preds[idx] == close_idx:
                subject_stats[subject_id]["close_correct"] += 1

    print("\n" + "-" * 75, flush=True)
    print("2. PER-SUBJECT RECALL ON CLOSE-EYES (6 TEST SUBJECTS)", flush=True)
    print("-" * 75, flush=True)
    print(f"{'Subject ID':<12} | {'Close Images':<14} | {'Correct Detections':<20} | {'Recall (Close-Eyes)':<20}", flush=True)
    print("-" * 75, flush=True)

    for subj in target_test_subjects:
        stats = subject_stats[subj]
        total_c = stats["close_total"]
        correct_c = stats["close_correct"]
        rec = (correct_c / total_c * 100.0) if total_c > 0 else 0.0
        print(f"{subj:<12} | {total_c:<14,} | {correct_c:<20,} | {rec:>6.2f}%", flush=True)
    print("-" * 75, flush=True)

    # -------------------------------------------------------------
    # 3. CPU Inference Latency Benchmark (Batch Size = 1)
    # -------------------------------------------------------------
    print("\n" + "-" * 75, flush=True)
    print("3. CPU INFERENCE LATENCY BENCHMARK (BATCH SIZE = 1)", flush=True)
    print("-" * 75, flush=True)
    print("Transferring model to CPU for latency measurement...", flush=True)

    cpu_device = torch.device("cpu")
    model_cpu = model.to(cpu_device)
    model_cpu.eval()

    dummy_input = torch.randn(1, 3, 224, 224, device=cpu_device)

    warmup_passes = 200
    timed_passes = 500

    print(f"Executing {warmup_passes} CPU warmup passes...", flush=True)
    with torch.inference_mode():
        for _ in range(warmup_passes):
            _ = model_cpu(dummy_input)

    print(f"Executing {timed_passes} CPU timed inference passes...", flush=True)
    with torch.inference_mode():
        t_start = time.perf_counter()
        for _ in range(timed_passes):
            _ = model_cpu(dummy_input)
        t_end = time.perf_counter()

    total_timed_sec = t_end - t_start
    avg_latency_ms = (total_timed_sec / timed_passes) * 1000.0
    cpu_fps = 1000.0 / avg_latency_ms if avg_latency_ms > 0 else 0.0

    print(f"\nResults across {timed_passes} timed passes at batch size = 1 on CPU:")
    print(f"  Total Benchmark Time:      {total_timed_sec:.3f} seconds", flush=True)
    print(f"  Average Inference Latency: {avg_latency_ms:.2f} ms/frame", flush=True)
    print(f"  Throughput (CPU):          {cpu_fps:.1f} FPS", flush=True)
    print("=" * 75 + "\n", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate ConvNeXt-Tiny on MRL Clean dataset.")
    parser.add_argument("--train_dir", type=str, default="data/mrl_clean/train", help="Train dataset path")
    parser.add_argument("--val_dir", type=str, default="data/mrl_clean/val", help="Val dataset path")
    parser.add_argument("--test_dir", type=str, default="data/mrl_clean/test", help="Test dataset path")
    parser.add_argument("--epochs", type=int, default=6, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for training/validation")
    parser.add_argument("--lr", type=float, default=1e-4, help="Initial learning rate")
    parser.add_argument("--checkpoint", type=str, default="drowsiness_model_convnext.pth", help="Model checkpoint path")
    parser.add_argument("--eval_only", action="store_true", help="Skip training and run evaluation on test set only")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\n" + "=" * 75, flush=True)
    print("SENTINEL // CONVNEXT-TINY PIPELINE (MRL CLEAN)", flush=True)
    print(f"Compute Device: {device}", flush=True)
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"GPU Accelerator: {gpu_name} ({vram_gb:.1f} GB VRAM)", flush=True)
        torch.backends.cudnn.benchmark = True
    print("=" * 75, flush=True)

    # 1. Evaluate-only mode
    if args.eval_only:
        print(f"\n[Sentinel] Mode: Evaluation Only (--eval_only specified).", flush=True)
        if not os.path.exists(args.checkpoint):
            raise FileNotFoundError(f"Checkpoint not found at {args.checkpoint}")
        model = build_convnext_model(num_classes=2)
        print(f"[Sentinel] Loading checkpoint: {args.checkpoint}...", flush=True)
        state_dict = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(state_dict)
        evaluate_test_set(model, test_dir=args.test_dir, batch_size=args.batch_size, device=device)
        return

    # 2. Modern Driving Condition Augmentations
    train_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 3. Load Datasets from data/mrl_clean/train and data/mrl_clean/val
    print(f"\n[Sentinel] Loading train dataset from: {args.train_dir}", flush=True)
    train_dataset = datasets.ImageFolder(root=args.train_dir, transform=train_transforms)

    print(f"[Sentinel] Loading val dataset from:   {args.val_dir}", flush=True)
    val_dataset = datasets.ImageFolder(root=args.val_dir, transform=val_transforms)

    class_names = train_dataset.classes
    print(f"[Sentinel] Detected Classes: {class_names} ({len(train_dataset):,} train, {len(val_dataset):,} val)", flush=True)

    # 4. DataLoaders
    num_workers = 0 if os.name == 'nt' else 4
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=True if num_workers > 0 else False
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=True if num_workers > 0 else False
    )

    # 5. Build Model & Transfer to GPU
    model = build_convnext_model(num_classes=len(class_names))
    model = model.to(device)

    # 6. Loss with Label Smoothing + AdamW + Cosine LR Scheduler
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    # 7. FP16 Mixed Precision Scaler for RTX Tensor Cores
    use_amp = torch.cuda.is_available()
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    # 8. Training Loop
    best_val_acc = 0.0
    best_model_path = args.checkpoint

    print(f"\n[Sentinel] Beginning Training across {args.epochs} Epochs with AMP FP16 on RTX Tensor Cores...")
    for epoch in range(args.epochs):
        epoch_start = time.time()
        print(f"\n--- Epoch {epoch + 1}/{args.epochs} ---", flush=True)

        # --- Training Phase ---
        model.train()
        running_loss = 0.0
        running_corrects = 0
        total_samples = 0

        for batch_idx, (inputs, labels) in enumerate(train_loader):
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast('cuda', enabled=use_amp):
                outputs = model(inputs)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            _, preds = torch.max(outputs, 1)
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data).item()
            total_samples += inputs.size(0)

            if (batch_idx + 1) % 150 == 0 or (batch_idx + 1) == len(train_loader):
                step_acc = (running_corrects / total_samples) * 100.0
                print(f"  Step [{batch_idx + 1}/{len(train_loader)}] "
                      f"Loss: {loss.item():.4f} | Running Acc: {step_acc:.2f}%", flush=True)

        scheduler.step()
        train_loss = running_loss / len(train_dataset)
        train_acc = (running_corrects / len(train_dataset)) * 100.0

        # --- Validation Phase ---
        model.eval()
        val_loss = 0.0
        val_corrects = 0

        with torch.inference_mode():
            for inputs, labels in val_loader:
                inputs = inputs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                with torch.amp.autocast('cuda', enabled=use_amp):
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)

                _, preds = torch.max(outputs, 1)
                val_loss += loss.item() * inputs.size(0)
                val_corrects += torch.sum(preds == labels.data).item()

        val_loss = val_loss / len(val_dataset)
        val_acc = (val_corrects / len(val_dataset)) * 100.0
        epoch_sec = time.time() - epoch_start

        current_lr = scheduler.get_last_lr()[0]
        print(f"Epoch {epoch + 1} Finished in {epoch_sec:.1f}s | LR: {current_lr:.6f}", flush=True)
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%", flush=True)
        print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%", flush=True)

        # Save Best Model Checkpoint
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_model_path)
            print(f"  >>> [*] New Best Model Saved: {best_model_path} ({val_acc:.2f}% Val Acc)", flush=True)

    print(f"\n=======================================================", flush=True)
    print(f"Training Complete! Best Validation Accuracy: {best_val_acc:.2f}%", flush=True)
    print(f"Saved Checkpoint: {best_model_path}", flush=True)
    print(f"=======================================================\n", flush=True)

    # 9. Load best checkpoint and evaluate on data/mrl_clean/test
    print(f"[Sentinel] Loading saved best checkpoint '{best_model_path}' for test evaluation...", flush=True)
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    evaluate_test_set(
        model=model,
        test_dir=args.test_dir,
        batch_size=args.batch_size,
        device=device
    )


if __name__ == '__main__':
    main()
