"""
split_mrl.py
Subject-Independent Dataset Splitting for MRL Eye Dataset.

Groups images in data/mrl (Close-Eyes and Open-Eyes) by Subject ID (e.g. s0001),
splits the unique subjects into 70% train, 15% val, and 15% test (random_state=42),
saves the subject partition manifest to split_manifest.json, and copies the files
into data/mrl_clean/{split}/{category}.

Concludes with strict assertion checks verifying zero subject overlap across splits.
"""

import os
import shutil
import json
import argparse
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from sklearn.model_selection import train_test_split


def copy_file_task(src_dst_pair):
    src, dst = src_dst_pair
    shutil.copyfile(src, dst)


def split_mrl(
    src_dir: str = "data/mrl",
    dst_dir: str = "data/mrl_clean",
    manifest_path: str = "split_manifest.json",
    random_state: int = 42,
    num_workers: int = 16
):
    print("=" * 70, flush=True)
    print("MRL DATASET SUBJECT-INDEPENDENT SPLITTER", flush=True)
    print(f"Source Directory:      {src_dir}", flush=True)
    print(f"Destination Directory: {dst_dir}", flush=True)
    print(f"Manifest Output:       {manifest_path}", flush=True)
    print(f"Random State:          {random_state}", flush=True)
    print("=" * 70, flush=True)

    categories = ["Close-Eyes", "Open-Eyes"]
    splits = ["train", "val", "test"]

    # 1. Validate source directories
    for cat in categories:
        cat_path = os.path.join(src_dir, cat)
        if not os.path.isdir(cat_path):
            raise FileNotFoundError(f"Source category folder not found: {cat_path}")

    # 2. Group images by Subject ID: filename.split('_')[0] (e.g. s0001)
    subject_to_files = defaultdict(list)
    total_images_found = 0

    print("\nScanning images and grouping by Subject ID...", flush=True)
    for cat in categories:
        cat_path = os.path.join(src_dir, cat)
        files = [f for f in os.listdir(cat_path) if os.path.isfile(os.path.join(cat_path, f))]
        print(f"  Found {len(files):,} images in {cat_path}", flush=True)
        for fname in files:
            # Extract Subject ID at the start of filename (e.g. 's0001')
            subject_id = fname.split('_')[0]
            src_file_path = os.path.join(cat_path, fname)
            subject_to_files[subject_id].append((cat, fname, src_file_path))
            total_images_found += 1

    unique_subjects = sorted(list(subject_to_files.keys()))
    num_subjects = len(unique_subjects)
    print(f"\nTotal Images Found:    {total_images_found:,}", flush=True)
    print(f"Unique Subject IDs ({num_subjects}): {unique_subjects}", flush=True)

    if num_subjects < 3:
        raise ValueError(f"Need at least 3 subjects to perform train/val/test split, found {num_subjects}")

    # 3. Split unique Subject IDs: 70% train, 15% val, 15% test with random_state=42
    # First split: 70% train, 30% remainder (val + test)
    train_subjects, val_test_subjects = train_test_split(
        unique_subjects,
        test_size=0.30,
        random_state=random_state
    )

    # Second split: split the 30% remainder equally into 15% val and 15% test (0.50 of 0.30 = 0.15)
    val_subjects, test_subjects = train_test_split(
        val_test_subjects,
        test_size=0.50,
        random_state=random_state
    )

    # Sort subject lists for clean, deterministic output
    train_subjects = sorted(train_subjects)
    val_subjects = sorted(val_subjects)
    test_subjects = sorted(test_subjects)

    print("\n" + "-" * 70, flush=True)
    print(f"Subject Split Summary (Total: {num_subjects}):", flush=True)
    print(f"  Train ({len(train_subjects)} subjects, {len(train_subjects)/num_subjects*100:.1f}%): {train_subjects}", flush=True)
    print(f"  Val   ({len(val_subjects)} subjects, {len(val_subjects)/num_subjects*100:.1f}%): {val_subjects}", flush=True)
    print(f"  Test  ({len(test_subjects)} subjects, {len(test_subjects)/num_subjects*100:.1f}%): {test_subjects}", flush=True)
    print("-" * 70, flush=True)

    # 4. Save subject lists to split_manifest.json
    manifest = {
        "train": train_subjects,
        "val": val_subjects,
        "test": test_subjects
    }

    manifest_dir = os.path.dirname(manifest_path)
    if manifest_dir:
        os.makedirs(manifest_dir, exist_ok=True)

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=4)
    print(f"\nSaved subject lists to: {os.path.abspath(manifest_path)}", flush=True)

    # 5. Create destination folder structure: data/mrl_clean/{split}/{category}
    for split in splits:
        for cat in categories:
            os.makedirs(os.path.join(dst_dir, split, cat), exist_ok=True)

    # Map each subject to its target split
    subject_split_map = {}
    for s in train_subjects:
        subject_split_map[s] = "train"
    for s in val_subjects:
        subject_split_map[s] = "val"
    for s in test_subjects:
        subject_split_map[s] = "test"

    # Prepare copy jobs
    copy_tasks = []
    split_counts = {s: {c: 0 for c in categories} for s in splits}

    for subject_id, file_records in subject_to_files.items():
        target_split = subject_split_map[subject_id]
        for cat, fname, src_file_path in file_records:
            target_file_path = os.path.join(dst_dir, target_split, cat, fname)
            copy_tasks.append((src_file_path, target_file_path))
            split_counts[target_split][cat] += 1

    # 6. Copy files into data/mrl_clean/{split}/{category} using multithreading for speed
    print(f"\nCopying {len(copy_tasks):,} files into {dst_dir}/{{split}}/{{category}}...", flush=True)
    t_start = time.time()

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        # Process in batches to display progress
        batch_size = 15000
        for i in range(0, len(copy_tasks), batch_size):
            batch = copy_tasks[i:i + batch_size]
            list(executor.map(copy_file_task, batch))
            copied_so_far = min(i + batch_size, len(copy_tasks))
            print(f"  Progress: {copied_so_far:,} / {len(copy_tasks):,} files copied...", flush=True)

    t_elapsed = time.time() - t_start
    print(f"Finished copying in {t_elapsed:.2f} seconds ({len(copy_tasks)/max(t_elapsed, 0.01):.1f} files/sec).", flush=True)

    # Print distribution breakdown
    print("\n" + "=" * 70, flush=True)
    print("DATASET DISTRIBUTION IN CLEAN DIRECTORY:", flush=True)
    print("=" * 70, flush=True)
    for split in splits:
        close_cnt = split_counts[split]["Close-Eyes"]
        open_cnt = split_counts[split]["Open-Eyes"]
        total_split = close_cnt + open_cnt
        pct = (total_split / total_images_found * 100) if total_images_found > 0 else 0
        print(f"  {split.upper():<5} -> Total: {total_split:>6,} ({pct:>5.1f}%) | Close-Eyes: {close_cnt:>6,} | Open-Eyes: {open_cnt:>6,}", flush=True)
    print("=" * 70, flush=True)

    # 7. RIGOROUS ASSERT CHECKS (Proving zero subject overlap)
    print("\nRunning verification assertion checks...", flush=True)

    train_set = set(train_subjects)
    val_set = set(val_subjects)
    test_set = set(test_subjects)

    # Check 1: In-memory subject sets have zero intersection
    assert len(train_set & val_set) == 0, f"ASSERT FAILED: Subject overlap detected between Train and Val: {train_set & val_set}"
    assert len(train_set & test_set) == 0, f"ASSERT FAILED: Subject overlap detected between Train and Test: {train_set & test_set}"
    assert len(val_set & test_set) == 0, f"ASSERT FAILED: Subject overlap detected between Val and Test: {val_set & test_set}"

    # Check 2: Union covers all unique subjects without omissions
    assert (train_set | val_set | test_set) == set(unique_subjects), "ASSERT FAILED: Split union does not match total unique subjects"

    # Check 3: Manifest file on disk verified
    with open(manifest_path, "r", encoding="utf-8") as f:
        loaded_manifest = json.load(f)
    assert set(loaded_manifest["train"]) == train_set, "ASSERT FAILED: Manifest train subjects mismatch"
    assert set(loaded_manifest["val"]) == val_set, "ASSERT FAILED: Manifest val subjects mismatch"
    assert set(loaded_manifest["test"]) == test_set, "ASSERT FAILED: Manifest test subjects mismatch"
    assert set(loaded_manifest["train"]).isdisjoint(set(loaded_manifest["val"])), "ASSERT FAILED: Manifest overlap train/val"
    assert set(loaded_manifest["train"]).isdisjoint(set(loaded_manifest["test"])), "ASSERT FAILED: Manifest overlap train/test"
    assert set(loaded_manifest["val"]).isdisjoint(set(loaded_manifest["test"])), "ASSERT FAILED: Manifest overlap val/test"

    # Check 4: Physical disk inspection - scan all copied files in data/mrl_clean
    disk_train_subjects = set()
    for cat in categories:
        dir_path = os.path.join(dst_dir, "train", cat)
        assert os.path.isdir(dir_path), f"ASSERT FAILED: Missing directory {dir_path}"
        disk_train_subjects.update(f.split('_')[0] for f in os.listdir(dir_path) if os.path.isfile(os.path.join(dir_path, f)))

    disk_val_subjects = set()
    for cat in categories:
        dir_path = os.path.join(dst_dir, "val", cat)
        assert os.path.isdir(dir_path), f"ASSERT FAILED: Missing directory {dir_path}"
        disk_val_subjects.update(f.split('_')[0] for f in os.listdir(dir_path) if os.path.isfile(os.path.join(dir_path, f)))

    disk_test_subjects = set()
    for cat in categories:
        dir_path = os.path.join(dst_dir, "test", cat)
        assert os.path.isdir(dir_path), f"ASSERT FAILED: Missing directory {dir_path}"
        disk_test_subjects.update(f.split('_')[0] for f in os.listdir(dir_path) if os.path.isfile(os.path.join(dir_path, f)))

    # Assert zero disk overlap between any split
    assert len(disk_train_subjects & disk_val_subjects) == 0, (
        f"ASSERT FAILED: Disk overlap found between train and val: {disk_train_subjects & disk_val_subjects}"
    )
    assert len(disk_train_subjects & disk_test_subjects) == 0, (
        f"ASSERT FAILED: Disk overlap found between train and test: {disk_train_subjects & disk_test_subjects}"
    )
    assert len(disk_val_subjects & disk_test_subjects) == 0, (
        f"ASSERT FAILED: Disk overlap found between val and test: {disk_val_subjects & disk_test_subjects}"
    )

    # Assert disk subjects match the assigned subjects exactly
    assert disk_train_subjects == train_set, "ASSERT FAILED: Train files on disk do not match assigned train subjects"
    assert disk_val_subjects == val_set, "ASSERT FAILED: Val files on disk do not match assigned val subjects"
    assert disk_test_subjects == test_set, "ASSERT FAILED: Test files on disk do not match assigned test subjects"

    print("-" * 70, flush=True)
    print("SUCCESS: ALL ASSERTION CHECKS PASSED!", flush=True)
    print("  [PASS] Zero subject overlap between train and val (train & val == empty set)", flush=True)
    print("  [PASS] Zero subject overlap between train and test (train & test == empty set)", flush=True)
    print("  [PASS] Zero subject overlap between val and test (val & test == empty set)", flush=True)
    print(f"  [PASS] Verified split_manifest.json ({manifest_path})", flush=True)
    print(f"  [PASS] Verified all {len(copy_tasks):,} files on disk in {dst_dir}", flush=True)
    print("-" * 70, flush=True)


def main():
    parser = argparse.ArgumentParser(description="Split MRL dataset by Subject ID with zero subject overlap.")
    parser.add_argument("--src_dir", type=str, default="data/mrl", help="Source directory containing Close-Eyes and Open-Eyes")
    parser.add_argument("--dst_dir", type=str, default="data/mrl_clean", help="Destination directory for clean splits")
    parser.add_argument("--manifest", type=str, default="split_manifest.json", help="Path to output split_manifest.json")
    parser.add_argument("--random_state", type=int, default=42, help="Random seed for splitting")
    parser.add_argument("--workers", type=int, default=16, help="Number of worker threads for parallel file copying")
    args = parser.parse_args()

    split_mrl(
        src_dir=args.src_dir,
        dst_dir=args.dst_dir,
        manifest_path=args.manifest,
        random_state=args.random_state,
        num_workers=args.workers
    )


if __name__ == "__main__":
    main()
