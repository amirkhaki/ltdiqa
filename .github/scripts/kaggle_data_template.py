"""Kaggle CPU kernel script to download and package IQA datasets once."""
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request

CONFIG = json.loads(__CONFIG_JSON__)
ARCHIVE_EXTS = (".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".rar")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def log_disk(label):
    for p in ("/tmp", "/kaggle/working"):
        if os.path.exists(p):
            u = shutil.disk_usage(p)
            print(
                f"[data-prep] disk {label} {p}: free={u.free / (1024 ** 3):.2f}GiB "
                f"used={u.used / (1024 ** 3):.2f}GiB total={u.total / (1024 ** 3):.2f}GiB",
                flush=True,
            )


def verify_koniq_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        if "image_name" not in fields or "set" not in fields:
            raise ValueError(f"Unexpected columns in {path}: {fields}")
        rows = sum(1 for _ in reader)
    if rows == 0:
        raise ValueError(f"{path} contains 0 rows")
    print(f"[data-prep] Verified KonIQ split CSV: {rows} rows", flush=True)


def prune_unused_archives(name, data_root, load_dataset):
    candidates = []
    for root, _, files in os.walk(data_root):
        for fname in files:
            if fname.lower().endswith(ARCHIVE_EXTS):
                candidates.append(os.path.join(root, fname))
    if not candidates:
        return

    backup_dir = "/tmp/_unused_archives"
    if os.path.exists(backup_dir):
        shutil.rmtree(backup_dir)
    os.makedirs(backup_dir, exist_ok=True)

    moved = []
    for src in candidates:
        rel = os.path.relpath(src, data_root)
        dst = os.path.join(backup_dir, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.move(src, dst)
        moved.append((src, dst))

    try:
        ds_check = load_dataset(
            name, dataset_root=data_root, attributes=["dis_img_path", "score"], download=False
        )
        if len(ds_check) <= 0:
            raise RuntimeError("empty dataset without archives")
        sample = str(ds_check[0]["dis_img_path"])
        full = sample if (os.path.isabs(sample) or os.path.exists(sample)) else os.path.join(data_root, sample)
        if not os.path.exists(full):
            raise FileNotFoundError(full)
        shutil.rmtree(backup_dir)
        print(f"[data-prep] Pruned {len(moved)} leftover archive(s) after verifying {name}", flush=True)
    except Exception as exc:
        print(f"[data-prep] Keeping archives for {name} (needed offline: {exc})", flush=True)
        for src, dst in moved:
            os.makedirs(os.path.dirname(src), exist_ok=True)
            shutil.move(dst, src)
        shutil.rmtree(backup_dir, ignore_errors=True)


def ensure_iqadataset_csv(work_dir, iqadataset_mod):
    os.makedirs(work_dir, exist_ok=True)
    dst_csv = os.path.join(work_dir, "csv")
    if os.path.isdir(dst_csv) and os.listdir(dst_csv):
        return dst_csv

    pkg_dir = os.path.dirname(iqadataset_mod.__file__)
    candidates = [
        os.path.join(pkg_dir, "csv"),
        os.path.join(os.path.dirname(pkg_dir), "csv"),
    ]
    src_csv = next((c for c in candidates if os.path.isdir(c) and os.listdir(c)), None)
    if src_csv is None:
        repo_tmp = "/tmp/IQA-Dataset"
        if os.path.exists(repo_tmp):
            shutil.rmtree(repo_tmp)
        print("[data-prep] Fetching csv/ metadata from icbcbicc/IQA-Dataset...", flush=True)
        subprocess.check_call(
            ["git", "clone", "--depth", "1", "https://github.com/icbcbicc/IQA-Dataset.git", repo_tmp]
        )
        src_csv = os.path.join(repo_tmp, "csv")

    if not os.path.isdir(src_csv) or not os.listdir(src_csv):
        raise FileNotFoundError(f"Could not locate non-empty iqadataset csv/ directory (checked {src_csv})")

    shutil.copytree(src_csv, dst_csv, dirs_exist_ok=True)
    print(f"[data-prep] Staged iqadataset csv/ ({len(os.listdir(dst_csv))} files) -> {dst_csv}", flush=True)
    return dst_csv


def main():
    log_disk("start")
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "iqadataset>=0.1.3", "packaging"]
    )
    import iqadataset
    from iqadataset import load_dataset

    work_dir = "/tmp/iqadataset_work"
    csv_dir = ensure_iqadataset_csv(work_dir, iqadataset)
    # iqadataset opens relative paths like 'csv/KonIQ-10k.txt' from cwd.
    os.chdir(work_dir)

    data_root = "/tmp/iqa_data"
    stage_dir = "/tmp/working_stage"
    working_dir = "/kaggle/working"
    os.makedirs(data_root, exist_ok=True)
    os.makedirs(stage_dir, exist_ok=True)
    os.makedirs(working_dir, exist_ok=True)

    # Fetch small metadata/weights first so URL issues fail fast before multi-GB downloads.
    staged_csv = None
    if CONFIG.get("include_koniq_split_csv", True):
        staged_csv = os.path.join(stage_dir, "koniq10k_distributions_sets.csv")
        print(f"[data-prep] Downloading {CONFIG['koniq_split_url']} -> {staged_csv}", flush=True)
        urllib.request.urlretrieve(CONFIG["koniq_split_url"], staged_csv)
        verify_koniq_csv(staged_csv)

    staged_clip = None
    if CONFIG.get("include_clip_vit_l14", True):
        clip_url = CONFIG["clip_vit_l14_url"]
        expected_sha = clip_url.split("/")[-2]
        staged_clip = os.path.join(stage_dir, "ViT-L-14.pt")
        print(f"[data-prep] Downloading CLIP ViT-L-14.pt -> {staged_clip}", flush=True)
        urllib.request.urlretrieve(clip_url, staged_clip)
        actual_sha = sha256_file(staged_clip)
        if actual_sha != expected_sha:
            raise RuntimeError(f"CLIP checksum mismatch: {actual_sha} != {expected_sha}")
        print(
            f"[data-prep] Verified ViT-L-14.pt SHA-256 ({os.path.getsize(staged_clip) / (1024 ** 2):.1f} MiB)",
            flush=True,
        )

    dataset_counts = {}
    for name in CONFIG["datasets"]:
        print(f"[data-prep] Downloading {name} into {data_root}...", flush=True)
        ds = load_dataset(
            name, dataset_root=data_root, attributes=["dis_img_path", "score"], download=True
        )
        n = len(ds)
        if n <= 0:
            raise RuntimeError(f"{name}: iqadataset returned 0 rows")
        sample_path = str(ds[0]["dis_img_path"])
        full = (
            sample_path
            if (os.path.isabs(sample_path) or os.path.exists(sample_path))
            else os.path.join(data_root, sample_path)
        )
        if not os.path.exists(full):
            raise FileNotFoundError(f"{name}: expected sample image at {full}")

        prune_unused_archives(name, data_root, load_dataset)
        dataset_counts[name] = n
        print(f"[data-prep] Verified {name}: {n} images", flush=True)
        log_disk(f"after-{name}")

    # Cache iqadataset's csv/ metadata inside iqa_data.tar so training runs work offline.
    shutil.copytree(csv_dir, os.path.join(data_root, "_iqadataset_csv"), dirs_exist_ok=True)

    # Publish artifacts into /kaggle/working only after all downloads/checks succeed.
    tar_path = os.path.join(working_dir, "iqa_data.tar")
    print(f"[data-prep] Packing {data_root} -> {tar_path} (uncompressed tar)...", flush=True)
    with tarfile.open(tar_path, "w") as tar:
        for entry in sorted(os.listdir(data_root)):
            tar.add(os.path.join(data_root, entry), arcname=entry)
    shutil.rmtree(data_root, ignore_errors=True)
    archive_bytes = os.path.getsize(tar_path)
    print(f"[data-prep] Wrote {tar_path} ({archive_bytes / (1024 ** 3):.2f} GiB)", flush=True)

    if staged_csv:
        shutil.move(staged_csv, os.path.join(working_dir, "koniq10k_distributions_sets.csv"))
    if staged_clip:
        shutil.move(staged_clip, os.path.join(working_dir, "ViT-L-14.pt"))

    manifest = {
        "datasets": list(CONFIG["datasets"]),
        "dataset_counts": dataset_counts,
        "archive": "iqa_data.tar",
        "archive_bytes": archive_bytes,
        "has_koniq_split_csv": staged_csv is not None,
        "has_clip_vit_l14": staged_clip is not None,
    }
    with open(os.path.join(working_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    log_disk("end")
    print("[data-prep] Done:", json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
