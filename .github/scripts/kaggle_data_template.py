"""Kaggle CPU kernel script to download and package IQA datasets once."""
import csv
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import urllib.request

CONFIG = json.loads(__CONFIG_JSON__)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_koniq_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        if "image_name" not in fields or "set" not in fields:
            raise ValueError(f"Unexpected columns in {path}: {fields}")
        rows = sum(1 for _ in reader)
    if rows == 0:
        raise ValueError(f"{path} contains 0 rows")
    print(f"[data-prep] Verified KonIQ split CSV: {rows} rows")


def main():
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "iqadataset>=0.1.3", "packaging"]
    )
    from iqadataset import load_dataset

    data_root = "/tmp/iqa_data"
    working_dir = "/kaggle/working"
    os.makedirs(data_root, exist_ok=True)
    os.makedirs(working_dir, exist_ok=True)

    dataset_counts = {}
    for name in CONFIG["datasets"]:
        print(f"[data-prep] Downloading {name} into {data_root}...")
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

        # Verify offline reload (download=False) succeeds before archiving.
        ds_offline = load_dataset(
            name, dataset_root=data_root, attributes=["dis_img_path", "score"], download=False
        )
        if len(ds_offline) != n:
            raise RuntimeError(f"{name}: offline check mismatch ({len(ds_offline)} != {n})")
        dataset_counts[name] = n
        print(f"[data-prep] Verified {name}: {n} images")

    tar_path = os.path.join(working_dir, "iqa_data.tar")
    print(f"[data-prep] Packing {data_root} -> {tar_path} (uncompressed tar)...")
    with tarfile.open(tar_path, "w") as tar:
        for entry in sorted(os.listdir(data_root)):
            tar.add(os.path.join(data_root, entry), arcname=entry)
    archive_bytes = os.path.getsize(tar_path)
    print(f"[data-prep] Wrote {tar_path} ({archive_bytes / (1024 ** 3):.2f} GiB)")

    has_csv = False
    if CONFIG.get("include_koniq_split_csv", True):
        csv_path = os.path.join(working_dir, "koniq10k_distributions_sets.csv")
        print(f"[data-prep] Downloading {CONFIG['koniq_split_url']} -> {csv_path}")
        urllib.request.urlretrieve(CONFIG["koniq_split_url"], csv_path)
        verify_koniq_csv(csv_path)
        has_csv = True

    has_clip = False
    if CONFIG.get("include_clip_vit_l14", True):
        clip_url = CONFIG["clip_vit_l14_url"]
        expected_sha = clip_url.split("/")[-2]
        clip_path = os.path.join(working_dir, "ViT-L-14.pt")
        print(f"[data-prep] Downloading CLIP ViT-L-14.pt -> {clip_path}")
        urllib.request.urlretrieve(clip_url, clip_path)
        actual_sha = sha256_file(clip_path)
        if actual_sha != expected_sha:
            raise RuntimeError(f"CLIP checksum mismatch: {actual_sha} != {expected_sha}")
        has_clip = True
        print(f"[data-prep] Verified ViT-L-14.pt SHA-256 ({os.path.getsize(clip_path) / (1024 ** 2):.1f} MiB)")

    manifest = {
        "datasets": list(CONFIG["datasets"]),
        "dataset_counts": dataset_counts,
        "archive": "iqa_data.tar",
        "archive_bytes": archive_bytes,
        "has_koniq_split_csv": has_csv,
        "has_clip_vit_l14": has_clip,
    }
    manifest_path = os.path.join(working_dir, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print("[data-prep] Done:", json.dumps(manifest))


if __name__ == "__main__":
    main()
