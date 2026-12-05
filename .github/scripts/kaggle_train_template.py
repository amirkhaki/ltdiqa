"""Kaggle GPU kernel script to run ltdiqa training using cached dataset inputs."""
import json
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request

CONFIG = json.loads(__CONFIG_JSON__)


def find_data_input_dir(preferred_slug, input_root="/kaggle/input"):
    if not os.path.isdir(input_root):
        return None
    preferred = os.path.join(input_root, preferred_slug)
    if os.path.isdir(preferred):
        return preferred

    # Newer Kaggle runtimes mount kernel_sources under /kaggle/input/notebooks/<owner>/<slug>/.
    matched_slug_dir = None
    first_artifact_dir = None
    for root, dirs, files in os.walk(input_root):
        dirs.sort()
        has_artifacts = "iqa_data.tar" in files or "manifest.json" in files
        is_slug = os.path.basename(root) == preferred_slug
        if has_artifacts and is_slug:
            return root
        if has_artifacts and first_artifact_dir is None:
            first_artifact_dir = root
        if is_slug and matched_slug_dir is None:
            matched_slug_dir = root
    return first_artifact_dir or matched_slug_dir


def stage_cached_inputs(data_dir):
    data_root = "/tmp/iqa_data"
    os.makedirs(data_root, exist_ok=True)
    manifest = {}

    if data_dir is None:
        if not CONFIG.get("download_missing", False):
            input_root = "/kaggle/input"
            if os.path.isdir(input_root):
                tree = []
                for root, dirs, files in os.walk(input_root):
                    for f in sorted(files):
                        tree.append(os.path.join(root, f))
                print(f"[train-runner] Contents under {input_root}: {tree[:50]}", flush=True)
            raise FileNotFoundError(
                f"Data kernel '{CONFIG['data_kernel_slug']}' not found under /kaggle/input. "
                "Run 'Prepare IQA Data on Kaggle' first or enable download_missing."
            )
        print("[train-runner] No cached data kernel found; relying on --download")
        return data_root, manifest

    print(f"[train-runner] Found mounted data kernel input: {data_dir}")
    manifest_path = os.path.join(data_dir, "manifest.json")
    if os.path.isfile(manifest_path):
        with open(manifest_path) as f:
            manifest = json.load(f)
        print(f"[train-runner] Data manifest: {json.dumps(manifest)}")

    tar_path = os.path.join(data_dir, "iqa_data.tar")
    if os.path.isfile(tar_path):
        print(f"[train-runner] Extracting {tar_path} -> {data_root}...")
        with tarfile.open(tar_path, "r") as tar:
            tar.extractall(data_root)
    elif not CONFIG.get("download_missing", False):
        raise FileNotFoundError(f"Expected {tar_path} in mounted data kernel {data_dir}")

    clip_src = os.path.join(data_dir, "ViT-L-14.pt")
    if os.path.isfile(clip_src):
        clip_cache_dir = os.path.expanduser("~/.cache/clip")
        os.makedirs(clip_cache_dir, exist_ok=True)
        clip_dst = os.path.join(clip_cache_dir, "ViT-L-14.pt")
        if not os.path.exists(clip_dst):
            try:
                os.symlink(clip_src, clip_dst)
            except OSError:
                shutil.copy2(clip_src, clip_dst)
        print(f"[train-runner] Cached CLIP weights at {clip_dst}")

    return data_root, manifest


def ensure_iqadataset_csv(repo_dir, data_root):
    dst_csv = os.path.join(repo_dir, "csv")
    if os.path.isdir(dst_csv) and os.listdir(dst_csv):
        return dst_csv

    import iqadataset

    pkg_dir = os.path.dirname(iqadataset.__file__)
    candidates = [
        os.path.join(data_root, "_iqadataset_csv"),
        os.path.join(pkg_dir, "csv"),
        os.path.join(os.path.dirname(pkg_dir), "csv"),
    ]
    src_csv = next((c for c in candidates if os.path.isdir(c) and os.listdir(c)), None)
    if src_csv is None:
        repo_tmp = "/tmp/IQA-Dataset"
        if os.path.exists(repo_tmp):
            shutil.rmtree(repo_tmp)
        print("[train-runner] Fetching csv/ metadata from icbcbicc/IQA-Dataset...", flush=True)
        subprocess.check_call(
            ["git", "clone", "--depth", "1", "https://github.com/icbcbicc/IQA-Dataset.git", repo_tmp]
        )
        src_csv = os.path.join(repo_tmp, "csv")

    if os.path.exists(dst_csv):
        shutil.rmtree(dst_csv)
    shutil.copytree(src_csv, dst_csv)
    print(f"[train-runner] Staged iqadataset csv/ ({len(os.listdir(dst_csv))} files) -> {dst_csv}", flush=True)
    return dst_csv


def main():
    data_dir = find_data_input_dir(CONFIG["data_kernel_slug"])
    data_root, manifest = stage_cached_inputs(data_dir)

    repo_dir = "/tmp/ltdiqa"
    if os.path.exists(repo_dir):
        shutil.rmtree(repo_dir)
    subprocess.check_call(["git", "clone", CONFIG["repo_url"], repo_dir])
    subprocess.check_call(["git", "checkout", CONFIG["commit_sha"]], cwd=repo_dir)

    # Install only dependencies missing from Kaggle's PyTorch/CUDA image.
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "iqadataset>=0.1.3",
            "ftfy",
            "regex",
            "tensorboardX",
            "packaging",
        ]
    )
    ensure_iqadataset_csv(repo_dir, data_root)

    train_sets = CONFIG["train_sets"]
    eval_sets = CONFIG["eval_sets"]
    extra_args = list(CONFIG.get("extra_args", []))

    import torch

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    print(f"[train-runner] Detected CUDA devices: {n_gpus}", flush=True)
    if n_gpus > 1:
        launch = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={n_gpus}",
            "train_iqa.py",
        ]
    else:
        launch = [sys.executable, "train_iqa.py"]

    cmd = [
        *launch,
        "--name",
        "ltdiqa",
        "--dataset_root",
        data_root,
        "--checkpoints_dir",
        "/kaggle/working/checkpoints",
        "--split_dir",
        "/kaggle/working/splits",
        "--head_dim",
        str(CONFIG.get("head_dim", 256)),
        "--ffn_dim",
        str(CONFIG["ffn_dim"]),
        "--origin_mode",
        str(CONFIG.get("origin_mode", "cls")),
        "--delta_mode",
        str(CONFIG.get("delta_mode", "diff")),
        "--epochs",
        str(CONFIG["epochs"]),
        "--batch_size",
        str(CONFIG["batch_size"]),
        "--lr",
        str(CONFIG["lr"]),
        "--weight_decay",
        str(CONFIG["weight_decay"]),
        "--num_workers",
        str(CONFIG["num_workers"]),
    ]

    if train_sets:
        cmd.extend(["--train_sets", *train_sets])
    if eval_sets:
        cmd.extend(["--eval_sets", *eval_sets])

    cached_sets = set(manifest.get("datasets", []))
    requested_sets = set(train_sets) | set(eval_sets)
    if CONFIG.get("download_missing", False) or not requested_sets.issubset(cached_sets):
        missing = sorted(requested_sets - cached_sets)
        print(f"[train-runner] Enabling --download (missing from manifest: {missing})")
        cmd.append("--download")

    has_split_override = any(a == "--split_csv" or a.startswith("--split_csv=") for a in extra_args)
    if CONFIG.get("use_official_koniq_split", True) and "KonIQ-10k" in train_sets and not has_split_override:
        cached_csv = os.path.join(data_dir, "koniq10k_distributions_sets.csv") if data_dir else ""
        if cached_csv and os.path.isfile(cached_csv):
            csv_path = cached_csv
        else:
            csv_path = "/tmp/koniq10k_distributions_sets.csv"
            urllib.request.urlretrieve(CONFIG["koniq_split_url"], csv_path)
        print(f"[train-runner] Using official KonIQ split CSV: {csv_path}")
        cmd.extend(["--split_csv", f"KonIQ-10k={csv_path}"])

    if not CONFIG.get("amp", True) and "--no_amp" not in extra_args:
        cmd.append("--no_amp")

    cmd.extend(extra_args)
    print("[train-runner] Running:", " ".join(cmd))
    subprocess.check_call(cmd, cwd=repo_dir)


if __name__ == "__main__":
    main()
