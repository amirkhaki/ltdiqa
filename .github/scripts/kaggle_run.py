"""GitHub Actions helper to push, monitor, and collect Kaggle kernel runs."""
import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time

KONIQ_SPLIT_URL = (
    "https://raw.githubusercontent.com/subpic/koniq/master/metadata/koniq10k_distributions_sets.csv"
)
CLIP_VIT_L14_URL = (
    "https://openaipublic.azureedge.net/clip/models/"
    "b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt"
)
TERMINAL_STATUSES = {"COMPLETE", "ERROR", "CANCELLED", "CANCEL_ACKNOWLEDGED"}


def normalize_slug(raw: str) -> str:
    slug = re.sub(r"[^a-z0-9-]+", "-", raw.strip().lower()).strip("-")
    if not slug:
        raise ValueError(f"Invalid Kaggle kernel slug: {raw!r}")
    return slug


def resolve_kernel_ref(slug_or_ref: str, username: str) -> tuple[str, str]:
    cleaned = slug_or_ref.strip()
    if "/" in cleaned:
        owner, slug = cleaned.split("/", 1)
        norm_slug = normalize_slug(slug)
        return f"{owner.strip()}/{norm_slug}", norm_slug
    norm_slug = normalize_slug(cleaned)
    return f"{username}/{norm_slug}", norm_slug


def parse_bool(raw: str, default: bool = False) -> bool:
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def parse_status(output: str) -> str:
    match = re.search(r'has status\s+["\']?(?:[\w.]+\.)?(\w+)["\']?', output, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    fallback = re.findall(
        r"\b(COMPLETE|ERROR|CANCELLED|CANCEL_ACKNOWLEDGED|RUNNING|QUEUED)\b",
        output,
        re.IGNORECASE,
    )
    return fallback[-1].upper() if fallback else "UNKNOWN"


def _first_nonempty(*env_names: str) -> str:
    for name in env_names:
        val = os.environ.get(name, "").strip()
        if val:
            return val
    return ""


def configure_kaggle_env() -> tuple[str, dict]:
    username = _first_nonempty("CFG_VAR_USERNAME", "CFG_SEC_USERNAME", "KAGGLE_USERNAME")
    token = _first_nonempty("CFG_API_TOKEN", "CFG_KEY", "KAGGLE_API_TOKEN", "KAGGLE_KEY")
    if not username or not token:
        print(
            "::error::Missing Kaggle credentials. Set KAGGLE_USERNAME (variable or secret) "
            "and KAGGLE_API_TOKEN or KAGGLE_KEY (secret).",
            file=sys.stderr,
        )
        sys.exit(1)

    env = os.environ.copy()
    env["KAGGLE_USERNAME"] = username
    if token.startswith("KGAT_"):
        env["KAGGLE_API_TOKEN"] = token
        env.pop("KAGGLE_KEY", None)
    else:
        env["KAGGLE_KEY"] = token
        env.pop("KAGGLE_API_TOKEN", None)
        kaggle_dir = os.path.expanduser("~/.kaggle")
        os.makedirs(kaggle_dir, exist_ok=True)
        kaggle_json = os.path.join(kaggle_dir, "kaggle.json")
        with open(kaggle_json, "w") as f:
            json.dump({"username": username, "key": token}, f)
        os.chmod(kaggle_json, 0o600)
    return username, env


def build_data_payload(username: str) -> tuple[str, dict, dict, str]:
    slug = normalize_slug(os.environ.get("INPUT_KERNEL_SLUG") or "ltdiqa-data")
    kernel_ref = f"{username}/{slug}"
    datasets = os.environ.get("INPUT_DATASETS", "KonIQ-10k LIVE_Challenge").split()
    config = {
        "datasets": datasets,
        "include_koniq_split_csv": parse_bool(os.environ.get("INPUT_INCLUDE_KONIQ_CSV"), True),
        "koniq_split_url": KONIQ_SPLIT_URL,
        "include_clip_vit_l14": parse_bool(os.environ.get("INPUT_INCLUDE_CLIP"), True),
        "clip_vit_l14_url": CLIP_VIT_L14_URL,
    }
    metadata = {
        "id": kernel_ref,
        "title": slug,
        "code_file": "kaggle_runner.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }
    template_path = os.path.join(os.path.dirname(__file__), "kaggle_data_template.py")
    return kernel_ref, metadata, config, template_path


def build_train_payload(username: str) -> tuple[str, dict, dict, str]:
    slug = normalize_slug(os.environ.get("INPUT_KERNEL_SLUG") or "ltdiqa-train")
    kernel_ref = f"{username}/{slug}"
    data_ref, data_slug = resolve_kernel_ref(
        os.environ.get("INPUT_DATA_KERNEL_SLUG") or "ltdiqa-data", username
    )
    accelerator = (os.environ.get("INPUT_ACCELERATOR") or "NvidiaTeslaT4").strip()
    repo = os.environ["GITHUB_REPOSITORY"]
    sha = os.environ["GITHUB_SHA"]

    config = {
        "repo_url": f"https://github.com/{repo}.git",
        "commit_sha": sha,
        "data_kernel_slug": data_slug,
        "train_sets": os.environ.get("INPUT_TRAIN_SETS", "KonIQ-10k").split(),
        "eval_sets": os.environ.get("INPUT_EVAL_SETS", "KonIQ-10k LIVE_Challenge").split(),
        "use_official_koniq_split": parse_bool(os.environ.get("INPUT_OFFICIAL_KONIQ_SPLIT"), True),
        "koniq_split_url": KONIQ_SPLIT_URL,
        "download_missing": parse_bool(os.environ.get("INPUT_DOWNLOAD_MISSING"), False),
        "head_dim": int(os.environ.get("INPUT_HEAD_DIM") or "256"),
        "ffn_dim": int(os.environ.get("INPUT_FFN_DIM") or "512"),
        "origin_mode": (os.environ.get("INPUT_ORIGIN_MODE") or "cls").strip(),
        "delta_mode": (os.environ.get("INPUT_DELTA_MODE") or "diff").strip(),
        "epochs": int(os.environ.get("INPUT_EPOCHS") or "30"),
        "batch_size": int(os.environ.get("INPUT_BATCH_SIZE") or "64"),
        "lr": os.environ.get("INPUT_LR") or "0.00005",
        "weight_decay": os.environ.get("INPUT_WEIGHT_DECAY") or "0.0",
        "num_workers": int(os.environ.get("INPUT_NUM_WORKERS") or "2"),
        "amp": parse_bool(os.environ.get("INPUT_AMP"), True),
        "extra_args": shlex.split(os.environ.get("INPUT_EXTRA_ARGS") or ""),
    }

    metadata = {
        "id": kernel_ref,
        "title": slug,
        "code_file": "kaggle_runner.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": accelerator != "cpu",
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [data_ref],
    }
    if accelerator not in {"", "default", "cpu"}:
        metadata["machine_shape"] = accelerator

    template_path = os.path.join(os.path.dirname(__file__), "kaggle_train_template.py")
    return kernel_ref, metadata, config, template_path


def stage_build_dir(build_dir: str, metadata: dict, config: dict, template_path: str) -> None:
    if os.path.exists(build_dir):
        shutil.rmtree(build_dir)
    os.makedirs(build_dir, exist_ok=True)

    with open(os.path.join(build_dir, "kernel-metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    with open(template_path) as f:
        template_src = f.read()
    rendered = template_src.replace("__CONFIG_JSON__", json.dumps(json.dumps(config)))
    with open(os.path.join(build_dir, "kaggle_runner.py"), "w") as f:
        f.write(rendered)


def poll_until_done(kernel_ref: str, env: dict, initial_delay: int = 15, interval: int = 30) -> str:
    print(f"[kaggle] Waiting {initial_delay}s before polling {kernel_ref}...")
    time.sleep(initial_delay)
    while True:
        res = subprocess.run(
            ["kaggle", "kernels", "status", kernel_ref],
            env=env,
            capture_output=True,
            text=True,
        )
        combined = f"{res.stdout}\n{res.stderr}".strip()
        status = parse_status(combined)
        print(f"[kaggle] {combined} -> parsed={status}", flush=True)
        if status in TERMINAL_STATUSES:
            return status
        time.sleep(interval)


def _clean_text_lines(chunk: str) -> list[str]:
    out = []
    for raw_line in chunk.splitlines():
        final = raw_line.rsplit("\r", 1)[-1].rstrip()
        if final:
            out.append(final)
    return out


def format_kaggle_log(raw_text: str, max_lines: int = 150) -> tuple[list[str], list[str]]:
    stdout_lines, stderr_lines = [], []
    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
            if isinstance(entry, dict) and "data" in entry:
                stream = str(entry.get("stream_name", "stdout")).lower()
                cleaned = _clean_text_lines(str(entry["data"]))
                if stream == "stderr":
                    stderr_lines.extend(cleaned)
                else:
                    for item in cleaned:
                        if (
                            stdout_lines
                            and "Downloading:" in item
                            and "Downloading:" in stdout_lines[-1]
                        ):
                            stdout_lines[-1] = item
                        else:
                            stdout_lines.append(item)
                continue
        except json.JSONDecodeError:
            pass
        stdout_lines.extend(_clean_text_lines(raw_line))
    return stdout_lines[-max_lines:], stderr_lines[-max_lines:]


_ARTIFACT_METADATA_EXTS = (
    ".json", ".csv", ".txt", ".log", ".md", ".yaml", ".yml",
    ".png", ".jpg", ".jpeg", ".svg", ".pdf", ".html",
)


def _prune_files(root_dir: str, keep_fn) -> int:
    if not os.path.isdir(root_dir):
        return 0
    removed = 0
    for root, _, files in os.walk(root_dir):
        for fname in files:
            if not keep_fn(fname):
                os.remove(os.path.join(root, fname))
                removed += 1
    return removed


def download_and_report(
    mode: str,
    kernel_ref: str,
    status: str,
    env: dict,
    out_dir: str,
    include_weights: bool | None = None,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    cmd = ["kaggle", "kernels", "output", kernel_ref, "-p", out_dir]
    if mode == "data":
        # Fetch only the execution log and manifest.json; never download multi-GB dataset archives.
        cmd.extend(["--file-pattern", r"^manifest\.json$"])

    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.stdout:
        print(res.stdout)
    if res.stderr:
        print(res.stderr, file=sys.stderr)

    if mode == "data":
        _prune_files(out_dir, lambda f: f.endswith(".log") or f == "manifest.json")
    else:
        keep_weights = (
            parse_bool(os.environ.get("INPUT_INCLUDE_WEIGHTS"), False)
            if include_weights is None
            else include_weights
        )
        if not keep_weights:
            removed = _prune_files(
                os.path.join(out_dir, "checkpoints"),
                lambda f: "tfevents" in f or f.lower().endswith(_ARTIFACT_METADATA_EXTS),
            )
            if removed:
                print(
                    f"[kaggle] Excluded {removed} checkpoint weight file(s) from GitHub artifact "
                    "(set include_weights=true to keep)"
                )

    for root, _, files in os.walk(out_dir):
        for fname in sorted(files):
            if fname.endswith(".log"):
                log_path = os.path.join(root, fname)
                with open(log_path, errors="replace") as f:
                    stdout_tail, stderr_tail = format_kaggle_log(f.read())
                print(f"\n--- Cleaned stdout tail of {log_path} ---")
                print("\n".join(stdout_tail))
                if stderr_tail:
                    print(f"\n--- stderr of {log_path} ---")
                    print("\n".join(stderr_tail))

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if mode == "data":
        manifest_file = None
        for root, _, files in os.walk(out_dir):
            if "manifest.json" in files:
                manifest_file = os.path.join(root, "manifest.json")
                break
        if summary_path:
            with open(summary_path, "a") as f:
                f.write(f"### Kaggle Data Kernel (`{kernel_ref}`)\n- Status: `{status}`\n")
                if manifest_file:
                    with open(manifest_file) as mf:
                        f.write(f"- Manifest: `{mf.read().strip()}`\n")
        return

    results_file = None
    for root, _, files in os.walk(out_dir):
        if "results.json" in files:
            results_file = os.path.join(root, "results.json")
            break

    if summary_path and results_file:
        with open(results_file) as f:
            payload = json.load(f)
        lines = [
            f"### Kaggle Training Results (`{kernel_ref}`)",
            f"- Status: `{status}`",
            f"- Best val SRCC: `{payload.get('best_val_srcc', 'n/a')}`",
            "",
            "| Dataset | SRCC | PLCC | KRCC | RMSE | N |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for ds_name, m in payload.get("test", {}).items():
            lines.append(
                f"| {ds_name} | {m['srcc']:.4f} | {m['plcc']:.4f} | "
                f"{m['krcc']:.4f} | {m['rmse']:.4f} | {m['n']} |"
            )
        with open(summary_path, "a") as f:
            f.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["data", "train"])
    args = parser.parse_args()

    username, env = configure_kaggle_env()
    if args.mode == "data":
        kernel_ref, metadata, config, template_path = build_data_payload(username)
    else:
        kernel_ref, metadata, config, template_path = build_train_payload(username)

    build_dir = ".kaggle_build"
    stage_build_dir(build_dir, metadata, config, template_path)
    print(f"[kaggle] Pushing {kernel_ref} (mode={args.mode})...")
    subprocess.check_call(["kaggle", "kernels", "push", "-p", build_dir], env=env)
    print(f"[kaggle] Kernel URL: https://www.kaggle.com/code/{kernel_ref}")

    if not parse_bool(os.environ.get("INPUT_WAIT"), True):
        print("[kaggle] wait=false; exiting after push.")
        return

    status = poll_until_done(kernel_ref, env)
    download_and_report(args.mode, kernel_ref, status, env, "kaggle-output")
    if status != "COMPLETE":
        print(f"::error::Kaggle kernel {kernel_ref} ended with status {status}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
