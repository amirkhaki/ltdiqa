"""Inspect the learned LayerSelector block interval from a saved checkpoint.

Usage on Kaggle CPU notebook:
    1. Attach your `ltdiqa-train` notebook via Add Input.
    2. Paste this file into a code cell and run it (defaults to `/kaggle/input`),
       or run locally with `python inspect_selector.py --root path/to/checkpoints/ltdiqa`.
"""
import argparse
import json
import os
import torch


def _read_json(path: str) -> dict:
    if os.path.isfile(path):
        with open(path) as f:
            return json.load(f)
    return {}


def find_best_checkpoint(search_root: str) -> str:
    if os.path.isfile(search_root):
        return search_root
    direct = os.path.join(search_root, "best")
    if os.path.isfile(direct):
        return direct
    for root, _, files in os.walk(search_root):
        if "best" in files:
            return os.path.join(root, "best")
    raise FileNotFoundError(
        f"Could not find 'best' checkpoint under {search_root!r}. "
        "Attach the ltdiqa-train notebook output as Input or pass --root <path>."
    )


def _load_checkpoint(path: str) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def inspect_selector(search_root: str = "/kaggle/input") -> None:
    best_path = find_best_checkpoint(search_root)
    ckpt_dir = os.path.dirname(best_path)
    args = _read_json(os.path.join(ckpt_dir, "args.json"))
    results = _read_json(os.path.join(ckpt_dir, "results.json"))

    layer_start = args.get("layer_start", 0)
    layer_end = args.get("layer_end", 20)
    select_k = args.get("select_k", 5)

    ckpt = _load_checkpoint(best_path)
    model_sd = ckpt["model"]
    if "selector.logits" not in model_sd:
        raise KeyError(f"'selector.logits' not found in {best_path}; keys={sorted(model_sd)[:10]}")

    logits = model_sd["selector.logits"].float()
    probs = torch.softmax(logits, dim=0)
    best_idx = int(logits.argmax())
    chosen_start = layer_start + best_idx
    chosen_layers = list(range(chosen_start, chosen_start + select_k))

    print(f"Checkpoint : {best_path}")
    if results:
        best_val = results.get("best_val_srcc")
        best_val_s = f"{best_val:.4f}" if isinstance(best_val, (int, float)) else str(best_val)
        test_summary = " | ".join(
            f"{ds}: srcc {m['srcc']:.4f} plcc {m['plcc']:.4f}"
            for ds, m in results.get("test", {}).items()
        )
        print(f"Metrics    : best_val_srcc={best_val_s}" + (f" | {test_summary}" if test_summary else ""))
    print(f"Search span: blocks [{layer_start}, {layer_end}), select_k={select_k}")
    print(f"Chosen     : blocks {chosen_layers} (choice idx {best_idx})")

    print("\nAll candidate windows (Gumbel-Softmax logits -> eval argmax):")
    for i in range(len(logits)):
        s = layer_start + i
        mark = "  <-- SELECTED" if i == best_idx else ""
        print(
            f"  [{i:2d}] blocks {list(range(s, s + select_k))}: "
            f"logit={logits[i]:+.4f}, prob={probs[i]:.4f}{mark}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect learned LayerSelector window from a checkpoint.")
    parser.add_argument("--root", default="/kaggle/input", help="checkpoint file, directory, or Kaggle input root")
    cli_args, _ = parser.parse_known_args()  # ignores Jupyter's `-f kernel.json`
    inspect_selector(cli_args.root)
