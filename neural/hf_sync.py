"""
Secure Hugging Face sync bridge between local machine and Google Colab Pro GPU:
- `--push-bundle`: builds `sft_base.jsonl`, `sft_aug.jsonl`, `dpo_pairs.jsonl`,
  verifies target HF dataset repo is strictly `private=True`, and uploads the
  training bundle + code modules so Colab Pro runs in 1 click without manual uploads.
- `--pull-results`: downloads `ablation_metrics.json`, `val_preds_qwen.csv`,
  `val_preds_qwen_sft_base.csv`, and `test_preds_qwen.csv` from the private HF repo.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict

from huggingface_hub import HfApi, hf_hub_download

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from neural.dataset_builder import (
    build_sft_and_dpo_records,
    load_csv_rows,
    load_synth_jsonl,
)


def load_env_token() -> str:
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok
    env_file = ROOT_DIR / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("HF_TOKEN="):
                return line.split("=", 1)[1].strip()
    raise RuntimeError("HF_TOKEN not found in environment or .env")


def write_jsonl(path: Path, items: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")


def push_private_bundle(repo_id: str) -> None:
    token = load_env_token()
    api = HfApi(token=token)

    api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)
    info = api.dataset_info(repo_id=repo_id)
    if not info.private:
        raise RuntimeError(f"SECURITY ABORT: {repo_id} is not private! Refusing to upload competition dialogs.")
    print(f"Verified private HF dataset repo: {repo_id} (private={info.private})", flush=True)

    train_rows = load_csv_rows(ROOT_DIR / "data" / "train.csv")
    synth_rows = load_synth_jsonl(ROOT_DIR / "output" / "synth_services_verified.jsonl")
    sft_base, sft_aug, dpo_pairs, stats = build_sft_and_dpo_records(train_rows, synth_rows)

    bundle_dir = ROOT_DIR / "output" / "colab_bundle"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(bundle_dir / "sft_base.jsonl", sft_base)
    write_jsonl(bundle_dir / "sft_aug.jsonl", sft_aug)
    write_jsonl(bundle_dir / "dpo_pairs.jsonl", dpo_pairs)
    (bundle_dir / "dataset_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    # Save aggregate stats in tracked neural/ directory (contains zero raw dialog text)
    (ROOT_DIR / "neural" / "dataset_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Built SFT & DPO datasets:", json.dumps(stats, ensure_ascii=False, indent=2), flush=True)

    uploads = [
        (bundle_dir / "sft_base.jsonl", "bundle/sft_base.jsonl"),
        (bundle_dir / "sft_aug.jsonl", "bundle/sft_aug.jsonl"),
        (bundle_dir / "dpo_pairs.jsonl", "bundle/dpo_pairs.jsonl"),
        (bundle_dir / "dataset_stats.json", "bundle/dataset_stats.json"),
        (ROOT_DIR / "data" / "train.csv", "bundle/train.csv"),
        (ROOT_DIR / "data" / "val.csv", "bundle/val.csv"),
        (ROOT_DIR / "data" / "test.csv", "bundle/test.csv"),
        (ROOT_DIR / "candidates.py", "code/candidates.py"),
        (ROOT_DIR / "metrics.py", "code/metrics.py"),
        (ROOT_DIR / "neural" / "__init__.py", "code/neural/__init__.py"),
        (ROOT_DIR / "neural" / "dataset_builder.py", "code/neural/dataset_builder.py"),
        (ROOT_DIR / "neural" / "train_lora_dpo.py", "code/neural/train_lora_dpo.py"),
    ]
    for local_p, remote_p in uploads:
        print(f"  Uploading {remote_p} ({local_p.stat().st_size / 1024:.1f} KB)...", flush=True)
        api.upload_file(
            path_or_fileobj=str(local_p),
            path_in_repo=remote_p,
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"Sync {remote_p}",
        )
    print(f"All bundle files uploaded privately to {repo_id}!", flush=True)


def pull_colab_results(repo_id: str) -> None:
    token = load_env_token()
    out_dir = ROOT_DIR / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in ["ablation_metrics.json", "val_preds_qwen_sft_base.csv", "val_preds_qwen.csv", "test_preds_qwen.csv"]:
        dl = hf_hub_download(
            repo_id=repo_id,
            filename=f"results/{fname}",
            repo_type="dataset",
            token=token,
        )
        target = out_dir / fname
        target.write_bytes(Path(dl).read_bytes())
        print(f"Downloaded {fname} -> {target} ({target.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--repo-id", type=str, default="pogl16/dialog-price-v2-private")
    p.add_argument("--push-bundle", action="store_true")
    p.add_argument("--pull-results", action="store_true")
    args = p.parse_args()
    if args.push_bundle:
        push_private_bundle(args.repo_id)
    elif args.pull_results:
        pull_colab_results(args.repo_id)
    else:
        p.error("Specify --push-bundle or --pull-results")
