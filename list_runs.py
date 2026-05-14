"""
List all fine-tune runs stored in Tigris.
Shows adapters, checkpoints, and loss logs per run.

Usage:
    python list_runs.py
    python list_runs.py --adapters-only
"""
import argparse
import json
import tempfile
from datetime import timezone

import config
import storage


def bytes_to_mb(n: int) -> float:
    return n / 1_048_576


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--adapters-only", action="store_true",
                   help="Show only adapter runs (skip checkpoint detail)")
    p.add_argument("--run-name", default=None,
                   help="Show details for a single run")
    return p.parse_args()


def print_run_summary(run_name: str, show_checkpoints: bool = True):
    # --- Adapter ---
    adapter_objects = storage.list_objects(f"{config.PREFIX_ADAPTERS}/{run_name}")
    adapter_size_mb = sum(o["Size"] for o in adapter_objects) / 1_048_576
    upload_date     = (
        max(o["LastModified"] for o in adapter_objects)
        .astimezone(timezone.utc)
        .strftime("%Y-%m-%d %H:%M UTC")
        if adapter_objects else "—"
    )

    print(f"\n  Run : {run_name}")
    print(f"  ├── Adapter    : {len(adapter_objects)} files, {adapter_size_mb:.2f} MB  ({upload_date})")

    # --- Loss log ---
    log_key = f"{config.PREFIX_LOGS}/{run_name}.json"
    if storage.object_exists(log_key):
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            tmp_path = f.name
        storage.download_file(log_key, tmp_path)
        with open(tmp_path) as f:
            log = json.load(f)
        final_loss = log.get("final_loss", "—")
        steps      = log.get("steps", "—")
        elapsed    = log.get("elapsed_s", "—")
        print(f"  ├── Loss log   : final_loss={final_loss}  steps={steps}  elapsed={elapsed}s")
    else:
        print(f"  ├── Loss log   : not found")

    # --- Checkpoints ---
    if show_checkpoints:
        ckpt_prefixes = storage.list_immediate_prefixes(
            f"{config.PREFIX_CHECKPOINTS}/{run_name}"
        )
        if ckpt_prefixes:
            ckpt_sizes = []
            for step_name in sorted(ckpt_prefixes, key=lambda s: int(s.replace("step-", "") or 0)):
                ckpt_objs  = storage.list_objects(
                    f"{config.PREFIX_CHECKPOINTS}/{run_name}/{step_name}"
                )
                size_mb    = sum(o["Size"] for o in ckpt_objs) / 1_048_576
                ckpt_sizes.append((step_name, size_mb))
            total_ckpt_mb = sum(s for _, s in ckpt_sizes)
            steps_str     = ", ".join(n for n, _ in ckpt_sizes)
            print(f"  └── Checkpoints: [{steps_str}]  total={total_ckpt_mb:.2f} MB")
        else:
            print(f"  └── Checkpoints: none")


def main():
    args = parse_args()

    if args.run_name:
        print_run_summary(args.run_name, show_checkpoints=not args.adapters_only)
        return

    run_names = storage.list_immediate_prefixes(config.PREFIX_ADAPTERS)

    if not run_names:
        print("No runs found in Tigris yet.")
        print(f"(looked under bucket='{config.TIGRIS_BUCKET_NAME}' prefix='{config.PREFIX_ADAPTERS}/')")
        return

    print(f"Found {len(run_names)} run(s) in bucket '{config.TIGRIS_BUCKET_NAME}':")
    for run_name in sorted(run_names):
        print_run_summary(run_name, show_checkpoints=not args.adapters_only)

    print()


if __name__ == "__main__":
    main()
