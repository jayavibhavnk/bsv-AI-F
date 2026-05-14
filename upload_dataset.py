"""
Pull a dataset from HuggingFace, save it as parquet shards, and upload to Tigris.

Usage:
    python upload_dataset.py
    python upload_dataset.py --dataset TeeZee/dolly-15k-pirate-speech --split train
"""
import argparse
import os
import shutil
import tempfile

from datasets import load_dataset
from huggingface_hub import login

import config
import storage


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="TeeZee/dolly-15k-pirate-speech",
                   help="HuggingFace dataset repo id")
    p.add_argument("--split", default="train",
                   help="Dataset split to upload (default: train)")
    p.add_argument("--max-samples", type=int, default=None,
                   help="Cap the number of samples (useful for quick tests)")
    return p.parse_args()


def main():
    args = parse_args()

    # Authenticate with HuggingFace
    login(token=config.HF_TOKEN, add_to_git_credential=False)

    dataset_name = args.dataset
    split        = args.split
    short_name   = dataset_name.replace("/", "--")   # safe for S3 key

    print(f"[1/3] Loading '{dataset_name}' split='{split}' from HuggingFace …")
    ds = load_dataset(dataset_name, split=split)

    if args.max_samples:
        ds = ds.select(range(min(args.max_samples, len(ds))))
        print(f"      Capped to {len(ds)} samples.")
    else:
        print(f"      {len(ds)} samples loaded.")

    with tempfile.TemporaryDirectory() as tmp:
        local_dir = os.path.join(tmp, short_name)
        os.makedirs(local_dir)

        print(f"[2/3] Saving as parquet to {local_dir} …")
        # save_to_disk writes arrow format; use to_parquet for a single file
        parquet_path = os.path.join(local_dir, f"{split}.parquet")
        ds.to_parquet(parquet_path)

        size_mb = os.path.getsize(parquet_path) / 1_048_576
        print(f"      Written: {split}.parquet ({size_mb:.2f} MB)")

        tigris_prefix = f"{config.PREFIX_DATASETS}/{short_name}"
        print(f"[3/3] Uploading to Tigris under '{tigris_prefix}/' …")
        count = storage.upload_directory(local_dir, tigris_prefix)

    print(f"\nDone. {count} object(s) uploaded to bucket '{config.TIGRIS_BUCKET_NAME}'.")
    print(f"Tigris path: {tigris_prefix}/{split}.parquet")


if __name__ == "__main__":
    main()
