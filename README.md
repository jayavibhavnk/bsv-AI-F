# Tigris LoRA Pipeline

A LoRA fine-tuning pipeline that uses **Tigris** (globally distributed, S3-compatible object storage) as the backend for everything — datasets, mid-training checkpoints, final adapters, and loss logs.

Built to evaluate Tigris as infrastructure for AI training workflows. The entire pipeline — upload, train, inspect, infer — uses a single Tigris bucket as the source of truth.

---

## Why Tigris?

Standard object storage (S3, GCS) creates friction in AI workflows:
- **Per-region buckets** — you manage replication manually when training on different clouds
- **Egress fees** — pulling checkpoints and datasets between regions adds up fast
- **No AI-native tooling** — no MCP server, no drop-in for GPU-native workflows

Tigris solves all three: one global endpoint, zero egress fees, full S3 API compatibility. This pipeline uses `boto3` pointed at `t3.storage.dev` — no Tigris-specific SDK needed.

---

## Project Structure

```
tigris-lora-pipeline/
├── .env                  # Credentials (never commit this)
├── config.py             # All tuneable knobs in one place
├── storage.py            # Tigris/boto3 helpers (upload, download, list)
├── upload_dataset.py     # HuggingFace dataset → parquet → Tigris
├── finetune.py           # Unsloth SFTTrainer + Tigris checkpoint callback
├── list_runs.py          # Inspect all runs/adapters stored in Tigris
├── inference.py          # Pull adapter from Tigris → run a prompt
├── requirements.txt      # Python dependencies
└── output.md             # Recorded outputs from a real end-to-end run
```

---

## Setup

### 1. Prerequisites

- A [Tigris account](https://console.storage.dev) with a bucket and an access key that has **read + write** permissions
- A [HuggingFace token](https://huggingface.co/settings/tokens) with access to the model you want to fine-tune
- A CUDA-enabled GPU (tested on NVIDIA H100 with CUDA 12.8)

### 2. Install dependencies

```bash
pip install -r requirements.txt

# Pin torch to a cu128 build compatible with CUDA 12.8 drivers.
# torch 2.11.0 is the highest cu128 build available.
pip install "torch==2.11.0+cu128" "torchvision==0.26.0+cu128" \
    --index-url https://download.pytorch.org/whl/cu128
```

### 3. Configure `.env`

```bash
# Tigris credentials — from console.storage.dev → Access Keys
TIGRIS_ACCESS_KEY=tid_...
TIGRIS_SECRET_KEY=tsec_...

# Your Tigris bucket name
TIGRIS_BUCKET_NAME=your-bucket-name

# HuggingFace token
HF_TOKEN=hf_...
```

---

## Usage

### Step 1 — Upload a dataset

Pull a dataset from HuggingFace, serialize to parquet, and upload to Tigris:

```bash
python upload_dataset.py
# or with explicit args:
python upload_dataset.py --dataset TeeZee/dolly-15k-pirate-speech --split train

# Limit samples for quick tests:
python upload_dataset.py --max-samples 1000
```

The dataset lands at `lora-datasets/<dataset-name>/train.parquet` in your bucket.

### Step 2 — Fine-tune

Pull the dataset from Tigris, run LoRA fine-tuning, and stream checkpoints back to Tigris every 50 steps:

```bash
python finetune.py --run-name my-run-01

# With overrides:
python finetune.py \
  --run-name my-run-01 \
  --dataset-name TeeZee--dolly-15k-pirate-speech \
  --base-model unsloth/Llama-3.2-1B-Instruct \
  --max-steps 100   # cap steps for a quick smoke test
```

What gets uploaded to Tigris per run:

| Tigris path | Contents | When |
|---|---|---|
| `lora-checkpoints/<run>/step-N/` | 12 checkpoint files (~49 MB) | Every 50 steps |
| `lora-adapters/<run>/` | 7 adapter files (~38 MB) | End of training |
| `lora-logs/<run>.json` | Full loss curve + metadata | End of training |

### Step 3 — List runs

Inspect everything stored in Tigris across all runs:

```bash
python list_runs.py

# Single run detail:
python list_runs.py --run-name my-run-01

# Skip checkpoint listing:
python list_runs.py --adapters-only
```

Example output:
```
Found 2 run(s) in bucket 'trial':

  Run : pirate-run-01
  ├── Adapter    : 7 files, 38.00 MB  (2026-05-14 01:33 UTC)
  ├── Loss log   : final_loss=2.179256  steps=100  elapsed=72.1s
  └── Checkpoints: [step-50, step-100]  total=98.39 MB
```

### Step 4 — Run inference

Pull any adapter from Tigris by run name and generate a response:

```bash
python inference.py --run-name my-run-01 --prompt "Explain how the ocean works"

# More options:
python inference.py \
  --run-name my-run-01 \
  --prompt "What is gravity?" \
  --max-new-tokens 300 \
  --temperature 0.7
```

---

## Configuration (`config.py`)

| Variable | Default | Description |
|---|---|---|
| `BASE_MODEL` | `unsloth/Llama-3.2-1B-Instruct` | Base model to fine-tune |
| `MAX_SEQ_LENGTH` | `2048` | Max token length per sample |
| `LOAD_IN_4BIT` | `True` | QLoRA 4-bit quantisation |
| `LORA_RANK` | `8` | LoRA rank |
| `LORA_ALPHA` | `16` | LoRA alpha |
| `NUM_EPOCHS` | `3` | Training epochs |
| `BATCH_SIZE` | `4` | Per-device batch size |
| `GRAD_ACCUM_STEPS` | `4` | Effective batch = 16 |
| `LEARNING_RATE` | `2e-4` | Peak learning rate |
| `CHECKPOINT_STEPS` | `50` | Upload checkpoint to Tigris every N steps |
| `MAX_STEPS` | `-1` | Set > 0 to cap training for quick tests |

---

## How Tigris is used

The entire pipeline touches Tigris in exactly three ways — all via standard `boto3`:

```python
import boto3

s3 = boto3.client(
    "s3",
    endpoint_url="https://t3.storage.dev",   # ← the only Tigris-specific line
    aws_access_key_id=TIGRIS_ACCESS_KEY,
    aws_secret_access_key=TIGRIS_SECRET_KEY,
    region_name="auto",
)
```

That's it. Every `upload_file`, `download_file`, and `list_objects_v2` call is standard S3 API — swapping back to AWS S3 or Cloudflare R2 is a one-line change.

The `TigrisCheckpointCallback` in `finetune.py` hooks into HuggingFace's `on_save` event to mirror each checkpoint to Tigris as it's written:

```python
class TigrisCheckpointCallback(TrainerCallback):
    def on_save(self, args, state, control, **kwargs):
        step = state.global_step
        storage.upload_directory(
            f"{local_output_dir}/checkpoint-{step}",
            f"lora-checkpoints/{run_name}/step-{step}"
        )
```

---

## Tested hardware & stack

| Component | Version |
|---|---|
| GPU | NVIDIA H100 80GB HBM3 |
| CUDA driver | 12.8 (570.148.08) |
| PyTorch | 2.11.0+cu128 |
| Unsloth | 2025.11.1 |
| Transformers | 4.57.2 |
| TRL | 1.4.0 |
| PEFT | 0.19.1 |
| boto3 | 1.42.72 |
