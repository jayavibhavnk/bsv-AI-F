# Tigris LoRA Pipeline — Run Output

**Date:** 2026-05-14  
**Environment:** Lightning AI Studio · NVIDIA H100 80GB HBM3 · CUDA 12.8 · PyTorch 2.11.0+cu128  
**Model:** unsloth/Llama-3.2-1B-Instruct  
**Dataset:** TeeZee/dolly-15k-pirate-speech (15,011 samples)  
**Storage:** Tigris Object Storage (`t3.storage.dev`) — bucket `trial`

---

## Script 1: `upload_dataset.py`

**Command:**
```
python upload_dataset.py
```

**Output:**
```
[1/3] Loading 'TeeZee/dolly-15k-pirate-speech' split='train' from HuggingFace …
      15011 samples loaded.
[2/3] Saving as parquet to /tmp/tmpow4s4rm4/TeeZee--dolly-15k-pirate-speech …
      Written: train.parquet (7.26 MB)
[3/3] Uploading to Tigris under 'lora-datasets/TeeZee--dolly-15k-pirate-speech/' …

Done. 1 object(s) uploaded to bucket 'trial'.
Tigris path: lora-datasets/TeeZee--dolly-15k-pirate-speech/train.parquet
```

**Result:** 15,011 samples serialised to a single 7.26 MB parquet file and uploaded to Tigris. ✅

---

## Script 2: `finetune.py`

**Command:**
```
python finetune.py --run-name pirate-run-01 --max-steps 100
```

**Output:**
```
🦥 Unsloth: Will patch your computer to enable 2x faster free finetuning.
🦥 Unsloth Zoo will now patch everything to make training faster!

[1/6] Downloading dataset from Tigris 'lora-datasets/TeeZee--dolly-15k-pirate-speech/' …
      Loaded 15011 samples from Tigris.

[2/6] Loading base model 'unsloth/Llama-3.2-1B-Instruct' with Unsloth …
==((====))==  Unsloth 2025.11.1: Fast Llama patching. Transformers: 4.57.2.
   \\   /|    NVIDIA H100 80GB HBM3. Num GPUs = 1. Max memory: 79.189 GB. Platform: Linux.
O^O/ \_/ \    Torch: 2.11.0+cu128. CUDA: 9.0. CUDA Toolkit: 12.8. Triton: 3.6.0
\        /    Bfloat16 = TRUE. FA [Xformers = 0.0.35. FA2 = False]
 "-____-"     Free license: http://github.com/unslothai/unsloth

[3/6] Attaching LoRA adapter …
Unsloth 2025.11.1 patched 16 layers with 16 QKV layers, 16 O layers and 16 MLP layers.

[4/6] Formatting dataset with chat template …
      Map: 100%|██████████| 15011/15011 [00:01<00:00, 10770.76 examples/s]
      Example:
      <|begin_of_text|><|start_header_id|>system<|end_header_id|>
      Cutting Knowledge Date: December 2023 · Today Date: 14 May 2026
      <|eot_id|><|start_header_id|>user<|end_header_id|>
      When did Virgin Australia start operating?
      Context: Virgin Australia, the trading name of Virgin Australia Airlines Pty Ltd …

[5/6] Training … (run_name='pirate-run-01')
==((====))==  Unsloth - 2x faster free finetuning | Num GPUs used = 1
   \\   /|    Num examples = 15,011 | Num Epochs = 1 | Total steps = 100
O^O/ \_/ \    Batch size per device = 4 | Gradient accumulation steps = 4
\        /    Data Parallel GPUs = 1 | Total batch size (4 x 4 x 1) = 16
 "-____-"     Trainable parameters = 5,636,096 of 1,241,450,496 (0.45% trained)

  step 10/100  loss: 3.1356  lr: 9e-05      epoch: 0.01
  step 20/100  loss: 2.5337  lr: 1.9e-04    epoch: 0.02
  step 30/100  loss: 2.2011  lr: 1.775e-04  epoch: 0.03
  step 40/100  loss: 2.1228  lr: 1.525e-04  epoch: 0.04
  step 50/100  loss: 2.0028  lr: 1.275e-04  epoch: 0.05

[Tigris] Uploading checkpoint step-50 → 'lora-checkpoints/pirate-run-01/step-50/' …
[Tigris] checkpoint-50: 12 files in 3.4s

  step 60/100  loss: 2.0062  lr: 1.025e-04  epoch: 0.06
  step 70/100  loss: 1.9491  lr: 7.75e-05   epoch: 0.07
  step 80/100  loss: 1.9449  lr: 5.25e-05   epoch: 0.09
  step 90/100  loss: 1.9735  lr: 2.75e-05   epoch: 0.10
  step 100/100 loss: 1.9229  lr: 2.5e-06    epoch: 0.11

[Tigris] Uploading checkpoint step-100 → 'lora-checkpoints/pirate-run-01/step-100/' …
[Tigris] checkpoint-100: 12 files in 3.3s

  train_runtime: 71.26s | train_samples_per_second: 22.454 | final_loss: 2.1793

      Training complete in 72s | final loss: 2.1793

[6/6] Saving final adapter locally …
      Uploading adapter → 'lora-adapters/pirate-run-01/' …
      7 files uploaded in 2.3s
      Loss log uploaded → 'lora-logs/pirate-run-01.json'

Run 'pirate-run-01' complete.
  Adapter : lora-adapters/pirate-run-01/
  Log     : lora-logs/pirate-run-01.json
```

**Training summary:**

| Metric | Value |
|---|---|
| Steps | 100 |
| Total elapsed | 72s |
| Final loss | 2.1793 |
| Trainable params | 5,636,096 (0.45%) |
| Throughput | 22.45 samples/sec |
| Checkpoints pushed to Tigris | step-50, step-100 (12 files each, ~3.4s per upload) |
| Final adapter pushed to Tigris | 7 files, ~2.3s |

**Loss curve:**

| Step | Loss | LR |
|---|---|---|
| 10 | 3.1356 | 9.00e-05 |
| 20 | 2.5337 | 1.90e-04 |
| 30 | 2.2011 | 1.78e-04 |
| 40 | 2.1228 | 1.53e-04 |
| 50 | 2.0028 | 1.28e-04 |
| 60 | 2.0062 | 1.03e-04 |
| 70 | 1.9491 | 7.75e-05 |
| 80 | 1.9449 | 5.25e-05 |
| 90 | 1.9735 | 2.75e-05 |
| 100 | 1.9229 | 2.50e-06 |

**Result:** Full training loop completed. Checkpoints uploaded to Tigris mid-training at every 50 steps, final adapter + loss log uploaded on completion. ✅

---

## Script 3: `list_runs.py`

**Command:**
```
python list_runs.py
```

**Output:**
```
Found 1 run(s) in bucket 'trial':

  Run : pirate-run-01
  ├── Adapter    : 7 files, 38.00 MB  (2026-05-14 01:33 UTC)
  ├── Loss log   : final_loss=2.179256  steps=100  elapsed=72.1s
  └── Checkpoints: [step-50, step-100]  total=98.39 MB
```

**Tigris storage breakdown:**

| Prefix | Contents | Size |
|---|---|---|
| `lora-adapters/pirate-run-01/` | 7 adapter files | 38.00 MB |
| `lora-checkpoints/pirate-run-01/` | step-50 + step-100 (12 files each) | 98.39 MB |
| `lora-logs/pirate-run-01.json` | Training loss log | < 1 KB |
| `lora-datasets/TeeZee--dolly-15k-pirate-speech/` | train.parquet | 7.26 MB |

**Result:** All run artifacts visible in Tigris with correct metadata. ✅

---

## Script 4: `inference.py`

**Command:**
```
python inference.py --run-name pirate-run-01 --prompt "Explain how the ocean works"
```

**Output:**
```
[1/3] Downloading adapter 'pirate-run-01' from Tigris …
      Done in 1.30s

[2/3] Loading 'unsloth/Llama-3.2-1B-Instruct' + LoRA adapter …
==((====))==  Unsloth 2025.11.1: Fast Llama patching. Transformers: 4.57.2.
   \\   /|    NVIDIA H100 80GB HBM3. Num GPUs = 1. Max memory: 79.189 GB.
      Model ready in 7.46s

[3/3] Running inference …

============================================================
Prompt   : Explain how the ocean works
------------------------------------------------------------
Response :
Th' ocean be th' largest part of th' earth, covering about 71% of th'
earth's surface. It be composed of two major parts: th' continental ocean
and th' polar ocean. Th' continental ocean be th' largest part of th'
earth and covers about 71% of th' earth's surface. It be composed of th'
oceans and th' seas. Th' polar ocean be th' smallest part of th' earth
and covers about 0.03% of th' earth's surface. […]
============================================================

Timings:
  Tigris download : 1.30s
  Model load      : 7.46s
  Generation      : 9.81s  (512 tokens)
```

**Inference timings:**

| Stage | Time |
|---|---|
| Adapter download from Tigris | **1.30s** (38 MB) |
| Base model load + LoRA merge | **7.46s** |
| Token generation (512 tokens) | **9.81s** |

**Result:** Adapter pulled from Tigris cold, base model loaded, pirate-style response generated correctly. ✅

---

## End-to-End Summary

| Step | What happened | Tigris operation | Status |
|---|---|---|---|
| Dataset upload | 15,011 rows → 7.26 MB parquet | `PutObject` | ✅ |
| Training: dataset load | Parquet streamed from Tigris to `/tmp/` | `GetObject` | ✅ |
| Training: checkpoint at step 50 | 12 files (~49 MB) pushed mid-training | `PutObject ×12` | ✅ |
| Training: checkpoint at step 100 | 12 files (~49 MB) pushed mid-training | `PutObject ×12` | ✅ |
| Training: final adapter | 7 files (38 MB) pushed on completion | `PutObject ×7` | ✅ |
| Training: loss log | JSON uploaded on completion | `PutObject` | ✅ |
| List runs | All artifacts listed with metadata | `ListObjectsV2` | ✅ |
| Inference: adapter fetch | 38 MB downloaded in 1.30s | `GetObject ×7` | ✅ |
| Inference: generation | 512 pirate-speech tokens in 9.81s | — | ✅ |

**Total Tigris round-trips:** dataset upload → 2 checkpoint syncs → adapter upload → adapter download. Zero egress fees charged on any of the download operations.
