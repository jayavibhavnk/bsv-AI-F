"""
LoRA fine-tune using Unsloth + SFTTrainer.
Dataset is pulled from Tigris, checkpoints are pushed to Tigris after every
CHECKPOINT_STEPS steps, and the final adapter + loss log are uploaded on completion.

Usage:
    python finetune.py --run-name pirate-run-01
    python finetune.py --run-name pirate-run-01 --dataset-name TeeZee--dolly-15k-pirate-speech --base-model unsloth/Llama-3.2-1B-Instruct
"""
# unsloth MUST be imported before transformers/peft/trl
import unsloth  # noqa: F401
from unsloth import FastLanguageModel

import argparse
import json
import os
import tempfile
import time

import torch
from datasets import load_dataset
from huggingface_hub import login
from transformers import TrainerCallback, TrainerControl, TrainerState
from trl import SFTTrainer, SFTConfig

import config
import storage


# ---------------------------------------------------------------------------
# Tigris checkpoint callback
# ---------------------------------------------------------------------------

class TigrisCheckpointCallback(TrainerCallback):
    """After each local checkpoint save, mirror it to Tigris."""

    def __init__(self, run_name: str, local_output_dir: str):
        self.run_name         = run_name
        self.local_output_dir = local_output_dir
        self.loss_log: list[dict] = []

    def on_log(self, args, state: TrainerState, control: TrainerControl, logs=None, **kwargs):
        if logs and "loss" in logs:
            self.loss_log.append({
                "step":  state.global_step,
                "epoch": round(state.epoch, 4) if state.epoch else None,
                "loss":  round(logs["loss"], 6),
                "lr":    logs.get("learning_rate"),
            })

    def on_save(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        step           = state.global_step
        ckpt_local_dir = os.path.join(self.local_output_dir, f"checkpoint-{step}")
        tigris_prefix  = f"{config.PREFIX_CHECKPOINTS}/{self.run_name}/step-{step}"

        if not os.path.isdir(ckpt_local_dir):
            return

        print(f"\n[Tigris] Uploading checkpoint step-{step} → '{tigris_prefix}/' …", flush=True)
        t0    = time.time()
        count = storage.upload_directory(ckpt_local_dir, tigris_prefix)
        print(f"[Tigris] checkpoint-{step}: {count} files in {time.time()-t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# Dataset formatting
# ---------------------------------------------------------------------------

def build_text_column(sample: dict, tokenizer) -> dict:
    """
    Format a dolly-style row (instruction / context / response) into a
    single 'text' field using the model's chat template.
    """
    user_content = sample["instruction"]
    if sample.get("context", "").strip():
        user_content += f"\n\nContext:\n{sample['context'].strip()}"

    messages = [
        {"role": "user",      "content": user_content},
        {"role": "assistant", "content": sample["response"]},
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    return {"text": text}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run-name",    required=True,
                   help="Unique name for this training run (used as Tigris key)")
    p.add_argument("--dataset-name", default="TeeZee--dolly-15k-pirate-speech",
                   help="Short name used in Tigris (slash replaced with --)")
    p.add_argument("--base-model",  default=config.BASE_MODEL)
    p.add_argument("--split",       default="train")
    p.add_argument("--max-steps",   type=int, default=config.MAX_STEPS,
                   help="Override MAX_STEPS from config (-1 = full epochs)")
    return p.parse_args()


def main():
    args = parse_args()

    login(token=config.HF_TOKEN, add_to_git_credential=False)

    with tempfile.TemporaryDirectory() as tmp:
        # ------------------------------------------------------------------ #
        # 1. Pull dataset from Tigris
        # ------------------------------------------------------------------ #
        tigris_dataset_prefix = f"{config.PREFIX_DATASETS}/{args.dataset_name}"
        local_dataset_dir     = os.path.join(tmp, "dataset")
        print(f"[1/6] Downloading dataset from Tigris '{tigris_dataset_prefix}/' …")
        storage.download_prefix(tigris_dataset_prefix, local_dataset_dir)

        parquet_file = os.path.join(local_dataset_dir, f"{args.split}.parquet")
        if not os.path.exists(parquet_file):
            raise FileNotFoundError(f"Expected parquet at {parquet_file}")

        ds = load_dataset("parquet", data_files=parquet_file, split="train")
        print(f"      Loaded {len(ds)} samples from Tigris.")

        # ------------------------------------------------------------------ #
        # 2. Load base model with Unsloth
        # ------------------------------------------------------------------ #
        print(f"[2/6] Loading base model '{args.base_model}' with Unsloth …")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name     = args.base_model,
            max_seq_length = config.MAX_SEQ_LENGTH,
            load_in_4bit   = config.LOAD_IN_4BIT,
            token          = config.HF_TOKEN,
        )

        # ------------------------------------------------------------------ #
        # 3. Attach LoRA adapter
        # ------------------------------------------------------------------ #
        print("[3/6] Attaching LoRA adapter …")
        model = FastLanguageModel.get_peft_model(
            model,
            r              = config.LORA_RANK,
            target_modules = config.LORA_TARGET_MODULES,
            lora_alpha     = config.LORA_ALPHA,
            lora_dropout   = config.LORA_DROPOUT,
            bias           = "none",
            use_gradient_checkpointing = "unsloth",
            random_state   = 42,
        )

        # ------------------------------------------------------------------ #
        # 4. Format dataset
        # ------------------------------------------------------------------ #
        print("[4/6] Formatting dataset with chat template …")
        ds = ds.map(lambda s: build_text_column(s, tokenizer), remove_columns=ds.column_names)
        print(f"      Example:\n{ds[0]['text'][:300]}\n…")

        # ------------------------------------------------------------------ #
        # 5. Train
        # ------------------------------------------------------------------ #
        local_output_dir = os.path.join(tmp, "output")
        os.makedirs(local_output_dir)

        tigris_callback = TigrisCheckpointCallback(args.run_name, local_output_dir)

        training_args = SFTConfig(
            output_dir              = local_output_dir,
            num_train_epochs        = config.NUM_EPOCHS,
            max_steps               = args.max_steps,
            per_device_train_batch_size = config.BATCH_SIZE,
            gradient_accumulation_steps = config.GRAD_ACCUM_STEPS,
            learning_rate           = config.LEARNING_RATE,
            warmup_steps            = config.WARMUP_STEPS,
            save_steps              = config.CHECKPOINT_STEPS,
            logging_steps           = 10,
            fp16                    = not torch.cuda.is_bf16_supported(),
            bf16                    = torch.cuda.is_bf16_supported(),
            optim                   = "adamw_8bit",
            weight_decay            = 0.01,
            lr_scheduler_type       = "linear",
            seed                    = 42,
            report_to               = "none",
            max_seq_length          = config.MAX_SEQ_LENGTH,
            dataset_text_field      = "text",
            packing                 = False,   # packing causes shape mismatch in unsloth fused loss
        )

        trainer = SFTTrainer(
            model         = model,
            tokenizer     = tokenizer,
            train_dataset = ds,
            args          = training_args,
            callbacks     = [tigris_callback],
        )

        print(f"[5/6] Training … (run_name='{args.run_name}')")
        t_start      = time.time()
        train_result = trainer.train()
        elapsed      = time.time() - t_start
        print(f"      Training complete in {elapsed:.0f}s | "
              f"final loss: {train_result.training_loss:.4f}")

        # ------------------------------------------------------------------ #
        # 6. Upload final adapter + loss log to Tigris
        # ------------------------------------------------------------------ #
        print("[6/6] Saving final adapter locally …")
        adapter_local = os.path.join(tmp, "adapter")
        model.save_pretrained(adapter_local)
        tokenizer.save_pretrained(adapter_local)

        tigris_adapter_prefix = f"{config.PREFIX_ADAPTERS}/{args.run_name}"
        print(f"      Uploading adapter → '{tigris_adapter_prefix}/' …")
        t0    = time.time()
        count = storage.upload_directory(adapter_local, tigris_adapter_prefix)
        print(f"      {count} files uploaded in {time.time()-t0:.1f}s")

        # Loss log
        loss_log = {
            "run_name":      args.run_name,
            "base_model":    args.base_model,
            "dataset":       args.dataset_name,
            "elapsed_s":     round(elapsed, 1),
            "final_loss":    round(train_result.training_loss, 6),
            "steps":         train_result.global_step,
            "loss_history":  tigris_callback.loss_log,
        }
        log_key  = f"{config.PREFIX_LOGS}/{args.run_name}.json"
        log_path = os.path.join(tmp, f"{args.run_name}.json")
        with open(log_path, "w") as f:
            json.dump(loss_log, f, indent=2)
        storage.upload_file(log_path, log_key)
        print(f"      Loss log uploaded → '{log_key}'")

    print(f"\nRun '{args.run_name}' complete.")
    print(f"  Adapter : {config.PREFIX_ADAPTERS}/{args.run_name}/")
    print(f"  Log     : {config.PREFIX_LOGS}/{args.run_name}.json")


if __name__ == "__main__":
    main()
