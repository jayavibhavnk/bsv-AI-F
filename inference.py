"""
Pull a LoRA adapter from Tigris, load it onto the base model with Unsloth,
and run inference on a prompt.

Usage:
    python inference.py --run-name pirate-run-01 --prompt "Explain gravity"
    python inference.py --run-name pirate-run-01 --prompt "What is a black hole?" --max-new-tokens 300
"""
# unsloth MUST be imported before transformers/peft/trl
import unsloth  # noqa: F401
from unsloth import FastLanguageModel

import argparse
import os
import tempfile
import time

from huggingface_hub import login

import config
import storage


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run-name",       required=True,
                   help="Name of the fine-tune run (must exist in Tigris)")
    p.add_argument("--prompt",         required=True,
                   help="User prompt to send to the model")
    p.add_argument("--base-model",     default=config.BASE_MODEL)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--temperature",    type=float, default=0.7)
    p.add_argument("--keep-adapter",   action="store_true",
                   help="Don't delete the local adapter copy after inference")
    return p.parse_args()


def main():
    args = parse_args()

    login(token=config.HF_TOKEN, add_to_git_credential=False)

    with tempfile.TemporaryDirectory() as tmp:
        # ------------------------------------------------------------------ #
        # 1. Download adapter from Tigris
        # ------------------------------------------------------------------ #
        tigris_prefix    = f"{config.PREFIX_ADAPTERS}/{args.run_name}"
        local_adapter    = os.path.join(tmp, "adapter")

        print(f"[1/3] Downloading adapter '{args.run_name}' from Tigris …")
        t0 = time.time()
        storage.download_prefix(tigris_prefix, local_adapter)
        tigris_download_s = time.time() - t0
        print(f"      Done in {tigris_download_s:.2f}s")

        # ------------------------------------------------------------------ #
        # 2. Load base model + adapter with Unsloth
        # ------------------------------------------------------------------ #
        print(f"[2/3] Loading '{args.base_model}' + LoRA adapter …")
        t0 = time.time()
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name     = local_adapter,   # unsloth detects adapter_config.json
            max_seq_length = config.MAX_SEQ_LENGTH,
            load_in_4bit   = config.LOAD_IN_4BIT,
            token          = config.HF_TOKEN,
        )
        FastLanguageModel.for_inference(model)
        model_load_s = time.time() - t0
        print(f"      Model ready in {model_load_s:.2f}s")

        # ------------------------------------------------------------------ #
        # 3. Run inference
        # ------------------------------------------------------------------ #
        print(f"[3/3] Running inference …\n")
        messages = [{"role": "user", "content": args.prompt}]
        input_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

        t0 = time.time()
        outputs = model.generate(
            **inputs,
            max_new_tokens = args.max_new_tokens,
            temperature    = args.temperature,
            do_sample      = args.temperature > 0,
            use_cache      = True,
        )
        gen_s = time.time() - t0

        # Decode only the newly generated tokens
        new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        response   = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

        print("=" * 60)
        print(f"Prompt   : {args.prompt}")
        print("-" * 60)
        print(f"Response :\n{response}")
        print("=" * 60)
        print(f"\nTimings:")
        print(f"  Tigris download : {tigris_download_s:.2f}s")
        print(f"  Model load      : {model_load_s:.2f}s")
        print(f"  Generation      : {gen_s:.2f}s  ({len(new_tokens)} tokens)")


if __name__ == "__main__":
    main()
