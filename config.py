import os
from dotenv import load_dotenv

load_dotenv()

# --- Tigris ---
TIGRIS_ACCESS_KEY  = os.environ["TIGRIS_ACCESS_KEY"]
TIGRIS_SECRET_KEY  = os.environ["TIGRIS_SECRET_KEY"]
TIGRIS_BUCKET_NAME = os.environ["TIGRIS_BUCKET_NAME"]
TIGRIS_ENDPOINT    = "https://t3.storage.dev"

# --- HuggingFace ---
HF_TOKEN = os.environ["HF_TOKEN"]

# --- Model ---
BASE_MODEL     = "unsloth/Llama-3.2-1B-Instruct"
MAX_SEQ_LENGTH = 2048
LOAD_IN_4BIT   = True

# --- LoRA ---
LORA_RANK           = 8
LORA_ALPHA          = 16
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]
LORA_DROPOUT        = 0

# --- Training ---
NUM_EPOCHS        = 3
BATCH_SIZE        = 4
GRAD_ACCUM_STEPS  = 4
LEARNING_RATE     = 2e-4
WARMUP_STEPS      = 20
CHECKPOINT_STEPS  = 50
MAX_STEPS         = -1   # -1 = run full epochs; set a positive int to cap for quick tests

# --- Bucket prefixes (no leading slash) ---
PREFIX_DATASETS    = "lora-datasets"
PREFIX_CHECKPOINTS = "lora-checkpoints"
PREFIX_ADAPTERS    = "lora-adapters"
PREFIX_LOGS        = "lora-logs"
