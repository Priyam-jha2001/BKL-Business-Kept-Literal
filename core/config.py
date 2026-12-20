from pathlib import Path

RAW_DIR = Path("data/raw/mailex_gdrive/data")
DATA_DIR = Path("data")
CHECKPOINT_DIR = Path("checkpoints")
SEED = 0
TEST_SHA256 = "73778bbf0d0d507bd80371699d7339b9d6131a466669bb90dbda2906b58e2ec7"
BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
SUMMARY_MODEL = "Qwen/Qwen2.5-7B-Instruct"

MAX_LENGTH = 1024
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LEARNING_RATE = 2e-4
EPOCHS = 3
BATCH_SIZE = 2
GRAD_ACCUM = 8
HOSTED_MODEL = "gemini-3.5-flash-lite"
MAX_NEW_TOKENS = 400
RESULTS_DIR = Path("results")
ADAPTER_DIR = Path("adapter")
