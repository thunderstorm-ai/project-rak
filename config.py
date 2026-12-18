import os

# Target open-weights LLM (no HuggingFace token needed, fits 4GB VRAM with tight KV headroom)
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

# Hard VRAM ceiling (prevents Windows WDDM from silently cheating via slow System RAM spill)
VRAM_HARD_CAP_FRACTION = 0.90

# Torture-test context ladder (tokens)
CONTEXT_STEPS = [1024, 2048, 4096, 8192, 12288, 16384, 24576, 32768]

# Chunked prefill isolates KV-Cache growth instead of temporary logits spikes
PREFILL_CHUNK_SIZE = 256
GEN_TOKENS_PER_STEP = 24

# Future RAK v0.1 Layer 2 & 3 parameters (locked here for consistency)
OUTLIER_RATIO = 0.03
NVME_STAGING_FILE = os.path.join("results", "rak_staging.bin")

RESULTS_DIR = "results"
BASELINE_CSV = os.path.join(RESULTS_DIR, "baseline_metrics.csv")