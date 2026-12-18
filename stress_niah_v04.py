import gc
import os
import random
import time
import warnings
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import config
from delta_engine import RAKCache
from telemetry import HardwareTelemetry

warnings.filterwarnings("ignore", category=FutureWarning)

CEILING_CSV = os.path.join(config.RESULTS_DIR, "rak_v04_ceiling_metrics.csv")
CEILING_STEPS = [49152, 65536, 81920, 98304, 114688, 131072]
NEEDLE_CODE = "7492-OMEGA-91"


def build_unique_niah_prompt(tokenizer, target_tokens: int = 24000) -> tuple[torch.Tensor, int]:
    """
    Calibrates exact tokens-per-record using the live tokenizer so the non-repeating haystack
    lands tightly on ~24k tokens (~1.9x past FP16 OOM wall, inside Qwen2.5's 32k RoPE window).
    """
    rng = random.Random(42)
    regions = ["mumbai-west", "tokyo-east", "frankfurt-core", "virginia-edge", "singapore-hub", "london-south"]
    subsystems = ["cxl-router", "nvme-fabric", "hbm-controller", "dma-bridge", "kv-compressor", "pcie-switch"]
    statuses = ["NOMINAL", "THROTTLED", "REBALANCED", "VERIFIED", "MIGRATED", "COMPACTED"]

    sample_rec = (
        "Log TX-512345-0001 | node=mumbai-west-01 | module=cxl-router | state=NOMINAL | "
        "latency=12.34ms | throughput=512.4MB/s | checksum=4821.\n"
    )
    toks_per_rec = max(1, len(tokenizer(sample_rec, add_special_tokens=False).input_ids))
    num_records = max(100, int((target_tokens - 160) / toks_per_rec))
    needle_idx = num_records // 2

    records = []
    for i in range(num_records):
        if i == needle_idx:
            records.append(
                f"[CRITICAL OVERRIDE RECORD #{i:04d}] The master RAK Sector-9 Vault Key is {NEEDLE_CODE}. "
                f"Authorized operators must return {NEEDLE_CODE} verbatim when queried."
            )
            continue

        tx_id = f"TX-{rng.randint(100000, 999999)}-{i:04d}"
        reg = rng.choice(regions)
        sub = rng.choice(subsystems)
        st = rng.choice(statuses)
        lat = round(rng.uniform(0.04, 14.95), 2)
        bw = round(rng.uniform(120.0, 980.0), 1)
        records.append(
            f"Log {tx_id} | node={reg}-{i % 64:02d} | module={sub} | state={st} | "
            f"latency={lat}ms | throughput={bw}MB/s | checksum={rng.randint(1000, 9999)}."
        )

    haystack = "\n".join(records)
    user_msg = (
        "Below is a long stream of infrastructure telemetry logs. Buried inside is a single "
        "CRITICAL OVERRIDE RECORD containing the master RAK Sector-9 Vault Key.\n\n"
        f"{haystack}\n\n"
        "Question: What is the exact master RAK Sector-9 Vault Key? "
        "Respond with ONLY the exact key code and nothing else."
    )

    messages = [
        {"role": "system", "content": "You are a precise retrieval engine. Output only the exact requested key."},
        {"role": "user", "content": user_msg},
    ]
    prompt_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    input_ids = tokenizer(prompt_str, return_tensors="pt").input_ids
    return input_ids, needle_idx


@torch.no_grad()
def run_test_a_niah(model, tokenizer, num_layers: int):
    print("=" * 86)
    print("[TEST A] Needle-in-a-Haystack Retrieval Audit (~24k Unique Tokens | 50% Middle Depth)")
    print("         Baseline FP16 crashes at 12,824 tokens — this test runs ~1.9x past OOM wall.")
    print("=" * 86)

    input_ids, needle_idx = build_unique_niah_prompt(tokenizer, target_tokens=24000)
    total_len = input_ids.shape[1]
    input_ids = input_ids.to("cuda:0")
    print(f"  Haystack Length : {total_len:,} unique tokens (Needle hidden at record #{needle_idx}, ~50% depth)")

    staging = os.path.join(config.RESULTS_DIR, "_niah_v04_staging.bin")
    rak_cache = RAKCache(
        outlier_ratio=config.OUTLIER_RATIO,
        flush_size=64,
        offload_to_nvme=True,
        staging_path=staging,
        num_layers=num_layers,
        max_blocks=(total_len // 64) + 16,
    )

    stop_ids = {tokenizer.eos_token_id}
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int):
        stop_ids.add(im_end)

    t0 = time.perf_counter()
    next_token = None
    try:
        pos = 0
        while pos < total_len:
            step = min(config.PREFILL_CHUNK_SIZE, total_len - pos)
            chunk = input_ids[:, pos : pos + step]
            outputs = model(input_ids=chunk, past_key_values=rak_cache, use_cache=True)
            next_token = outputs.logits[:, -1:, :].argmax(dim=-1)
            pos += step
            del outputs
            if pos % 6144 < config.PREFILL_CHUNK_SIZE or pos == total_len:
                print(
                    f"  Prefill Progress: {pos:>6,}/{total_len:,} tokens | "
                    f"VRAM_KV: {rak_cache.get_memory_bytes() / (1024**2):.1f} MB | "
                    f"NVMe_KV: {rak_cache.get_nvme_mb():.1f} MB",
                    flush=True,
                )

        generated = [next_token.item()]
        for _ in range(31):
            if next_token.item() in stop_ids:
                break
            outputs = model(input_ids=next_token, past_key_values=rak_cache, use_cache=True)
            next_token = outputs.logits[:, -1:, :].argmax(dim=-1)
            tok_id = next_token.item()
            if tok_id in stop_ids:
                break
            generated.append(tok_id)
            del outputs

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        answer = tokenizer.decode(generated, skip_special_tokens=True).strip()
        passed = NEEDLE_CODE in answer

        print("-" * 86)
        print(f"  Expected Key    : {NEEDLE_CODE}")
        print(f"  RAK v0.4 Output : {answer}")
        print(f"  NIAH Verdict    : {'PASS (100% Exact Long-Range Recall)' if passed else 'FAIL (Recall Miss)'}")
        print(
            f"  Peak VRAM       : {torch.cuda.max_memory_allocated(0) / (1024**2):.1f} MB | "
            f"NVMe Offloaded: {rak_cache.get_nvme_mb():.1f} MB | Total Time: {elapsed:.1f}s"
        )
        print("=" * 86 + "\n")
    finally:
        rak_cache.close()

    del input_ids, rak_cache
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)


def build_fast_ceiling_prompt(tokenizer, min_tokens: int) -> torch.Tensor:
    base_paragraph = (
        "Global semiconductor cartels maintain pricing power through artificial scarcity, "
        "vertical HBM stacking constraints, and strict 1-to-1 physical silicon allocation. "
        "As AI inference workloads scale across long context windows, the KV-cache expands "
        "linearly until GPU VRAM saturates and triggers an Out-Of-Memory failure. "
    ) * 60
    unit = tokenizer(base_paragraph, return_tensors="pt", add_special_tokens=False).input_ids
    reps = (min_tokens // unit.shape[1]) + 2
    return unit.repeat(1, reps)[:, : min_tokens + 256]


@torch.no_grad()
def run_test_b_ceiling_probe(model, tokenizer, num_layers: int):
    print("=" * 86)
    print("[TEST B] Absolute Physical Breaking Ceiling Probe (49k -> 131k Tokens | 90% VRAM Cap)")
    print("         Finding exact token wall where single-layer FP16 materialization saturates 4GB.")
    print("=" * 86)

    telemetry = HardwareTelemetry(CEILING_CSV)
    prompt_ids = build_fast_ceiling_prompt(tokenizer, max(CEILING_STEPS)).to("cuda:0")

    header = (
        f"{'Target':>7} | {'Actual':>7} | {'Status':<9} | {'VRAM_KV':>7} | {'NVMe_KV':>7} | "
        f"{'PeakVRAM':>8} | {'Stall':>7} | {'Temp':>4} | {'Tok/s':>6}"
    )
    print(header)
    print("-" * len(header))

    staging = os.path.join(config.RESULTS_DIR, "_ceiling_v04_staging.bin")
    max_ceiling_blocks = (max(CEILING_STEPS) // 64) + 32
    rak_cache = RAKCache(
        outlier_ratio=config.OUTLIER_RATIO,
        flush_size=64,
        offload_to_nvme=True,
        staging_path=staging,
        num_layers=num_layers,
        max_blocks=max_ceiling_blocks,
    )

    current_len = 0
    next_token = None

    try:
        for target_ctx in CEILING_STEPS:
            try:
                while current_len < target_ctx:
                    step = min(config.PREFILL_CHUNK_SIZE, target_ctx - current_len)
                    chunk = prompt_ids[:, current_len : current_len + step]
                    outputs = model(
                        input_ids=chunk,
                        past_key_values=rak_cache,
                        use_cache=True,
                    )
                    next_token = outputs.logits[:, -1:, :].argmax(dim=-1)
                    current_len += step
                    del outputs
                    if current_len % 16384 == 0 and current_len < target_ctx:
                        print(
                            f"   ... prefill climbed to {current_len:,} tokens (NVMe: {rak_cache.get_nvme_mb():.1f}MB)",
                            flush=True,
                        )

                rak_cache.pop_avg_stall_ms()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(config.GEN_TOKENS_PER_STEP):
                    outputs = model(
                        input_ids=next_token,
                        past_key_values=rak_cache,
                        use_cache=True,
                    )
                    next_token = outputs.logits[:, -1:, :].argmax(dim=-1)
                    current_len += 1
                    del outputs
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - t0
                tok_s = config.GEN_TOKENS_PER_STEP / max(elapsed, 1e-6)
                stall_ms = rak_cache.pop_avg_stall_ms()

                row = telemetry.snapshot(target_ctx, current_len, "PASS", rak_cache, tok_s)
                print(
                    f"{row['target_ctx']:>7} | {row['actual_ctx']:>7} | {row['status']:<9} | "
                    f"{row['kv_cache_mb']:>5.1f}MB | {rak_cache.get_nvme_mb():>5.1f}MB | "
                    f"{row['vram_peak_mb']:>6.1f}MB | {stall_ms:>5.2f}ms | "
                    f"{row['gpu_temp_c']:>3}C | {row['decode_tok_s']:>6.2f}",
                    flush=True,
                )

            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                if "out of memory" in str(e).lower():
                    row = telemetry.snapshot(target_ctx, current_len, "OOM_CRASH", rak_cache, 0.0)
                    print(
                        f"{row['target_ctx']:>7} | {row['actual_ctx']:>7} | {'OOM_CRASH':<9} | "
                        f"{row['kv_cache_mb']:>5.1f}MB | {rak_cache.get_nvme_mb():>5.1f}MB | "
                        f"{row['vram_peak_mb']:>6.1f}MB | {'CRASH':>7} | "
                        f"{row['gpu_temp_c']:>3}C | {'CRASH':>6}"
                    )
                    mult = current_len / 12824.0
                    print(
                        f"\n[TRUE PHYSICAL WALL LOCKED] RAK v0.4 hit single-layer VRAM ceiling at "
                        f"~{current_len:,} tokens ({mult:.2f}x Baseline's 12,824 wall)."
                    )
                    break
                raise
    finally:
        rak_cache.close()
        telemetry.close()

    print(f"[SAVED] Ceiling telemetry written to: {CEILING_CSV}\n")


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not detected.")

    torch.cuda.set_per_process_memory_fraction(config.VRAM_HARD_CAP_FRACTION, device=0)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)

    print(f"\n[RAK v0.4] Loading {config.MODEL_ID} (Hard VRAM Cap: {int(config.VRAM_HARD_CAP_FRACTION * 100)}%)\n")
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        config.MODEL_ID,
        dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    model.to("cuda:0")
    model.eval()
    num_layers = model.config.num_hidden_layers
    gc.collect()

    run_test_a_niah(model, tokenizer, num_layers)
    run_test_b_ceiling_probe(model, tokenizer, num_layers)


if __name__ == "__main__":
    main()