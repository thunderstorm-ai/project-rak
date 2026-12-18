import gc
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import config
from telemetry import HardwareTelemetry


def build_synthetic_prompt(tokenizer, min_tokens: int) -> torch.Tensor:
    base_paragraph = (
        "Global semiconductor cartels maintain pricing power through artificial scarcity, "
        "vertical HBM stacking constraints, and strict 1-to-1 physical silicon allocation. "
        "As AI inference workloads scale across long context windows, the KV-cache expands "
        "linearly until GPU VRAM saturates and triggers an Out-Of-Memory failure. "
    )
    repeated_text = base_paragraph * ((min_tokens // 40) + 20)
    ids = tokenizer(repeated_text, return_tensors="pt", add_special_tokens=False).input_ids
    return ids[:, : min_tokens + 256]


def run_baseline():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not detected. Activate venv and verify PyTorch CUDA install.")

    # Enforce strict GPU VRAM boundary so Windows doesn't silently hide OOM in System RAM
    torch.cuda.set_per_process_memory_fraction(config.VRAM_HARD_CAP_FRACTION, device=0)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)

    telemetry = HardwareTelemetry(config.BASELINE_CSV)
    print(f"\n[RAK v0.1] Loading Enemy Baseline: {config.MODEL_ID}")
    print(f"[RAK v0.1] Hard VRAM Cap: {int(config.VRAM_HARD_CAP_FRACTION * 100)}% of RTX 2050\n")

    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        config.MODEL_ID,
        dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    model.to("cuda:0")
    model.eval()
    gc.collect()

    prompt_ids = build_synthetic_prompt(tokenizer, max(config.CONTEXT_STEPS)).to("cuda:0")

    header = (
        f"{'Target':>8} | {'Actual':>8} | {'Status':<10} | {'KV (MB)':>8} | "
        f"{'PeakVRAM':>9} | {'Temp':>5} | {'RAM%':>5} | {'Tok/s':>7}"
    )
    print(header)
    print("-" * len(header))

    past_key_values = None
    current_len = 0
    next_token = None

    with torch.no_grad():
        for target_ctx in config.CONTEXT_STEPS:
            try:
                # 1. Incremental chunked prefill up to target context
                while current_len < target_ctx:
                    step = min(config.PREFILL_CHUNK_SIZE, target_ctx - current_len)
                    chunk = prompt_ids[:, current_len : current_len + step]
                    outputs = model(
                        input_ids=chunk,
                        past_key_values=past_key_values,
                        use_cache=True,
                    )
                    past_key_values = outputs.past_key_values
                    next_token = outputs.logits[:, -1:, :].argmax(dim=-1)
                    current_len += step
                    del outputs

                # 2. Measure true token decode throughput at this context length
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(config.GEN_TOKENS_PER_STEP):
                    outputs = model(
                        input_ids=next_token,
                        past_key_values=past_key_values,
                        use_cache=True,
                    )
                    past_key_values = outputs.past_key_values
                    next_token = outputs.logits[:, -1:, :].argmax(dim=-1)
                    current_len += 1
                    del outputs
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - t0
                tok_s = config.GEN_TOKENS_PER_STEP / max(elapsed, 1e-6)

                row = telemetry.snapshot(target_ctx, current_len, "PASS", past_key_values, tok_s)
                print(
                    f"{row['target_ctx']:>8} | {row['actual_ctx']:>8} | {row['status']:<10} | "
                    f"{row['kv_cache_mb']:>8.1f} | {row['vram_peak_mb']:>7.1f}MB | "
                    f"{row['gpu_temp_c']:>4}C | {row['sys_ram_pct']:>4.0f}% | {row['decode_tok_s']:>7.2f}"
                )

            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                if "out of memory" in str(e).lower():
                    row = telemetry.snapshot(target_ctx, current_len, "OOM_CRASH", past_key_values, 0.0)
                    print(
                        f"{row['target_ctx']:>8} | {row['actual_ctx']:>8} | {'OOM_CRASH':<10} | "
                        f"{row['kv_cache_mb']:>8.1f} | {row['vram_peak_mb']:>7.1f}MB | "
                        f"{row['gpu_temp_c']:>4}C | {row['sys_ram_pct']:>4.0f}% | {'CRASH':>7}"
                    )
                    print(f"\n[LOCKED] Enemy Baseline wall hit at ~{current_len} tokens (Target: {target_ctx}).")
                    print(f"[SAVED] Telemetry CSV written to: {config.BASELINE_CSV}\n")
                    break
                raise

    telemetry.close()


if __name__ == "__main__":
    run_baseline()