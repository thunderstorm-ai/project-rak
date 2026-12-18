import gc
import os
import time
import warnings
from typing import Generator
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import config
from delta_engine import RAKCache

warnings.filterwarnings("ignore", category=FutureWarning)


def _sample_next_token(logits_1d: torch.Tensor, temperature: float, top_p: float) -> torch.Tensor:
    """Greedy decoding (temp <= 0) or top-p nucleus sampling, always returning shape (1, 1)."""
    if temperature <= 0.0:
        return logits_1d.argmax(dim=-1).view(1, 1)

    scaled = logits_1d.float() / max(temperature, 1e-5)
    sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
    probs = torch.softmax(sorted_logits, dim=-1)
    cum_probs = torch.cumsum(probs, dim=-1)

    remove_mask = cum_probs > top_p
    remove_mask[..., 1:] = remove_mask[..., :-1].clone()
    remove_mask[..., 0] = False
    sorted_logits[remove_mask] = float("-inf")

    final_probs = torch.softmax(sorted_logits, dim=-1)
    sampled_idx = torch.multinomial(final_probs, num_samples=1)
    return sorted_indices.gather(-1, sampled_idx).view(1, 1)


class RAKEngine:
    """
    Project RAK v0.7 — Reusable Adaptive Synthetic Memory Inference Engine.
    Auto-routes <16k prompts to fast VRAM 4-bit Delta (~15 tok/s) and >=16k prompts
    to Async NVMe Offload (0.7MB VRAM KV) for zero-OOM 32k+ execution on 4GB GPUs.
    """

    def __init__(
        self,
        model_id: str = config.MODEL_ID,
        vram_cap_fraction: float = config.VRAM_HARD_CAP_FRACTION,
        nvme_auto_threshold: int = 16000,
    ):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU not detected. Activate (venv) and verify PyTorch CUDA.")

        self.model_id = model_id
        self.nvme_auto_threshold = nvme_auto_threshold
        self.last_stats: dict = {}

        torch.cuda.set_per_process_memory_fraction(vram_cap_fraction, device=0)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)

        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.float16,
            low_cpu_mem_usage=True,
        )
        self.model.to("cuda:0")
        self.model.eval()
        self.num_layers = self.model.config.num_hidden_layers
        gc.collect()

        self.stop_ids: set[int] = set()
        if isinstance(self.tokenizer.eos_token_id, int):
            self.stop_ids.add(self.tokenizer.eos_token_id)
        elif isinstance(self.tokenizer.eos_token_id, (list, tuple)):
            self.stop_ids.update(self.tokenizer.eos_token_id)
        im_end = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int):
            self.stop_ids.add(im_end)

        self.load_sec = round(time.perf_counter() - t0, 2)

    @torch.no_grad()
    def stream_chat(
        self,
        messages: list[dict],
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 0.9,
        mode: str = "auto",
    ) -> Generator[str, None, None]:
        """
        Streams assistant response chunks token-by-token and populates `self.last_stats`.
        mode: 'auto' (<16k VRAM Delta, >=16k NVMe), 'vram', or 'nvme'.
        """
        prompt_str = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        input_ids = self.tokenizer(prompt_str, return_tensors="pt").input_ids.to("cuda:0")
        prompt_len = input_ids.shape[1]

        if mode == "nvme":
            use_nvme = True
        elif mode == "vram":
            use_nvme = False
        else:
            use_nvme = prompt_len >= self.nvme_auto_threshold

        # Tight, BSOD-safe arena sizing (only allocates what this request actually needs)
        safe_blocks = max(64, ((prompt_len + max_new_tokens) // 64) + 16)
        staging_path = os.path.join(config.RESULTS_DIR, "_rak_v07_live.bin")

        torch.cuda.reset_peak_memory_stats(0)
        rak_cache = RAKCache(
            outlier_ratio=config.OUTLIER_RATIO,
            flush_size=64,
            offload_to_nvme=use_nvme,
            staging_path=staging_path,
            num_layers=self.num_layers,
            max_blocks=safe_blocks,
        )

        generated_ids: list[int] = []
        emitted_text = ""
        t_prefill_start = time.perf_counter()
        next_token = None

        try:
            # 1. Chunked Prefill (isolates KV growth and prevents logits VRAM spikes)
            pos = 0
            while pos < prompt_len:
                step = min(config.PREFILL_CHUNK_SIZE, prompt_len - pos)
                chunk = input_ids[:, pos : pos + step]
                outputs = self.model(input_ids=chunk, past_key_values=rak_cache, use_cache=True)
                if pos + step >= prompt_len:
                    next_token = _sample_next_token(outputs.logits[0, -1, :], temperature, top_p)
                pos += step
                del outputs

            torch.cuda.synchronize()
            prefill_sec = time.perf_counter() - t_prefill_start

            # 2. Streaming Autoregressive Decode
            t_decode_start = time.perf_counter()
            for step_i in range(max_new_tokens):
                tok_id = next_token.item()
                if tok_id in self.stop_ids:
                    break

                generated_ids.append(tok_id)
                full_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
                delta = full_text[len(emitted_text) :]
                if delta and not delta.endswith("\ufffd"):
                    emitted_text = full_text
                    yield delta

                if step_i + 1 >= max_new_tokens:
                    break

                outputs = self.model(input_ids=next_token, past_key_values=rak_cache, use_cache=True)
                next_token = _sample_next_token(outputs.logits[0, -1, :], temperature, top_p)
                del outputs

            # Flush any trailing buffered bytes
            if generated_ids:
                final_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
                if len(final_text) > len(emitted_text):
                    yield final_text[len(emitted_text) :]

            torch.cuda.synchronize()
            decode_sec = time.perf_counter() - t_decode_start
            gen_count = len(generated_ids)

            self.last_stats = {
                "backend": "NVMe_Async_Offload" if use_nvme else "VRAM_4bit_Delta",
                "prompt_tokens": prompt_len,
                "gen_tokens": gen_count,
                "prefill_sec": round(prefill_sec, 2),
                "decode_tok_s": round(gen_count / max(decode_sec, 1e-6), 2),
                "vram_kv_mb": round(rak_cache.get_memory_bytes() / (1024 ** 2), 2),
                "nvme_kv_mb": rak_cache.get_nvme_mb(),
                "peak_vram_mb": round(torch.cuda.max_memory_allocated(0) / (1024 ** 2), 1),
            }
        finally:
            rak_cache.close()
            del input_ids, rak_cache
            torch.cuda.empty_cache()

    def generate(
        self,
        messages: list[dict],
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 0.9,
        mode: str = "auto",
    ) -> str:
        return "".join(self.stream_chat(messages, max_new_tokens, temperature, top_p, mode))


if __name__ == "__main__":
    print(f"[RAK v0.7] Initializing Adaptive Engine ({config.MODEL_ID})...")
    engine = RAKEngine()
    print(f"[RAK v0.7] Model Ready in {engine.load_sec}s on RTX 2050.\n")

    test_msgs = [
        {"role": "system", "content": "You are Project RAK, a sharp, concise AI systems assistant."},
        {
            "role": "user",
            "content": "In 3 concise bullet points, explain why 4-bit KV-cache compression beats raw FP16 on 4GB GPUs.",
        },
    ]

    print("RAK > ", end="", flush=True)
    for chunk in engine.stream_chat(test_msgs, max_new_tokens=160, temperature=0.0, mode="auto"):
        print(chunk, end="", flush=True)
    print("\n")
    print("[TELEMETRY]", engine.last_stats)