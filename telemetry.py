import csv
import os
import psutil
import pynvml
import torch


def get_kv_cache_mb(past_key_values) -> float:
    """Calculates exact KV-Cache VRAM footprint across Transformers v4, v5, and tuple formats."""
    if past_key_values is None:
        return 0.0

    total_bytes = 0

    if hasattr(past_key_values, "get_memory_bytes"):
        return round(past_key_values.get_memory_bytes() / (1024 ** 2), 2)
    
    # Transformers v5 DynamicCache (.layers with .keys / .values)
    if hasattr(past_key_values, "layers"):
        for layer in past_key_values.layers:
            k = getattr(layer, "keys", None)
            v = getattr(layer, "values", None)
            if isinstance(k, torch.Tensor):
                total_bytes += k.numel() * k.element_size()
            if isinstance(v, torch.Tensor):
                total_bytes += v.numel() * v.element_size()
    # Transformers v4 DynamicCache (.key_cache / .value_cache)
    elif hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        for k, v in zip(past_key_values.key_cache, past_key_values.value_cache):
            if isinstance(k, torch.Tensor):
                total_bytes += k.numel() * k.element_size()
            if isinstance(v, torch.Tensor):
                total_bytes += v.numel() * v.element_size()
    # Legacy tuple-of-tuples fallback
    elif isinstance(past_key_values, (tuple, list)):
        for layer in past_key_values:
            if isinstance(layer, (tuple, list)):
                for t in layer:
                    if isinstance(t, torch.Tensor):
                        total_bytes += t.numel() * t.element_size()

    return round(total_bytes / (1024 ** 2), 2)


class HardwareTelemetry:
    def __init__(self, csv_path: str):
        self.csv_path = csv_path
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        pynvml.nvmlInit()
        self.gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(0)

        self.fieldnames = [
            "target_ctx",
            "actual_ctx",
            "status",
            "kv_cache_mb",
            "vram_alloc_mb",
            "vram_peak_mb",
            "nvml_vram_mb",
            "sys_ram_pct",
            "gpu_temp_c",
            "decode_tok_s",
        ]
        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writeheader()

    def snapshot(
        self,
        target_ctx: int,
        actual_ctx: int,
        status: str,
        past_key_values=None,
        decode_tok_s: float = 0.0,
    ) -> dict:
        mem_info = pynvml.nvmlDeviceGetMemoryInfo(self.gpu_handle)
        temp_c = pynvml.nvmlDeviceGetTemperature(self.gpu_handle, pynvml.NVML_TEMPERATURE_GPU)
        sys_ram = psutil.virtual_memory()

        row = {
            "target_ctx": target_ctx,
            "actual_ctx": actual_ctx,
            "status": status,
            "kv_cache_mb": get_kv_cache_mb(past_key_values),
            "vram_alloc_mb": round(torch.cuda.memory_allocated(0) / (1024 ** 2), 2),
            "vram_peak_mb": round(torch.cuda.max_memory_allocated(0) / (1024 ** 2), 2),
            "nvml_vram_mb": round(mem_info.used / (1024 ** 2), 2),
            "sys_ram_pct": sys_ram.percent,
            "gpu_temp_c": temp_c,
            "decode_tok_s": round(decode_tok_s, 2),
        }

        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writerow(row)

        return row

    def close(self):
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass