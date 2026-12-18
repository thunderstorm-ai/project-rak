import hashlib
import lz4.frame
import torch
from transformers.cache_utils import DynamicCache

from prefetcher import NVMeAsyncPrefetcher


class ZoneBLosslessVault:
    """Zone B: Zero-error lossless LZ4 storage for critical state & control metadata."""

    def __init__(self):
        self._store: dict[str, bytes] = {}
        self._hashes: dict[str, str] = {}
        self.raw_bytes_total = 0

    def put(self, key: str, payload: bytes) -> None:
        self.raw_bytes_total += len(payload)
        self._hashes[key] = hashlib.sha256(payload).hexdigest()
        self._store[key] = lz4.frame.compress(payload)

    def get(self, key: str) -> bytes:
        data = lz4.frame.decompress(self._store[key])
        if hashlib.sha256(data).hexdigest() != self._hashes[key]:
            raise RuntimeError(f"Zone B integrity breach detected on key: {key}")
        return data

    def compressed_bytes(self) -> int:
        return sum(len(v) for v in self._store.values())


def compress_k_channel_4bit(k: torch.Tensor, block_size: int = 64) -> dict[str, torch.Tensor]:
    """Key (K) Per-Channel 4-bit Compression across fixed 64-token blocks."""
    b, h, s, d = k.shape
    if s % block_size != 0 or d % 2 != 0:
        raise ValueError(f"Invalid K block shape {k.shape} for block_size={block_size}")

    n_blocks = s // block_size
    k_blk = k.float().unflatten(2, (n_blocks, block_size))

    k_min = k_blk.amin(dim=3, keepdim=True)
    k_max = k_blk.amax(dim=3, keepdim=True)
    scale = ((k_max - k_min) / 15.0).clamp(min=1e-6)

    q = torch.round((k_blk - k_min) / scale).clamp_(0, 15).to(torch.uint8)
    packed = (q[..., 0::2] << 4) | q[..., 1::2]

    return {
        "packed": packed.contiguous(),
        "scale": scale.to(torch.float16).contiguous(),
        "x_min": k_min.to(torch.float16).contiguous(),
    }


def decompress_k_into_buffer(vault: dict[str, torch.Tensor], out_slice: torch.Tensor) -> None:
    """Zero-copy view decompression for per-channel packed Keys."""
    packed = vault["packed"]
    n_blocks, block_size = packed.shape[2], packed.shape[3]
    out_blk = out_slice.unflatten(2, (n_blocks, block_size))
    out_blk[..., 0::2] = ((packed >> 4) & 0x0F).to(out_slice.dtype)
    out_blk[..., 1::2] = (packed & 0x0F).to(out_slice.dtype)
    out_blk.mul_(vault["scale"]).add_(vault["x_min"])


def compress_v_group_delta(
    v: torch.Tensor, block_size: int = 64, group_size: int = 32, outlier_k: int = 1
) -> dict[str, torch.Tensor]:
    """Value (V) Block-Aligned Group-Wise 4-bit Predictive Delta Compression."""
    b, h, s, d = v.shape
    if s % block_size != 0 or d % group_size != 0 or group_size % 2 != 0:
        raise ValueError(f"Invalid V shape {v.shape} for block={block_size}, group={group_size}")

    n_blocks = s // block_size
    n_groups = d // group_size
    v_g = v.float().unflatten(2, (n_blocks, block_size)).unflatten(-1, (n_groups, group_size))

    center = v_g.mean(dim=-1, keepdim=True)
    dev = (v_g - center).abs()
    _, idx_i64 = torch.topk(dev, k=outlier_k, dim=-1, sorted=False)
    out_vals = torch.gather(v_g, dim=-1, index=idx_i64)

    v_clean = v_g.clone()
    v_clean.scatter_(-1, idx_i64, center.expand_as(out_vals))

    v_min = v_clean.amin(dim=-1, keepdim=True)
    v_max = v_clean.amax(dim=-1, keepdim=True)
    scale = ((v_max - v_min) / 15.0).clamp(min=1e-6)

    q = torch.round((v_clean - v_min) / scale).clamp_(0, 15).to(torch.uint8)
    packed = (q[..., 0::2] << 4) | q[..., 1::2]

    return {
        "packed": packed.contiguous(),
        "scale": scale.to(torch.float16).contiguous(),
        "x_min": v_min.to(torch.float16).contiguous(),
        "out_idx": idx_i64.to(torch.uint8).contiguous(),
        "out_val": out_vals.to(torch.float16).contiguous(),
    }


def decompress_v_into_buffer(vault: dict[str, torch.Tensor], out_slice: torch.Tensor) -> None:
    """Zero-copy view decompression + sparse FP16 delta injection for Values."""
    packed = vault["packed"]
    n_blocks, block_size, n_groups = packed.shape[2], packed.shape[3], packed.shape[4]
    group_size = packed.shape[5] * 2
    out_g = out_slice.unflatten(2, (n_blocks, block_size)).unflatten(-1, (n_groups, group_size))
    out_g[..., 0::2] = ((packed >> 4) & 0x0F).to(out_slice.dtype)
    out_g[..., 1::2] = (packed & 0x0F).to(out_slice.dtype)
    out_g.mul_(vault["scale"]).add_(vault["x_min"])
    out_g.scatter_(-1, vault["out_idx"].to(torch.int64), vault["out_val"])


class RAKLayerVault:
    """Single-layer vault supporting VRAM-only (Layer 1&2) and NVMe Async Offload (Layer 3)."""

    is_sliding = False

    def __init__(
        self,
        layer_idx: int,
        num_layers: int = 28,
        block_size: int = 64,
        sink_tokens: int = 16,
        v_group_size: int = 32,
        v_outlier_k: int = 1,
        bypass: bool = False,
        prefetcher: NVMeAsyncPrefetcher | None = None,
    ):
        self.layer_idx = layer_idx
        self.num_layers = num_layers
        self.block_size = block_size
        self.sink_tokens = sink_tokens
        self.v_group_size = v_group_size
        self.v_outlier_k = v_outlier_k
        self.bypass = bypass
        self.prefetcher = prefetcher

        self.k_sink: torch.Tensor | None = None
        self.v_sink: torch.Tensor | None = None
        self.k_vault: dict[str, torch.Tensor] | None = None
        self.v_vault: dict[str, torch.Tensor] | None = None
        self.k_hot: torch.Tensor | None = None
        self.v_hot: torch.Tensor | None = None

        self.seq_len = 0
        self.dtype = torch.float16
        self.device = torch.device("cuda:0")
        self.keys = None
        self.values = None

    @property
    def is_initialized(self) -> bool:
        return self.seq_len > 0

    def get_seq_length(self) -> int:
        return self.seq_len

    def get_max_cache_shape(self):
        return None

    def get_mask_sizes(self, cache_position):
        q_len = cache_position if isinstance(cache_position, int) else cache_position.shape[0]
        return self.seq_len + q_len, 0

    def _append_vault(
        self,
        existing: dict[str, torch.Tensor] | None,
        new_block: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        if existing is None:
            return new_block
        return {k: torch.cat((existing[k], new_block[k]), dim=2) for k in existing}

    def _materialize_segments(
        self,
        existing_k: dict[str, torch.Tensor] | None,
        existing_v: dict[str, torch.Tensor] | None,
        new_k: dict[str, torch.Tensor] | None = None,
        new_v: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        s_sink = 0 if self.k_sink is None else self.k_sink.shape[2]
        s_old = 0 if existing_k is None else (existing_k["packed"].shape[2] * self.block_size)
        s_new = 0 if new_k is None else (new_k["packed"].shape[2] * self.block_size)
        s_h = 0 if self.k_hot is None else self.k_hot.shape[2]

        if s_old == 0 and s_new == 0:
            if s_h == 0:
                return self.k_sink, self.v_sink
            return (
                torch.cat((self.k_sink, self.k_hot), dim=2),
                torch.cat((self.v_sink, self.v_hot), dim=2),
            )

        b, h, _, d = self.k_sink.shape
        total_s = s_sink + s_old + s_new + s_h
        out_k = torch.empty((b, h, total_s, d), dtype=self.dtype, device=self.device)
        out_v = torch.empty((b, h, total_s, d), dtype=self.dtype, device=self.device)

        cursor = 0
        if s_sink > 0:
            out_k[:, :, :s_sink, :] = self.k_sink
            out_v[:, :, :s_sink, :] = self.v_sink
            cursor += s_sink
        if s_old > 0:
            decompress_k_into_buffer(existing_k, out_k[:, :, cursor : cursor + s_old, :])
            decompress_v_into_buffer(existing_v, out_v[:, :, cursor : cursor + s_old, :])
            cursor += s_old
        if s_new > 0:
            decompress_k_into_buffer(new_k, out_k[:, :, cursor : cursor + s_new, :])
            decompress_v_into_buffer(new_v, out_v[:, :, cursor : cursor + s_new, :])
            cursor += s_new
        if s_h > 0:
            out_k[:, :, cursor:, :] = self.k_hot
            out_v[:, :, cursor:, :] = self.v_hot

        return out_k, out_v

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, cache_kwargs=None, **extra_kwargs):
        self.dtype = key_states.dtype
        self.device = key_states.device
        new_tokens = key_states.shape[2]

        if self.bypass:
            if self.k_hot is None:
                self.k_hot, self.v_hot = key_states, value_states
            else:
                self.k_hot = torch.cat((self.k_hot, key_states), dim=2)
                self.v_hot = torch.cat((self.v_hot, value_states), dim=2)
            self.seq_len += new_tokens
            return self.k_hot, self.v_hot

        # Layer 3 Intent Trigger: immediately prefetch Layer N+1 while Layer N runs
        if self.prefetcher is not None:
            next_layer = (self.layer_idx + 1) % self.num_layers
            self.prefetcher.prefetch_async(next_layer)

        # 1. Lock first `sink_tokens` in pure FP16
        cur_sink = 0 if self.k_sink is None else self.k_sink.shape[2]
        if cur_sink < self.sink_tokens:
            take = min(self.sink_tokens - cur_sink, key_states.shape[2])
            k_part, v_part = key_states[:, :, :take, :], value_states[:, :, :take, :]
            if self.k_sink is None:
                self.k_sink, self.v_sink = k_part.contiguous(), v_part.contiguous()
            else:
                self.k_sink = torch.cat((self.k_sink, k_part), dim=2)
                self.v_sink = torch.cat((self.v_sink, v_part), dim=2)
            key_states = key_states[:, :, take:, :]
            value_states = value_states[:, :, take:, :]

        # 2. Buffer tail tokens & compress full 64-token blocks
        new_k_blk, new_v_blk = None, None
        if key_states.shape[2] > 0:
            if self.k_hot is None:
                self.k_hot, self.v_hot = key_states, value_states
            else:
                self.k_hot = torch.cat((self.k_hot, key_states), dim=2)
                self.v_hot = torch.cat((self.v_hot, value_states), dim=2)

            if self.k_hot.shape[2] >= self.block_size:
                flush_len = (self.k_hot.shape[2] // self.block_size) * self.block_size
                k_flush = self.k_hot[:, :, :flush_len, :]
                v_flush = self.v_hot[:, :, :flush_len, :]

                new_k_blk = compress_k_channel_4bit(k_flush, self.block_size)
                new_v_blk = compress_v_group_delta(
                    v_flush, self.block_size, self.v_group_size, self.v_outlier_k
                )

                if flush_len == self.k_hot.shape[2]:
                    self.k_hot, self.v_hot = None, None
                else:
                    self.k_hot = self.k_hot[:, :, flush_len:, :].contiguous()
                    self.v_hot = self.v_hot[:, :, flush_len:, :].contiguous()

        self.seq_len += new_tokens

        # 3a. NVMe Async Offload Path (Layer 3)
        if self.prefetcher is not None:
            existing_k, existing_v = self.prefetcher.get_layer(self.layer_idx)
            if new_k_blk is not None:
                self.prefetcher.append_blocks(self.layer_idx, new_k_blk, new_v_blk)
            out_k, out_v = self._materialize_segments(existing_k, existing_v, new_k_blk, new_v_blk)
            self.prefetcher.release_layer(self.layer_idx)
            return out_k, out_v

        # 3b. Pure VRAM Path (Layer 1 & 2)
        if new_k_blk is not None:
            self.k_vault = self._append_vault(self.k_vault, new_k_blk)
            self.v_vault = self._append_vault(self.v_vault, new_v_blk)
        return self._materialize_segments(self.k_vault, self.v_vault)

    def get_memory_bytes(self) -> int:
        total = 0
        for vault in (self.k_vault, self.v_vault):
            if vault is not None:
                for t in vault.values():
                    total += t.numel() * t.element_size()
        for t in (self.k_sink, self.v_sink, self.k_hot, self.v_hot):
            if t is not None:
                total += t.numel() * t.element_size()
        return total


class RAKCache(DynamicCache):
    """Transformers v5-compatible Split-Zone + NVMe Async Synthetic Memory Cache (v0.3)."""

    def __init__(
        self,
        outlier_ratio: float = 0.03,
        flush_size: int = 64,
        sink_tokens: int = 16,
        bypass: bool = False,
        offload_to_nvme: bool = False,
        staging_path: str = "results/rak_staging.bin",
        num_layers: int = 28,
        max_blocks: int = 800,
    ):
        super().__init__()
        self.outlier_ratio = outlier_ratio
        self.flush_size = flush_size
        self.sink_tokens = sink_tokens
        self.bypass = bypass
        self.num_layers = num_layers
        self.layers: list[RAKLayerVault] = []
        self.zone_b = ZoneBLosslessVault()
        self.prefetcher = (
            NVMeAsyncPrefetcher(
                staging_path=staging_path,
                num_layers=num_layers,
                max_blocks=max_blocks,
                device="cuda:0",
            )
            if (offload_to_nvme and not bypass)
            else None
        )

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, cache_kwargs=None, **extra_kwargs):
        v_outlier_k = max(1, int(round(32 * self.outlier_ratio)))
        while len(self.layers) <= layer_idx:
            self.layers.append(
                RAKLayerVault(
                    layer_idx=len(self.layers),
                    num_layers=self.num_layers,
                    block_size=self.flush_size,
                    sink_tokens=self.sink_tokens,
                    v_group_size=32,
                    v_outlier_k=v_outlier_k,
                    bypass=self.bypass,
                    prefetcher=self.prefetcher,
                )
            )
        return self.layers[layer_idx].update(key_states, value_states, cache_kwargs)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx < len(self.layers):
            return self.layers[layer_idx].get_seq_length()
        return 0

    def get_max_cache_shape(self, layer_idx: int = 0):
        return None

    def get_mask_sizes(self, cache_position, layer_idx: int = 0):
        q_len = cache_position if isinstance(cache_position, int) else cache_position.shape[0]
        return self.get_seq_length(layer_idx) + q_len, 0

    def __len__(self) -> int:
        return len(self.layers)

    def get_memory_bytes(self) -> int:
        vram_layers = sum(layer.get_memory_bytes() for layer in self.layers)
        vram_buf = 0 if self.prefetcher is None else self.prefetcher.vram_resident_bytes()
        return vram_layers + vram_buf + self.zone_b.compressed_bytes()

    def get_nvme_mb(self) -> float:
        if self.prefetcher is None:
            return 0.0
        return round(self.prefetcher.nvme_used_bytes() / (1024 ** 2), 2)

    def pop_avg_stall_ms(self) -> float:
        if self.prefetcher is None:
            return 0.0
        return self.prefetcher.pop_avg_stall_ms()

    def close(self) -> None:
        if self.prefetcher is not None:
            self.prefetcher.close()