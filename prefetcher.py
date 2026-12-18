import mmap
import os
import time
from concurrent.futures import Future, ThreadPoolExecutor
import numpy as np
import torch


def _to_block_first(t: torch.Tensor) -> torch.Tensor:
    """Moves n_blocks (dim 2) to dim 0 so multi-block appends stay strictly contiguous on NVMe."""
    perm = (2, 0, 1) + tuple(range(3, t.ndim))
    return t.permute(perm).contiguous()


def _from_block_first(t: torch.Tensor) -> torch.Tensor:
    """Zero-copy inverse permute restoring (B, H, n_blocks, ...)."""
    inv = (1, 2, 0) + tuple(range(3, t.ndim))
    return t.permute(inv)


class NVMeAsyncPrefetcher:
    """
    Layer 3: Memory-mapped NVMe Staging Arena + Single-Slab Async Intent Double-Buffer.
    Uses record_stream() to prevent cross-stream CUDA allocator overwrite hazards.
    """

    def __init__(
        self,
        staging_path: str,
        num_layers: int = 28,
        max_blocks: int = 800,
        device: str = "cuda:0",
    ):
        self.staging_path = staging_path
        self.num_layers = num_layers
        self.max_blocks = max_blocks
        self.device = torch.device(device)

        self._initialized = False
        self._file = None
        self._mm: mmap.mmap | None = None
        self._mm_np: np.ndarray | None = None
        self._specs: list[tuple[str, str, dict]] = []
        self._layer_stride = 0

        self.layer_blocks: dict[int, int] = {}
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._copy_stream = torch.cuda.Stream(device=self.device)
        self._slot_cpu: list[torch.Tensor] = []
        self._slot_np: list[np.ndarray] = []
        self._slot_events: list[torch.cuda.Event] = []

        self._futures: dict[int, Future] = {}
        self._resident: dict[
            int, tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], torch.Tensor]
        ] = {}

        self._stall_ms_total = 0.0
        self._stall_calls = 0

    def _init_arena(
        self, k_block: dict[str, torch.Tensor], v_block: dict[str, torch.Tensor]
    ) -> None:
        rel_offset = 0
        for kind, block in (("k", k_block), ("v", v_block)):
            for name, tensor in block.items():
                blk_first = _to_block_first(tensor)
                unit_shape = tuple(blk_first.shape[1:])
                unit_bytes = blk_first[0].numel() * blk_first.element_size()
                self._specs.append(
                    (
                        kind,
                        name,
                        {
                            "dtype": tensor.dtype,
                            "unit_shape": unit_shape,
                            "unit_bytes": unit_bytes,
                            "rel_offset": rel_offset,
                        },
                    )
                )
                rel_offset += unit_bytes * self.max_blocks

        self._layer_stride = rel_offset
        total_file_bytes = self._layer_stride * self.num_layers

        os.makedirs(os.path.dirname(self.staging_path), exist_ok=True)
        self._file = open(self.staging_path, "w+b")
        self._file.truncate(total_file_bytes)
        self._file.flush()
        self._mm = mmap.mmap(self._file.fileno(), total_file_bytes)
        self._mm_np = np.frombuffer(self._mm, dtype=np.uint8)

        # Allocate 2 reusable pinned host slabs (+256B alignment headroom)
        slab_cap = self._layer_stride + 256
        for _ in range(2):
            buf = torch.empty(slab_cap, dtype=torch.uint8, pin_memory=True)
            self._slot_cpu.append(buf)
            self._slot_np.append(buf.numpy())
            ev = torch.cuda.Event()
            ev.record(self._copy_stream)
            self._slot_events.append(ev)

        self._initialized = True

    def append_blocks(
        self,
        layer_idx: int,
        k_block: dict[str, torch.Tensor],
        v_block: dict[str, torch.Tensor],
    ) -> None:
        """Flushes newly compressed 64-token blocks directly into the layer's NVMe mmap region."""
        if not self._initialized:
            self._init_arena(k_block, v_block)

        n_new = k_block["packed"].shape[2]
        cur_blocks = self.layer_blocks.get(layer_idx, 0)
        if cur_blocks + n_new > self.max_blocks:
            raise RuntimeError(
                f"NVMe arena capacity ({self.max_blocks} blocks) exceeded at layer {layer_idx}"
            )

        layer_base = layer_idx * self._layer_stride
        blocks_map = {"k": k_block, "v": v_block}

        for kind, name, spec in self._specs:
            blk_first = _to_block_first(blocks_map[kind][name])
            src_np = blk_first.detach().cpu().reshape(-1).view(torch.uint8).numpy()
            off = layer_base + spec["rel_offset"] + (cur_blocks * spec["unit_bytes"])
            self._mm_np[off : off + src_np.size] = src_np

        self.layer_blocks[layer_idx] = cur_blocks + n_new

    def _load_worker(self, layer_idx: int, n_blocks: int):
        slot_id = layer_idx % 2
        self._slot_events[slot_id].synchronize()

        slot_cpu = self._slot_cpu[slot_id]
        slot_np = self._slot_np[slot_id]
        layer_base = layer_idx * self._layer_stride

        # 1. Stage all 8 compressed tensors into one contiguous 16-byte aligned host slab
        layout: list[tuple[str, str, dict, int, int]] = []
        pos = 0
        for kind, name, spec in self._specs:
            nbytes = n_blocks * spec["unit_bytes"]
            off = layer_base + spec["rel_offset"]
            slot_np[pos : pos + nbytes] = self._mm_np[off : off + nbytes]
            layout.append((kind, name, spec, pos, nbytes))
            pos = (pos + nbytes + 15) & ~15

        # 2. Single-slab async PCIe DMA transfer + zero-copy GPU slicing
        k_gpu: dict[str, torch.Tensor] = {}
        v_gpu: dict[str, torch.Tensor] = {}
        with torch.cuda.stream(self._copy_stream):
            gpu_slab = slot_cpu[:pos].to(self.device, non_blocking=True)
            for kind, name, spec, start, nbytes in layout:
                gpu_view = _from_block_first(
                    gpu_slab[start : start + nbytes]
                    .view(spec["dtype"])
                    .view((n_blocks,) + spec["unit_shape"])
                )
                if kind == "k":
                    k_gpu[name] = gpu_view
                else:
                    v_gpu[name] = gpu_view

            done_ev = torch.cuda.Event()
            done_ev.record(self._copy_stream)
            self._slot_events[slot_id] = done_ev

        return k_gpu, v_gpu, gpu_slab, done_ev

    def prefetch_async(self, layer_idx: int) -> None:
        """Forward-looking Intent Pre-Fetch: queues Layer N+1 from NVMe while Layer N computes."""
        if not self._initialized:
            return
        n_blocks = self.layer_blocks.get(layer_idx, 0)
        if n_blocks == 0 or layer_idx in self._futures or layer_idx in self._resident:
            return
        self._futures[layer_idx] = self._executor.submit(self._load_worker, layer_idx, n_blocks)

    def get_layer(
        self, layer_idx: int
    ) -> tuple[dict[str, torch.Tensor] | None, dict[str, torch.Tensor] | None]:
        """Returns Layer N compressed vault from VRAM double-buffer with strict cross-stream safety."""
        if layer_idx in self._resident:
            k_gpu, v_gpu, _ = self._resident[layer_idx]
            return k_gpu, v_gpu

        n_blocks = self.layer_blocks.get(layer_idx, 0)
        if n_blocks == 0:
            return None, None

        t0 = time.perf_counter()
        fut = self._futures.pop(layer_idx, None)
        if fut is None:
            k_gpu, v_gpu, gpu_slab, done_ev = self._load_worker(layer_idx, n_blocks)
        else:
            k_gpu, v_gpu, gpu_slab, done_ev = fut.result()

        cur_stream = torch.cuda.current_stream(self.device)
        cur_stream.wait_event(done_ev)
        # CRITICAL: lock gpu_slab lifetime until default stream finishes all decompress kernels
        gpu_slab.record_stream(cur_stream)

        self._stall_ms_total += (time.perf_counter() - t0) * 1000.0
        self._stall_calls += 1

        self._resident[layer_idx] = (k_gpu, v_gpu, gpu_slab)
        return k_gpu, v_gpu

    def release_layer(self, layer_idx: int) -> None:
        """Safely drops Python ref; CUDA allocator defers reuse until recorded default-stream kernels finish."""
        self._resident.pop(layer_idx, None)

    def vram_resident_bytes(self) -> int:
        return sum(slab.numel() * slab.element_size() for _, _, slab in self._resident.values())

    def nvme_used_bytes(self) -> int:
        if not self._initialized:
            return 0
        bytes_per_block = sum(spec["unit_bytes"] for _, _, spec in self._specs)
        return sum(self.layer_blocks.values()) * bytes_per_block

    def pop_avg_stall_ms(self) -> float:
        if self._stall_calls == 0:
            return 0.0
        avg = self._stall_ms_total / self._stall_calls
        self._stall_ms_total = 0.0
        self._stall_calls = 0
        return round(avg, 3)

    def close(self) -> None:
        self._executor.shutdown(wait=True)
        try:
            self._copy_stream.synchronize()
        except Exception:
            pass
        self._resident.clear()
        self._futures.clear()
        self._slot_np.clear()
        self._slot_cpu.clear()
        # Release NumPy view before closing mmap to avoid Windows BufferError
        self._mm_np = None
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._file is not None:
            self._file.close()
            self._file = None
        if os.path.exists(self.staging_path):
            try:
                os.remove(self.staging_path)
            except OSError:
                pass