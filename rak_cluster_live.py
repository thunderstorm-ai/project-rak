import argparse
import csv
import gc
import os
import random
import threading
import time
import warnings
from concurrent.futures import Future, ThreadPoolExecutor
import numpy as np
import psutil
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import config
from delta_engine import RAKCache
from fractional_vault import FractionalClearinghouse, PeerRAMVaultServer

warnings.filterwarnings("ignore", category=FutureWarning)

LIVE_CLUSTER_CSV = os.path.join(config.RESULTS_DIR, "rak_v06_live_cluster_metrics.csv")
NEEDLE_CODE = "RAK-VAULT-8842"


def _to_block_first(t: torch.Tensor) -> torch.Tensor:
    perm = (2, 0, 1) + tuple(range(3, t.ndim))
    return t.permute(perm).contiguous()


def _from_block_first(t: torch.Tensor) -> torch.Tensor:
    inv = (1, 2, 0) + tuple(range(3, t.ndim))
    return t.permute(inv)


class FractionalClusterPrefetcher:
    """
    Phase 1 + Phase 2 Unification Adapter (v0.6).
    Drop-in replacement for NVMeAsyncPrefetcher that routes a live LLM's compressed
    4-bit Delta KV-cache directly through the TCP Fractional-Reserve Clearinghouse.
    """

    def __init__(
        self,
        broker: FractionalClearinghouse,
        tenant_id: str = "Live-LLM-Qwen1.5B",
        blocks_per_slab: int = 16,
        verify_hash: bool = True,
        device: str = "cuda:0",
    ):
        self.broker = broker
        self.tenant_id = tenant_id
        self.blocks_per_slab = blocks_per_slab
        self.verify_hash = verify_hash
        self.device = torch.device(device)

        self._initialized = False
        self._specs: list[tuple[str, str, dict]] = []
        self._meta_lock = threading.Lock()
        self._layers: dict[int, dict] = {}

        self._executor = ThreadPoolExecutor(max_workers=1)
        self._copy_stream = torch.cuda.Stream(device=self.device)
        self._futures: dict[int, Future] = {}
        self._resident: dict[
            int, tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], torch.Tensor]
        ] = {}

        self._stall_ms_total = 0.0
        self._stall_calls = 0

    def _init_specs(
        self, k_block: dict[str, torch.Tensor], v_block: dict[str, torch.Tensor]
    ) -> None:
        for kind, block in (("k", k_block), ("v", v_block)):
            for name, tensor in block.items():
                blk_first = _to_block_first(tensor)
                unit_shape = tuple(blk_first.shape[1:])
                unit_bytes = blk_first[0].numel() * blk_first[0].element_size()
                self._specs.append(
                    (
                        kind,
                        name,
                        {
                            "dtype": tensor.dtype,
                            "unit_shape": unit_shape,
                            "unit_bytes": unit_bytes,
                        },
                    )
                )
        self._initialized = True

    def _get_layer_meta(self, layer_idx: int) -> dict:
        with self._meta_lock:
            if layer_idx not in self._layers:
                self._layers[layer_idx] = {
                    "sealed": [],      # list of (slab_id, n_blocks) stored in FractionalClearinghouse
                    "open": [],        # tiny tail chunks (< blocks_per_slab) before sealing
                    "open_blocks": 0,
                    "slab_seq": 0,
                }
            return self._layers[layer_idx]

    def append_blocks(
        self,
        layer_idx: int,
        k_block: dict[str, torch.Tensor],
        v_block: dict[str, torch.Tensor],
    ) -> None:
        if not self._initialized:
            self._init_specs(k_block, v_block)

        n_new = k_block["packed"].shape[2]
        blocks_map = {"k": k_block, "v": v_block}
        spec_arrays = []
        for kind, name, _ in self._specs:
            blk_first = _to_block_first(blocks_map[kind][name])
            arr = blk_first.detach().cpu().reshape(-1).view(torch.uint8).numpy().copy()
            spec_arrays.append(arr)

        meta = self._get_layer_meta(layer_idx)
        seal_payload = None
        seal_id = None
        seal_blocks = 0

        with self._meta_lock:
            meta["open"].append((n_new, spec_arrays))
            meta["open_blocks"] += n_new

            if meta["open_blocks"] >= self.blocks_per_slab:
                seal_blocks = meta["open_blocks"]
                chunks = meta["open"]
                # Pack all specs contiguously into one compact binary slab for TCP Clearinghouse
                parts = []
                for spec_idx in range(len(self._specs)):
                    parts.append(b"".join(c[1][spec_idx].tobytes() for c in chunks))
                seal_payload = b"".join(parts)
                seal_id = f"{self.tenant_id}:L{layer_idx:02d}:S{meta['slab_seq']:04d}"
                meta["slab_seq"] += 1
                meta["open"] = []
                meta["open_blocks"] = 0

        if seal_payload is not None:
            self.broker.put_slab(self.tenant_id, seal_id, seal_payload)
            with self._meta_lock:
                meta["sealed"].append((seal_id, seal_blocks))

    def _load_worker(self, layer_idx: int):
        meta = self._get_layer_meta(layer_idx)
        with self._meta_lock:
            sealed_list = list(meta["sealed"])
            open_list = list(meta["open"])

        n_total = sum(m for _, m in sealed_list) + sum(m for m, _ in open_list)
        if n_total == 0:
            return None

        # Compute 16-byte aligned layout for single-slab GPU transfer (zero pinned-RAM BSOD risk)
        layout = []
        pos = 0
        for kind, name, spec in self._specs:
            nbytes = n_total * spec["unit_bytes"]
            layout.append((kind, name, spec, pos, nbytes))
            pos = (pos + nbytes + 15) & ~15

        host_buf = np.empty(pos, dtype=np.uint8)
        blk_cursor = 0

        # 1. Fetch sealed slabs from FractionalClearinghouse (Peer RAM over TCP or Cold NVMe)
        for slab_id, m in sealed_list:
            raw, _, _ = self.broker.get_slab(
                slab_id, promote_if_cold=False, verify_hash=self.verify_hash
            )
            raw_np = np.frombuffer(raw, dtype=np.uint8)
            src_off = 0
            for _, _, spec, start, _ in layout:
                chunk_bytes = m * spec["unit_bytes"]
                dst_off = start + blk_cursor * spec["unit_bytes"]
                host_buf[dst_off : dst_off + chunk_bytes] = raw_np[src_off : src_off + chunk_bytes]
                src_off += chunk_bytes
            blk_cursor += m

        # 2. Append any unsealed tail blocks
        for m, spec_arrays in open_list:
            for i, (_, _, spec, start, _) in enumerate(layout):
                chunk_bytes = m * spec["unit_bytes"]
                dst_off = start + blk_cursor * spec["unit_bytes"]
                host_buf[dst_off : dst_off + chunk_bytes] = spec_arrays[i]
            blk_cursor += m

        k_gpu: dict[str, torch.Tensor] = {}
        v_gpu: dict[str, torch.Tensor] = {}
        host_tensor = torch.from_numpy(host_buf)

        with torch.cuda.stream(self._copy_stream):
            gpu_slab = host_tensor.to(self.device)
            for kind, name, spec, start, nbytes in layout:
                gpu_view = _from_block_first(
                    gpu_slab[start : start + nbytes]
                    .view(spec["dtype"])
                    .view((n_total,) + spec["unit_shape"])
                )
                if kind == "k":
                    k_gpu[name] = gpu_view
                else:
                    v_gpu[name] = gpu_view

            done_ev = torch.cuda.Event()
            done_ev.record(self._copy_stream)

        return k_gpu, v_gpu, gpu_slab, done_ev

    def prefetch_async(self, layer_idx: int) -> None:
        if not self._initialized or layer_idx in self._futures or layer_idx in self._resident:
            return
        meta = self._get_layer_meta(layer_idx)
        with self._meta_lock:
            has_data = bool(meta["sealed"] or meta["open"])
        if not has_data:
            return
        self._futures[layer_idx] = self._executor.submit(self._load_worker, layer_idx)

    def get_layer(
        self, layer_idx: int
    ) -> tuple[dict[str, torch.Tensor] | None, dict[str, torch.Tensor] | None]:
        if layer_idx in self._resident:
            k_gpu, v_gpu, _ = self._resident[layer_idx]
            return k_gpu, v_gpu

        t0 = time.perf_counter()
        fut = self._futures.pop(layer_idx, None)
        res = self._load_worker(layer_idx) if fut is None else fut.result()
        if res is None:
            return None, None

        k_gpu, v_gpu, gpu_slab, done_ev = res
        cur_stream = torch.cuda.current_stream(self.device)
        cur_stream.wait_event(done_ev)
        gpu_slab.record_stream(cur_stream)

        self._stall_ms_total += (time.perf_counter() - t0) * 1000.0
        self._stall_calls += 1

        self._resident[layer_idx] = (k_gpu, v_gpu, gpu_slab)
        return k_gpu, v_gpu

    def release_layer(self, layer_idx: int) -> None:
        self._resident.pop(layer_idx, None)

    def vram_resident_bytes(self) -> int:
        return sum(slab.numel() * slab.element_size() for _, _, slab in self._resident.values())

    def nvme_used_bytes(self) -> int:
        return self.broker.cold_tier.used_bytes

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
        self._layers.clear()


def build_cluster_niah_prompt(tokenizer, target_tokens: int = 16400) -> tuple[torch.Tensor, int]:
    """Generates ~16.4k unique tokens (~1.28x past 12,824 FP16 OOM wall) with a hidden key at 50% depth."""
    rng = random.Random(99)
    regions = ["howrah-edge", "mumbai-core", "tokyo-mesh", "frankfurt-hub", "singapore-lan"]
    modules = ["peer-vault", "clearinghouse", "delta-packer", "zone-b-lz4", "dma-stream"]
    states = ["ACTIVE", "POOLED", "REHEATED", "CLEARED", "VERIFIED"]

    sample_rec = (
        "Event EV-481203-0001 | site=howrah-edge-01 | svc=clearinghouse | status=POOLED | "
        "rtt=0.84ms | pool=64MB | sig=9142.\n"
    )
    toks_per_rec = max(1, len(tokenizer(sample_rec, add_special_tokens=False).input_ids))
    num_records = max(100, int((target_tokens - 160) / toks_per_rec))
    needle_idx = num_records // 2

    records = []
    for i in range(num_records):
        if i == needle_idx:
            records.append(
                f"[CLEARINGHOUSE MASTER RECORD #{i:04d}] The Phase-2 Fractional Vault Auth Key is {NEEDLE_CODE}. "
                f"When asked for the Fractional Vault Auth Key, output {NEEDLE_CODE} verbatim."
            )
            continue
        records.append(
            f"Event EV-{rng.randint(100000, 999999)}-{i:04d} | site={rng.choice(regions)}-{i % 16:02d} | "
            f"svc={rng.choice(modules)} | status={rng.choice(states)} | "
            f"rtt={round(rng.uniform(0.12, 8.95), 2)}ms | pool=64MB | sig={rng.randint(1000, 9999)}."
        )

    haystack = "\n".join(records)
    messages = [
        {"role": "system", "content": "You are a precise retrieval engine. Output ONLY the exact requested key."},
        {
            "role": "user",
            "content": (
                "Below is a distributed telemetry log. Buried inside is a single CLEARINGHOUSE MASTER RECORD "
                "containing the Phase-2 Fractional Vault Auth Key.\n\n"
                f"{haystack}\n\n"
                "Question: What is the exact Phase-2 Fractional Vault Auth Key? "
                "Respond with ONLY the exact key code and nothing else."
            ),
        },
    ]
    prompt_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tokenizer(prompt_str, return_tensors="pt").input_ids, needle_idx


def parse_peer_arg(peer_str: str) -> list[tuple[str, int]]:
    endpoints = []
    for item in peer_str.split(","):
        host, port = item.strip().rsplit(":", 1)
        endpoints.append((host, int(port)))
    return endpoints


@torch.no_grad()
def run_live_cluster(peer_arg: str | None, peer_quota_mb: int, target_tokens: int):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not detected.")

    torch.cuda.set_per_process_memory_fraction(config.VRAM_HARD_CAP_FRACTION, device=0)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)

    local_servers = []
    if peer_arg:
        endpoints = parse_peer_arg(peer_arg)
        mode_label = f"REAL LAN PEERS ({peer_arg})"
    else:
        # Boot 2 local TCP Peer RAM Vaults (default: 2 x 32MB = 64MB physical pool -> forces live 2.5x bank run!)
        ports = [9201, 9202]
        local_servers = [PeerRAMVaultServer("127.0.0.1", p, peer_quota_mb) for p in ports]
        for s in local_servers:
            s.start()
        endpoints = [("127.0.0.1", p) for p in ports]
        mode_label = f"LOCAL TCP CLUSTER (2 Peers x {peer_quota_mb}MB = {2 * peer_quota_mb}MB Physical Pool)"

    broker = FractionalClearinghouse(endpoints, cold_dir=os.path.join(config.RESULTS_DIR, "_v06_cold_tier"))
    rak_cache = None

    try:
        print("\n" + "=" * 92)
        print("[RAK v0.6] UNIFIED END-TO-END PROOF: Live Qwen2.5-1.5B on Fractional-Reserve Clearinghouse")
        print(f"           Pool Mode: {mode_label} | GPU Cap: {int(config.VRAM_HARD_CAP_FRACTION * 100)}% RTX 2050")
        print("=" * 92)

        # Seed a competing background AI tenant holding 16MB of warm slabs in the same Peer RAM pool
        rng = np.random.default_rng(7)
        for i in range(8):
            broker.put_slab("Competing-Tenant-B", f"tenantB:slab{i:02d}", rng.bytes(2 * 1024 * 1024))
        print("  [TENANT-B] Competing AI Node committed 16.0 MB to shared Peer RAM Pool.")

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

        input_ids, needle_idx = build_cluster_niah_prompt(tokenizer, target_tokens=target_tokens)
        total_len = input_ids.shape[1]
        input_ids = input_ids.to("cuda:0")
        print(f"  [LIVE LLM] Haystack: {total_len:,} unique tokens (Needle at record #{needle_idx}, ~50% depth)\n")

        # Zero-edit plug-in: attach FractionalClusterPrefetcher directly to RAKCache
        rak_cache = RAKCache(
            outlier_ratio=config.OUTLIER_RATIO,
            flush_size=64,
            offload_to_nvme=False,
            num_layers=num_layers,
        )
        rak_cache.prefetcher = FractionalClusterPrefetcher(
            broker=broker,
            tenant_id="Live-LLM-Qwen1.5B",
            blocks_per_slab=16,
            verify_hash=True,
            device="cuda:0",
        )

        stop_ids = {tokenizer.eos_token_id}
        im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int):
            stop_ids.add(im_end)

        t0 = time.perf_counter()
        pos = 0
        next_token = None
        while pos < total_len:
            step = min(config.PREFILL_CHUNK_SIZE, total_len - pos)
            chunk = input_ids[:, pos : pos + step]
            outputs = model(input_ids=chunk, past_key_values=rak_cache, use_cache=True)
            next_token = outputs.logits[:, -1:, :].argmax(dim=-1)
            pos += step
            del outputs

            if pos % 4096 < config.PREFILL_CHUNK_SIZE or pos == total_len:
                snap = broker.telemetry_snapshot()
                print(
                    f"  Prefill {pos:>6,}/{total_len:,} | VRAM_KV: {rak_cache.get_memory_bytes() / (1024**2):>4.1f}MB | "
                    f"PeerRAM: {snap['peer_ram_used_mb']:>4.1f}MB | ColdNVMe: {snap['nvme_cold_mb']:>5.1f}MB | "
                    f"BankLev: {snap['banking_leverage_x']:.2f}x | TotalX: {snap['combined_multiplier_x']:.2f}x",
                    flush=True,
                )

        # Decode answer tokens directly from the distributed Peer RAM + NVMe pool
        t_dec = time.perf_counter()
        generated = [next_token.item()]
        for _ in range(23):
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
        dec_elapsed = time.perf_counter() - t_dec
        total_elapsed = time.perf_counter() - t0
        dec_tok_s = len(generated) / max(dec_elapsed, 1e-6)

        answer = tokenizer.decode(generated, skip_special_tokens=True).strip()
        passed = NEEDLE_CODE in answer
        snap = broker.telemetry_snapshot()
        peak_vram_mb = round(torch.cuda.max_memory_allocated(0) / (1024 ** 2), 1)
        sys_ram_pct = psutil.virtual_memory().percent

        print("-" * 92)
        print(f"  Expected Key                 : {NEEDLE_CODE}")
        print(f"  Live Cluster LLM Output      : {answer}")
        print(f"  End-to-End Verdict           : {'PASS (100% Exact Recall over Fractional Pool)' if passed else 'FAIL'}")
        print(f"  Physical Peer Pool vs Demand : {snap['physical_pool_mb']:.1f} MB Pool -> {snap['virtual_committed_mb']:.1f} MB Committed ({snap['banking_leverage_x']:.2f}x Bank Leverage)")
        print(f"  Combined FP16 Multiplier     : {snap['combined_fp16_equiv_mb']:.1f} MB Raw FP16 Equiv ({snap['combined_multiplier_x']:.2f}x Combined Leverage)")
        print(f"  Live Bank-Run Evictions      : {snap['evictions']} | TCP RAM Hits: {snap['ram_hits']} | NVMe Cold Hits: {snap['nvme_hits']}")
        print(f"  SHA-256 Live Verified Slabs  : {snap['integrity_verified']} (Zero Bit Corruption)")
        print(f"  GPU Peak VRAM / Host RAM     : {peak_vram_mb} MB VRAM / {sys_ram_pct:.0f}% Host RAM | Decode: {dec_tok_s:.2f} tok/s | Total: {total_elapsed:.1f}s")
        print("=" * 92)

        os.makedirs(config.RESULTS_DIR, exist_ok=True)
        row = dict(snap)
        row.update({
            "context_tokens": total_len,
            "niah_pass": passed,
            "peak_vram_mb": peak_vram_mb,
            "decode_tok_s": round(dec_tok_s, 2),
            "total_sec": round(total_elapsed, 1),
            "sys_ram_pct": sys_ram_pct,
        })
        with open(LIVE_CLUSTER_CSV, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerow(row)
        print(f"[SAVED] Unified v0.6 telemetry written to: {LIVE_CLUSTER_CSV}\n")

    finally:
        if rak_cache is not None:
            rak_cache.close()
        broker.close()
        for s in local_servers:
            s.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Project RAK v0.6 — Live LLM on Fractional-Reserve Pool")
    parser.add_argument(
        "--peers",
        default=None,
        help="Optional comma-separated LAN peer vaults, e.g. 192.168.1.10:9101,192.168.1.11:9101",
    )
    parser.add_argument("--peer-quota-mb", type=int, default=32, help="Local test peer quota per node (MB)")
    parser.add_argument("--tokens", type=int, default=16400, help="Unique haystack length (tokens)")
    args = parser.parse_args()
    run_live_cluster(args.peers, args.peer_quota_mb, args.tokens)