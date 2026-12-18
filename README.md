# Project RAK (v0.3) — Synthetic Memory Engine for Consumer GPUs

**Breaking the 1:1 physical VRAM tax on consumer hardware.**  
Project RAK is a 3-layer synthetic memory architecture for long-context LLM inference. By combining **Split-Zone Risk Segregation**, **Predictive Delta Compression (4-bit base + sparse FP16 outlier vault)**, and **Single-Slab Async NVMe DMA Pre-Fetching**, RAK extends the context ceiling of a 4GB consumer GPU (RTX 2050, 90% hard VRAM cap) from **12,824 tokens (OOM)** to **49,176+ tokens (zero crash)** with **`+0.01%` perplexity drift** and **`100.0%` Top-1 token match**.

![Project RAK v0.3 Benchmark Proof](results/rak_benchmark_proof.png)

---

## Verified Benchmark Results

**Test Rig:** NVIDIA GeForce RTX 2050 (4GB VRAM, locked at `0.90` hard PyTorch memory fraction to prevent silent Windows WDDM System RAM spilling) | Intel Core i5-12450H | 16GB RAM | Consumer NVMe SSD (`377.8 MB/s` sustained write)  
**Model:** `Qwen/Qwen2.5-1.5B-Instruct` (FP16 weights, Transformers `5.27.1`, CUDA `13.0` driver)

| Engine Version | Max Context Reached | Status at Ceiling | Resident VRAM KV | Offloaded NVMe KV | Speed @ 12k Tokens | Gate 1 Quality Audit |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline (Standard FP16)** | `12,824` (`12.5k`) | `OOM_CRASH` | `357.7 MB` | `0 MB` | `15.81 tok/s` | Reference (`1.0107` PPL) |
| **RAK v0.2 (Delta VRAM-Only)** | `28,952` (`28.3k` / `2.26x`) | `OOM_CRASH` | `254.7 MB` | `0 MB` | `9.63 tok/s` | `+0.01%` PPL drift / `100%` Top-1 |
| **RAK v0.3 (Full 3-Layer + NVMe)** | **`49,176` (`48.0k` / `3.83x+`)** | **`PASS` (No Crash)** | **`0.7 MB` (Flat)** | `430.5 MB` | **`9.35 tok/s`** | **`+0.01%` PPL drift / `100%` Top-1** |
* **Quality & Integrity Gate (Non-Repeating Context):** `FP16 PPL: 1.0107` vs. `RAK+NVMe PPL: 1.0108` (`+0.01%` drift), `Logit Cosine Similarity: 0.99823`, `Top-1 Token Match: 100.0%`, `Zone B LZ4 SHA-256: PASS`.
* **Async Overlap Efficiency:** Moving the entire compressed KV-cache off GPU VRAM onto NVMe added only **2.9% speed overhead** at 12k tokens (`9.63` vs. `9.35 tok/s`), with steady-state DMA stall locked at **`0.07–0.12 ms`**.
* **Long-Context Throughput:** Sustained **`4.61 tok/s` at 32k** (Qwen2.5 native context limit) and **`3.24 tok/s` at 48k** with GPU temperature capped at `73°C`.


### v0.4 Stress Audit: Needle-in-a-Haystack & True Physical Ceiling

To validate that 4-bit predictive delta compression + NVMe offloading preserves exact long-range memory beyond the FP16 OOM wall (`12,824` tokens), `stress_niah_v04.py` executes two additional audits under the identical 90% hard VRAM cap:

* **Needle-in-a-Haystack (`24,788` Unique Tokens | 50% Depth):** Hidden passkey `7492-OMEGA-91` inside 400+ unique telemetry logs (`1.93x` past FP16 crash wall) → **100% exact verbatim recall** (`Peak VRAM: 3160.0 MB`, `Resident VRAM KV: 0.5 MB`, `NVMe Offloaded: 216.9 MB`, `Total Time: 34.2s`).
* **True Physical Breaking Ceiling:** Pushed to **`57,112` tokens (`4.45x` baseline)** before hitting single-layer FP16 materialization scratch OOM (`Peak VRAM: 3411.7 MB`, `NVMe Offloaded: 500.1 MB`, `Resident VRAM KV: 0.7 MB`, GPU `60°C`).

---

## Phase 2 (v0.5 – v0.6): Fractional-Reserve Memory Clearinghouse

To eliminate stranded idle RAM across multi-node AI clusters, Phase 2 layers a central-banking memory broker (`fractional_vault.py`) on top of Phase 1's 4-bit Predictive Delta engine. Competing nodes share a fractional physical Peer RAM pool over binary TCP (`TCP_NODELAY`), with automatic LRU eviction to a Tier-2 NVMe clearing vault during simultaneous "Bank Run" spikes.

![Project RAK Phase 2 Proof](results/rak_phase2_fractional_proof.png)

| Phase 2 Audit | Physical Peer Pool | Committed Compressed | Raw FP16 Equiv. | Combined Leverage | Bank-Run Evictions | Integrity & Recall Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **v0.5 Cluster Stress (4 Concurrent Nodes)** | `128.0 MB` (`2 × 64MB`) | `512.0 MB` (`4.00x`) | `1,597.0 MB` | **`12.48x`** | `192` (`292.7 → 146.9 MB/s`) | `0 OOM` / `128/128` SHA-256 PASS |
| **v0.6 Live LLM Unified (`16.3k` NIAH + Tenant-B)** | `64.0 MB` (`2 × 32MB`) | `152.2 MB` (`2.38x`) | `474.9 MB` | **`7.42x`** | `231` (`10,973` RAM / `6,262` NVMe) | **100% Exact Key (`RAK-VAULT-8842`)** / `17,235` SHA-256 PASS |

### Running Phase 2 (Local or Real Multi-Machine LAN)

```bash
# 1. Run 4:1 Bank-Run Clearinghouse benchmark
python fractional_bench.py

# 2. Run Unified Live Qwen2.5-1.5B LLM over local TCP Peer RAM Pool
python rak_cluster_live.py

# 3. Real Multi-Machine LAN Mode:
# On Machine B (same Wi-Fi/Ethernet), donate idle RAM:
python fractional_vault.py --host 0.0.0.0 --port 9101 --quota-mb 256
# On Machine A (GPU node), point live LLM at Machine B's local IP:
python rak_cluster_live.py --peers <MACHINE_B_IP>:9101
---

## System Architecture

Standard inference enforces a rigid 1:1 physical silicon allocation (`28 KB/token` in FP16 for Qwen2.5-1.5B). Project RAK restructures the memory hierarchy into three decoupled layers:

1. **Layer 1 — Split-Zone Router (`delta_engine.py`):** Segregates memory into **Zone A** (error-tolerant Attention Keys/Values) and **Zone B** (zero-error control metadata protected by lossless `LZ4` + `SHA-256` verification), eliminating the 1-bit crash risk.
2. **Layer 2 — Asymmetric Predictive Delta Engine (`delta_engine.py`):**
   * **Attention Sink Anchor:** Locks the first 16 tokens in untouched FP16 (`~0.45 MB` across 28 layers) to preserve softmax stability.
   * **Per-Channel 4-Bit Keys (`K`):** Quantizes across 64-token blocks per feature channel to isolate persistent outlier channels.
   * **Group-32 Predictive Delta Values (`V`):** Packs 4-bit base values (2 per `uint8` byte) while storing top prediction-error outliers in a sparse FP16 delta vault (`~3.12x` compression).
3. **Layer 3 — Single-Slab Async NVMe Pre-Fetcher (`prefetcher.py`):** Offloads compressed cold layer vaults to a pre-allocated `mmap` NVMe arena. While Layer $N$ computes on the default CUDA stream, a background worker stages Layer $N+1$ into a 16-byte-aligned pinned host double-buffer and transfers it via a single `cudaMemcpyAsync` on a dedicated copy stream with strict `record_stream()` hazard protection.

---

## Reproducible Quickstart

```bash
# 1. Create and activate virtual environment
python -m venv venv
source venv/Scripts/activate  # Windows Git Bash (use .\venv\Scripts\Activate.ps1 in PowerShell)

# 2. Install CUDA-enabled PyTorch first
pip install torch --index-url [https://download.pytorch.org/whl/cu126](https://download.pytorch.org/whl/cu126)

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run Enemy Baseline (logs exact FP16 OOM crash point to results/baseline_metrics.csv)
python baseline.py

# 5. Run Project RAK v0.3 (Gate 1 audit + 49k NVMe torture test)
python rak_runner.py

# 6. Regenerate comparison benchmark chart
python plot_benchmarks.py