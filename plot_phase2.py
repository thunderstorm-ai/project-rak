import csv
import os
import matplotlib.pyplot as plt

RESULTS_DIR = "results"


def load_csv(filename):
    with open(os.path.join(RESULTS_DIR, filename), "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    v05 = load_csv("rak_v05_fractional_metrics.csv")
    v06 = load_csv("rak_v06_live_cluster_metrics.csv")[0]

    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=160)
    fig.patch.set_facecolor("#0d1117")

    # Panel 1: Fractional Memory Leverage (Physical vs Committed vs Raw FP16 Equiv)
    ax = axes[0]
    ax.set_facecolor("#161b22")
    bank_row = v05[1]  # 2_BankRun_4x
    labels = ["v0.5 Bank-Run\n(4 Nodes)", "v0.6 Live LLM\n(16.3k NIAH)"]
    x = [0, 1]
    w = 0.25

    phys = [float(bank_row["physical_pool_mb"]), float(v06["physical_pool_mb"])]
    virt = [float(bank_row["virtual_committed_mb"]), float(v06["virtual_committed_mb"])]
    fp16 = [float(bank_row["combined_fp16_equiv_mb"]), float(v06["combined_fp16_equiv_mb"])]
    mults = [float(bank_row["combined_multiplier_x"]), float(v06["combined_multiplier_x"])]

    b1 = ax.bar([i - w for i in x], phys, width=w, label="Physical Peer RAM", color="#8be9fd")
    b2 = ax.bar(x, virt, width=w, label="Compressed Committed", color="#f1fa8c")
    b3 = ax.bar([i + w for i in x], fp16, width=w, label="Raw FP16 Equivalent", color="#50fa7b")

    for bar, m in zip(b3, mults):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 35, f"{h:.0f}MB\n({m:.2f}x)",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#50fa7b")
    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 20, f"{h:.0f}MB",
                ha="center", va="bottom", fontsize=8, color="#8be9fd")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(0, max(fp16) * 1.25)
    ax.set_ylabel("Memory Footprint (MB)")
    ax.set_title("Fractional Leverage vs. Physical Pool", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(fontsize=8)

    # Panel 2: v0.5 Cluster Throughput & Bank-Run Evictions
    ax = axes[1]
    ax.set_facecolor("#161b22")
    stages = ["Steady\nPool", "4:1 Bank\nRun", "Mixed\nRecall"]
    bws = [float(r["throughput_mbs"]) for r in v05]
    evicts = [int(r["evictions"]) for r in v05]
    colors = ["#50fa7b", "#ffb86c", "#bd93f9"]

    bars = ax.bar(stages, bws, color=colors, width=0.5)
    for bar, bw, ev in zip(bars, bws, evicts):
        ax.text(bar.get_x() + bar.get_width() / 2, bw + 8,
                f"{bw:.1f} MB/s\n({ev} evicts)", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, max(bws) * 1.25)
    ax.set_ylabel("Aggregate Throughput (MB/s)")
    ax.set_title("v0.5 Clearinghouse Bandwidth (0 OOM)", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.2)

    # Panel 3: v0.6 Live LLM Distributed Cache Routing
    ax = axes[2]
    ax.set_facecolor("#161b22")
    ram_hits = int(v06["ram_hits"])
    nvme_hits = int(v06["nvme_hits"])
    total_hits = ram_hits + nvme_hits
    verified = int(v06["integrity_verified"])

    bars = ax.bar(
        ["Tier 1:\nTCP Peer RAM", "Tier 2:\nCold NVMe"],
        [ram_hits, nvme_hits],
        color=["#8be9fd", "#ff79c6"],
        width=0.5,
    )
    for bar, val in zip(bars, [ram_hits, nvme_hits]):
        pct = (val / max(total_hits, 1)) * 100.0
        ax.text(bar.get_x() + bar.get_width() / 2, val + 250,
                f"{val:,}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_ylim(0, max(ram_hits, nvme_hits) * 1.28)
    ax.set_ylabel("Live Slab Fetches (Count)")
    ax.set_title(f"v0.6 Live Routing ({verified:,} SHA-256 Verified)", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.2)

    fig.suptitle(
        "Project RAK Phase 2 (v0.5 & v0.6) — Fractional-Reserve Memory Clearinghouse | 0 OOM | 100% Exact Recall",
        fontsize=12, fontweight="bold", y=0.98
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_path = os.path.join(RESULTS_DIR, "rak_phase2_fractional_proof.png")
    plt.savefig(out_path, facecolor=fig.get_facecolor())
    print(f"[SAVED] Phase 2 proof chart written to: {out_path}")


if __name__ == "__main__":
    main()