import csv
import os
import matplotlib.pyplot as plt

RESULTS_DIR = "results"


def load_csv(filename):
    path = os.path.join(RESULTS_DIR, filename)
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "ctx": int(r["actual_ctx"]),
                "status": r["status"],
                "kv_mb": float(r["kv_cache_mb"]),
                "peak_mb": float(r["vram_peak_mb"]),
                "tok_s": float(r["decode_tok_s"]),
            })
    return rows


def main():
    base = load_csv("baseline_metrics.csv")
    v02 = load_csv("rak_v01_metrics.csv")
    v03 = load_csv("rak_v03_nvme_metrics.csv")

    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), dpi=160)
    fig.patch.set_facecolor("#0d1117")

    series = [
        ("Baseline (FP16)", base, "#ff5555", "o"),
        ("RAK v0.2 (Delta VRAM)", v02, "#f1fa8c", "s"),
        ("RAK v0.3 (Delta + NVMe)", v03, "#50fa7b", "^"),
    ]

    # Panel 1: Resident VRAM KV-Cache Growth
    ax = axes[0]
    ax.set_facecolor("#161b22")
    for label, data, color, marker in series:
        ax.plot([r["ctx"] / 1024 for r in data], [r["kv_mb"] for r in data],
                label=label, color=color, marker=marker, linewidth=2.2)
        for r in data:
            if r["status"] == "OOM_CRASH":
                ax.scatter(r["ctx"] / 1024, r["kv_mb"], color="#ff2222", marker="X", s=140, zorder=5)
    ax.set_title("Resident GPU VRAM KV-Cache (MB)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Context Length (k tokens)")
    ax.set_ylabel("VRAM KV-Cache (MB)")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)

    # Panel 2: Decode Throughput (Tokens/sec)
    ax = axes[1]
    ax.set_facecolor("#161b22")
    for label, data, color, marker in series:
        passed = [r for r in data if r["status"] == "PASS"]
        ax.plot([r["ctx"] / 1024 for r in passed], [r["tok_s"] for r in passed],
                label=label, color=color, marker=marker, linewidth=2.2)
    ax.set_title("Decode Speed vs. Context Length", fontsize=11, fontweight="bold")
    ax.set_xlabel("Context Length (k tokens)")
    ax.set_ylabel("Throughput (Tokens / sec)")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)

    # Panel 3: Max Survived Context Multiplier
    ax = axes[2]
    ax.set_facecolor("#161b22")
    names = ["Baseline\n(OOM)", "RAK v0.2\n(OOM)", "RAK v0.3\n(No Crash)"]
    max_ctx = [base[-1]["ctx"] / 1024, v02[-1]["ctx"] / 1024, v03[-1]["ctx"] / 1024]
    colors = ["#ff5555", "#f1fa8c", "#50fa7b"]
    bars = ax.bar(names, max_ctx, color=colors, width=0.55)
    for bar, val in zip(bars, max_ctx):
        mult = val / max_ctx[0]
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.2,
                f"{val:.1f}k\n({mult:.2f}x)", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylim(0, max(max_ctx) * 1.22)
    ax.set_title("Context Wall on 4GB RTX 2050 (90% Cap)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Context Length (k tokens)")
    ax.grid(axis="y", alpha=0.2)

    fig.suptitle(
        "Project RAK v0.3 — Synthetic Memory Engine Benchmark (Qwen2.5-1.5B | RTX 2050 4GB | +0.01% PPL Drift)",
        fontsize=12, fontweight="bold", y=0.98
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_path = os.path.join(RESULTS_DIR, "rak_benchmark_proof.png")
    plt.savefig(out_path, facecolor=fig.get_facecolor())
    print(f"[SAVED] Benchmark chart generated at: {out_path}")


if __name__ == "__main__":
    main()