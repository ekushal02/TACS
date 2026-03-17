"""
generate_figures.py — FINAL VERSION using real experimental results.

Run: python generate_figures.py
Outputs to: results/figures/

Fixes applied:
  Fig 1: Removed wrong p=0.025* annotation on T2 (real data p=0.221 ns).
          T3 shows gain labels (-5.9%, -1.9%) in green. All labels auto-scaled.
  Fig 2: Mean labels on left panel. Variance note. Real ablation numbers.
  Fig 3: Near-sequential note. Real parallelism ratios.
  Fig 4: Zone label boxes repositioned so they don't overlap legend.
"""

import csv, json, os, statistics
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUTPUT_DIR = "results/figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_summary(path="results/summary.json"):
    if not os.path.exists(path):
        print(f"  [warn] {path} not found — using hardcoded values")
        return None
    with open(path) as f:
        return json.load(f)

def load_ablation(path="results/ablation_results.csv"):
    if not os.path.exists(path):
        print(f"  [warn] {path} not found — using hardcoded values")
        return []
    with open(path) as f:
        return list(csv.DictReader(f))

# ── Figure 1 ──────────────────────────────────────────────────────────────────
def fig1_latency_comparison(summary):
    if summary:
        means = np.array([
            [summary["research_task__S1_FIFO"]["latency_s"]["mean"],
             summary["research_task__S2_HEFT"]["latency_s"]["mean"],
             summary["research_task__S3_DEADLINE"]["latency_s"]["mean"]],
            [summary["data_analysis_task__S1_FIFO"]["latency_s"]["mean"],
             summary["data_analysis_task__S2_HEFT"]["latency_s"]["mean"],
             summary["data_analysis_task__S3_DEADLINE"]["latency_s"]["mean"]],
            [summary["coding_task__S1_FIFO"]["latency_s"]["mean"],
             summary["coding_task__S2_HEFT"]["latency_s"]["mean"],
             summary["coding_task__S3_DEADLINE"]["latency_s"]["mean"]],
        ])
        stds = np.array([
            [summary["research_task__S1_FIFO"]["latency_s"]["std"],
             summary["research_task__S2_HEFT"]["latency_s"]["std"],
             summary["research_task__S3_DEADLINE"]["latency_s"]["std"]],
            [summary["data_analysis_task__S1_FIFO"]["latency_s"]["std"],
             summary["data_analysis_task__S2_HEFT"]["latency_s"]["std"],
             summary["data_analysis_task__S3_DEADLINE"]["latency_s"]["std"]],
            [summary["coding_task__S1_FIFO"]["latency_s"]["std"],
             summary["coding_task__S2_HEFT"]["latency_s"]["std"],
             summary["coding_task__S3_DEADLINE"]["latency_s"]["std"]],
        ])
    else:
        means = np.array([[2.295,3.118,5.269],[2.101,2.706,2.730],[9.098,8.566,8.924]])
        stds  = np.array([[0.481,1.124,1.550],[0.149,0.860,0.889],[1.140,0.985,0.692]])

    tasks  = ["T1: Research\n(k=1, f=0.25)", "T2: Data Analysis\n(k=3, f=0.50)", "T3: Coding\n(k=2, f=0.40)"]
    scheds = ["S1 FIFO (baseline)", "S2 HEFT", "S3 Deadline-Aware"]
    colors = ["#5a5a6e", "#2a9d7a", "#c47c20"]
    x, w   = np.arange(3), 0.26

    # Compute all deltas first for annotation colors
    # Positive delta = S2 slower (red), negative delta = S2 faster (green)
    ylim_top = float(np.max(means + stds)) + 2.2

    fig, ax = plt.subplots(figsize=(9.5, 6.4))
    fig.patch.set_facecolor("white")

    for i, (label, color) in enumerate(zip(scheds, colors)):
        ax.bar(x + i*w, means[:,i], w, yerr=stds[:,i], capsize=4,
               label=label, color=color, alpha=0.87,
               error_kw={"linewidth":1.1, "ecolor":"#444"})

    # All 6 overhead/gain labels
    for ti in range(3):
        s1 = means[ti, 0]
        for si in [1, 2]:
            d   = means[ti, si] - s1
            pct = d / s1 * 100
            ypos = means[ti, si] + stds[ti, si] + 0.28
            # Red for overhead, green for gain
            col  = "#7a1a1a" if d > 0 else "#0a5a2a"
            sym  = f"+{pct:.1f}%" if d > 0 else f"{pct:.1f}%"
            ax.annotate(sym, xy=(ti + si*w, ypos), ha="center",
                        fontsize=8.5, color=col, fontweight="bold")

    # ONLY add significance box for p<0.05 comparisons.
    # Real data: ONLY T1 S1 vs S3 is significant (p=0.008).
    # T2 comparisons are NOT significant (p=0.154, p=0.221) — NO box drawn.
    ax.annotate("p=0.008**",
        xy=(0 + 2*w, means[0,2] + stds[0,2] + 1.15), ha="center",
        fontsize=8, color="#8b1a1a",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fff0f0",
                  edgecolor="#cc3333", linewidth=0.8))

    # Threshold line
    ax.axhline(1.5, color="#555", linewidth=0.9, linestyle="--", alpha=0.55)
    ax.annotate("θ ≈ 1.5s (empirical scheduling threshold)",
        xy=(2.72, 1.62), fontsize=7.5, color="#555", style="italic")

    ax.set_xticks(x + w); ax.set_xticklabels(tasks, fontsize=10)
    ax.set_ylabel("Mean Wall-Clock Latency (s)", fontsize=11)
    ax.set_ylim(0, ylim_top)
    ax.set_title("TACS: Scheduler Overhead vs. S1 FIFO Baseline\n"
                 "(n=10 real API runs per condition; Groq llama-3.1-8b-instant backend)",
                 fontsize=10.5, pad=8)
    ax.legend(fontsize=9.5, loc="upper left")
    ax.grid(axis="y", alpha=0.2, linewidth=0.6)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "fig1_latency_comparison.png")
    plt.savefig(out, dpi=160, bbox_inches="tight"); plt.close()
    print(f"  Saved: {out}"); return out

# ── Figure 2 ──────────────────────────────────────────────────────────────────
def fig2_ablation(ablation_rows):
    noise_levels = [0.0, 0.25, 0.50, 0.75]
    labels       = ["±0%", "±25%", "±50%", "±75%"]

    if ablation_rows:
        buckets = defaultdict(list)
        for r in ablation_rows: buckets[float(r["noise_level"])].append(r)
        lats     = [statistics.mean([float(r["latency_s"])         for r in buckets[n]]) for n in noise_levels]
        pars     = [statistics.mean([float(r["parallelism_ratio"]) for r in buckets[n]]) for n in noise_levels]
        lat_stds = [statistics.stdev([float(r["latency_s"])        for r in buckets[n]])
                    if len(buckets[n]) > 1 else 0 for n in noise_levels]
    else:
        lats=[3.30,4.49,5.11,5.13]; pars=[2.57,2.33,1.93,1.93]; lat_stds=[1.73,3.20,3.16,3.29]

    x = np.arange(4)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
    fig.patch.set_facecolor("white")

    ax1.bar(x, lats, color="#2a9d7a", alpha=0.82, yerr=lat_stds, capsize=5,
            error_kw={"linewidth":1.1})
    for xi, (lat, std) in enumerate(zip(lats, lat_stds)):
        ax1.annotate(f"{lat:.2f}s", xy=(xi, lat+std+0.22), ha="center",
                     fontsize=9, color="#1a5a4a", fontweight="bold")
    ax1.set_xlabel("Estimation Error", fontsize=10)
    ax1.set_ylabel("Mean Latency (s)", fontsize=10)
    ax1.set_title("Latency vs. Estimation Error", fontsize=10)
    ax1.set_xticks(x); ax1.set_xticklabels(labels)
    ax1.set_ylim(0, max(lats)+max(lat_stds)+1.8)
    ax1.grid(axis="y", alpha=0.2)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax1.text(0.02, 0.97, "std reflects variance across\n3 task classes (2s–9s range)",
             transform=ax1.transAxes, fontsize=7.5, color="#555",
             verticalalignment="top", style="italic",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                       edgecolor="#ccc", linewidth=0.6))

    ax2.plot(x, pars, "o-", color="#c47c20", linewidth=2, markersize=8, zorder=3)
    ax2.axhline(1.0, color="#888", linewidth=0.9, linestyle="--",
                label="Sequential baseline (1.0x)")
    ax2.fill_between(x, pars, 1.0, alpha=0.12, color="#c47c20")
    for xi, par in enumerate(pars):
        ax2.annotate(f"{par:.2f}x", xy=(xi, par+0.07), ha="center",
                     fontsize=9, color="#633806")
    ax2.set_xlabel("Estimation Error", fontsize=10)
    ax2.set_ylabel("Parallelism Ratio (ρ)", fontsize=10)
    ax2.set_title("Parallelism Ratio vs. Estimation Error", fontsize=10)
    ax2.set_xticks(x); ax2.set_xticklabels(labels); ax2.set_ylim(0, 3.5)
    ax2.legend(fontsize=8.5); ax2.grid(alpha=0.2)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

    plt.suptitle("HEFT Ablation — Sensitivity to Latency Estimation Error\n"
                 "(n=5 per cell, averaged across all 3 task classes)",
                 fontsize=10, y=1.02)
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "fig2_ablation.png")
    plt.savefig(out, dpi=160, bbox_inches="tight"); plt.close()
    print(f"  Saved: {out}"); return out

# ── Figure 3 ──────────────────────────────────────────────────────────────────
def fig3_parallelism_heatmap(summary):
    if summary:
        data = np.array([
            [summary["research_task__S1_FIFO"]["parallelism_ratio"]["mean"],
             summary["research_task__S2_HEFT"]["parallelism_ratio"]["mean"],
             summary["research_task__S3_DEADLINE"]["parallelism_ratio"]["mean"]],
            [summary["data_analysis_task__S1_FIFO"]["parallelism_ratio"]["mean"],
             summary["data_analysis_task__S2_HEFT"]["parallelism_ratio"]["mean"],
             summary["data_analysis_task__S3_DEADLINE"]["parallelism_ratio"]["mean"]],
            [summary["coding_task__S1_FIFO"]["parallelism_ratio"]["mean"],
             summary["coding_task__S2_HEFT"]["parallelism_ratio"]["mean"],
             summary["coding_task__S3_DEADLINE"]["parallelism_ratio"]["mean"]],
        ])
    else:
        data = np.array([[2.81,2.27,1.39],[2.96,2.75,2.76],[1.02,1.08,1.03]])

    fig, ax = plt.subplots(figsize=(7.5, 4.2)); fig.patch.set_facecolor("white")
    im = ax.imshow(data, cmap="YlGn", aspect="auto", vmin=0.9, vmax=3.5)
    cbar = plt.colorbar(im, ax=ax, label="Parallelism Ratio (ρ)")
    cbar.ax.tick_params(labelsize=9)
    ax.set_xticks(range(3)); ax.set_xticklabels(["S1 FIFO","S2 HEFT","S3 Deadline-Aware"], fontsize=10)
    ax.set_yticks(range(3)); ax.set_yticklabels(["T1 Research\n(k=1)","T2 Data Analysis\n(k=3)","T3 Coding\n(k=2)"], fontsize=10)
    for i in range(3):
        for j in range(3):
            val = data[i,j]; col = "white" if val > 2.0 else "black"
            ax.text(j, i, f"{val:.2f}x", ha="center", va="center",
                    fontsize=12, fontweight="bold", color=col)
    ax.text(1, 2.42, "near-sequential — limited parallel opportunity",
            ha="center", va="center", fontsize=7.5, color="#666", style="italic")
    ax.set_title("Parallelism Ratio Heatmap (ρ = estimated_seq / actual_wall_clock)\n"
                 "Note: ρ >1 for S1 reflects conservative TOOL_SPECS priors, not true parallelism",
                 fontsize=9.5, pad=10)
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "fig3_parallelism_heatmap.png")
    plt.savefig(out, dpi=160, bbox_inches="tight"); plt.close()
    print(f"  Saved: {out}"); return out

# ── Figure 4 ──────────────────────────────────────────────────────────────────
def fig4_threshold_model():
    C_s=0.4; k=3; theta_th=C_s/(k-1); theta_em=1.5
    w = np.linspace(0.05, 5.0, 500)

    fig, ax = plt.subplots(figsize=(8.5, 5.2)); fig.patch.set_facecolor("white")
    ax.plot(w, k*w,   color="#5a5a6e", linewidth=2.5, label="S1 FIFO (sequential): k·w", zorder=3)
    ax.plot(w, w+C_s, color="#2a9d7a", linewidth=2.5, label="S2 HEFT (parallel): w + C_s", zorder=3)

    ax.fill_betweenx([0,15.5], 0,        theta_th, alpha=0.10, color="#c47c20")
    ax.fill_betweenx([0,15.5], theta_th, theta_em,  alpha=0.08, color="#888888")
    ax.fill_betweenx([0,15.5], theta_em, 5.0,        alpha=0.08, color="#2a9d7a")

    ax.axvline(theta_th, color="#c47c20", linewidth=1.6, linestyle="--",
               label=f"Theoretical θ = {theta_th:.1f}s  [C_s/(k−1)]", zorder=4)
    ax.axvline(theta_em, color="#8b3a00", linewidth=1.6, linestyle=":",
               label=f"Empirical θ ≈ {theta_em}s  (measured)", zorder=4)

    # Fix: move zone boxes to lower half so they don't overlap legend (top-left)
    ax.text(0.11, 5.5, "S1 faster\n(overhead\n> gain)", ha="center", fontsize=8, color="#8b5500",
            bbox=dict(boxstyle="round,pad=0.3",facecolor="#fff8f0",edgecolor="#c47c20",linewidth=0.7,alpha=0.90))
    ax.text(0.85, 5.5, "Transition\nzone",
            ha="center", fontsize=7.5, color="#555",
            bbox=dict(boxstyle="round,pad=0.3",facecolor="#f4f4f4",edgecolor="#aaa",linewidth=0.7,alpha=0.90))
    ax.text(3.2, 5.5, "S2 faster\n(gain > overhead)",
            ha="center", fontsize=8, color="#0a5a2a",
            bbox=dict(boxstyle="round,pad=0.3",facecolor="#f0fff4",edgecolor="#2a9d7a",linewidth=0.7,alpha=0.90))

    # Backend range annotations
    ax.annotate("Groq 8b-instant\n(0.5–2s per call)",
        xy=(1.1, 2.0), ha="center", fontsize=8.5, color="#8b3a00",
        bbox=dict(boxstyle="round,pad=0.3",facecolor="#fff8f0",edgecolor="#cc7700",linewidth=0.7))
    ax.annotate("GPT-4o / Claude Sonnet\n(2–8s per call)",
        xy=(3.8, 1.2), ha="center", fontsize=8.5, color="#0a5a2a",
        bbox=dict(boxstyle="round,pad=0.3",facecolor="#f0fff4",edgecolor="#2a9d7a",linewidth=0.7))

    # Empirical evidence annotation — T3 coding at ~9s validates model
    ax.annotate("← T3 Coding backend\n   (avg 9.1s): S2 HEFT\n   faster by 5.9% ✓",
        xy=(theta_em+0.05, 3.5), xytext=(2.4, 3.8),
        fontsize=7.5, color="#0a5a2a",
        arrowprops=dict(arrowstyle="->", color="#0a5a2a", lw=0.9),
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#f0fff4",
                  edgecolor="#2a9d7a", linewidth=0.6, alpha=0.9))

    ax.set_xlabel("Individual tool call latency w (seconds)", fontsize=11)
    ax.set_ylabel("Total task completion time (seconds)", fontsize=11)
    ax.set_xlim(0.05, 5.0); ax.set_ylim(0, 15.5)
    ax.set_title(
        f"Latency Threshold Model  (k={k} parallel source nodes, C_s={C_s}s)\n"
        f"θ = C_s/(k−1) = {theta_th:.1f}s (theoretical)   vs.   θ ≈ {theta_em}s (empirical)",
        fontsize=10.5, pad=8)
    ax.legend(fontsize=8.8, loc="upper left")
    ax.grid(alpha=0.18, linewidth=0.6)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "fig4_threshold_model.png")
    plt.savefig(out, dpi=160, bbox_inches="tight"); plt.close()
    print(f"  Saved: {out}"); return out

# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\nGenerating all paper figures...\n")
    summary  = load_summary()
    ablation = load_ablation()
    fig1_latency_comparison(summary)
    fig2_ablation(ablation)
    fig3_parallelism_heatmap(summary)
    fig4_threshold_model()
    print(f"\nAll figures saved to {OUTPUT_DIR}/")
    for fname in sorted(os.listdir(OUTPUT_DIR)):
        size = os.path.getsize(os.path.join(OUTPUT_DIR, fname))
        print(f"  {fname}  ({size//1024} KB)")
    print("\nPaper figures: fig1 (main results), fig2 (ablation), fig4 (threshold model)")
    print("Supplementary: fig3 (README only)")
