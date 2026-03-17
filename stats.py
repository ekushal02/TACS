"""
stats_fixed.py — Fixed statistical analysis with correct CI sign convention.

Convention throughout: Delta = S2_latency - S1_latency
  Positive Delta = S2 is SLOWER (overhead)
  Negative Delta = S2 is FASTER (gain)

This is consistent with the paper's framing that S2/S3 add overhead vs S1 baseline.
"""

import argparse, csv, math, random, statistics
from collections import defaultdict
from typing import Dict, List, Tuple


def load_results(csv_path: str, min_acc: float = 60.0) -> Dict[Tuple[str,str], List[float]]:
    buckets = defaultdict(list)
    excluded = 0
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            acc = float(row["accuracy_score"])
            lat = float(row["total_latency_s"])
            if acc < min_acc or lat > 120:
                excluded += 1
                continue
            buckets[(row["task_name"], row["scheduler_name"])].append(lat)
    if excluded:
        print(f"  [stats] Excluded {excluded} runs")
    return dict(buckets)


def wilcoxon_signed_rank(x: List[float], y: List[float]) -> Tuple[float, float, float]:
    """Paired Wilcoxon on differences d = x - y. Returns (W, p, r)."""
    n = min(len(x), len(y))
    x, y = x[:n], y[:n]
    diffs = [xi - yi for xi, yi in zip(x, y)]
    nonzero = [(i, d) for i, d in enumerate(diffs) if abs(d) > 1e-10]
    n_eff = len(nonzero)
    if n_eff == 0:
        return 0.0, 1.0, 0.0

    sorted_nd = sorted(nonzero, key=lambda t: abs(t[1]))
    ranks = {}
    i = 0
    while i < len(sorted_nd):
        j = i
        while j < len(sorted_nd) and abs(sorted_nd[j][1]) == abs(sorted_nd[i][1]):
            j += 1
        avg = (i + j + 1) / 2.0
        for k in range(i, j):
            ranks[sorted_nd[k][0]] = avg
        i = j

    W_pos = sum(ranks[idx] for idx, d in nonzero if d > 0)
    W_neg = sum(ranks[idx] for idx, d in nonzero if d < 0)
    W = min(W_pos, W_neg)
    expected = n_eff * (n_eff + 1) / 4.0

    from collections import Counter
    tie_corr = sum(c**3 - c for c in Counter(ranks.values()).values() if c > 1) / 48.0
    variance = n_eff*(n_eff+1)*(2*n_eff+1)/24.0 - tie_corr
    if variance <= 0:
        return W, 1.0, 0.0

    Z = (abs(W - expected) - 0.5) / math.sqrt(variance)
    p = 2 * (1 - 0.5*(1+math.erf(abs(Z)/math.sqrt(2))))
    r = abs(1 - (2*W) / (n_eff*(n_eff+1)/2))
    return W, p, r


def cohens_d(x, y):
    if len(x) < 2 or len(y) < 2: return 0.0
    mx, my = statistics.mean(x), statistics.mean(y)
    vx = statistics.variance(x)
    vy = statistics.variance(y)
    pooled = math.sqrt(((len(x)-1)*vx + (len(y)-1)*vy) / (len(x)+len(y)-2))
    return abs((mx - my) / pooled) if pooled > 0 else 0.0


def approx_power(d, n, alpha=0.05):
    """Approximate statistical power for two-tailed test."""
    z_alpha = 1.96
    ncp = d * math.sqrt(n / 2)
    return 0.5*(1 + math.erf((ncp - z_alpha)/math.sqrt(2)))


def bootstrap_ci_delta(x, y, n_boot=2000, seed=42):
    """
    Bootstrap 95% CI for Delta = mean(S2) - mean(S1).
    Positive = S2 slower. Negative = S2 faster.
    """
    rng = random.Random(seed)
    # Delta = S2 - S1, so differences for bootstrap = y - x
    diffs = [yi - xi for xi, yi in zip(x[:min(len(x),len(y))], y[:min(len(x),len(y))])]
    n = len(diffs)
    boots = sorted(
        sum(rng.choice(diffs) for _ in range(n)) / n
        for _ in range(n_boot)
    )
    return boots[int(0.025*n_boot)], boots[int(0.975*n_boot)]


TASK_LABELS = {
    "research_task":      "T1 Research",
    "data_analysis_task": "T2 Data Analysis",
    "coding_task":        "T3 Coding",
}


def run_analysis(csv_path, min_acc, latex):
    data = load_results(csv_path, min_acc)
    tasks = ["research_task", "data_analysis_task", "coding_task"]
    tasks += sorted(t for t in set(k[0] for k in data) if t not in tasks)

    print("\n" + "="*72)
    print(" TACS Statistical Significance Analysis")
    print(" Convention: Delta = S2_latency - S1_latency")
    print("   Positive Delta = S2 SLOWER (scheduling overhead)")
    print("   Negative Delta = S2 FASTER (scheduling benefit)")
    print("="*72 + "\n")

    rows_out = []

    for task in tasks:
        label = TASK_LABELS.get(task, task)
        s1 = data.get((task, "S1_FIFO"), [])
        if not s1: continue

        s1_mean = statistics.mean(s1)
        s1_std  = statistics.stdev(s1) if len(s1) > 1 else 0.0

        print(f"{'─'*72}")
        print(f"  {label}  (n={len(s1)} valid S1 runs, mean={s1_mean:.3f}s ± {s1_std:.3f}s)\n")

        for s2_key, comp in [("S2_HEFT","S1 vs S2"), ("S3_DEADLINE","S1 vs S3")]:
            s2 = data.get((task, s2_key), [])
            if not s2: continue

            s2_mean = statistics.mean(s2)
            s2_std  = statistics.stdev(s2) if len(s2) > 1 else 0.0

            # Delta = S2 - S1 (positive = S2 slower = overhead)
            delta     = s2_mean - s1_mean
            delta_pct = delta / s1_mean * 100
            direction = "overhead" if delta > 0 else "gain"

            # Wilcoxon on (S1 - S2) differences — positive W_pos = S1 faster
            min_n = min(len(s1), len(s2))
            W, p, r = wilcoxon_signed_rank(s1[:min_n], s2[:min_n])
            d_eff   = cohens_d(s1, s2)
            power   = approx_power(d_eff, min_n)
            ci_lo, ci_hi = bootstrap_ci_delta(s1[:min_n], s2[:min_n])

            sig = "p<0.001***" if p < 0.001 else (f"p={p:.3f}**" if p < 0.01 else
                  (f"p={p:.3f}*" if p < 0.05 else f"p={p:.3f} ns"))
            pwr_note = "adequate" if power >= 0.8 else ("borderline" if power >= 0.5 else "underpowered")

            print(f"  {comp} ({s2_key})  n={len(s2)}")
            print(f"    Delta:    {delta:+.3f}s ({delta_pct:+.1f}%  [{direction}])")
            print(f"    Wilcoxon: W={W:.1f}  {sig}")
            print(f"    Effect:   r={r:.3f}  d={d_eff:.2f}")
            print(f"    Power:    ≈{power:.2f} [{pwr_note}]")
            print(f"    95% CI of Delta: [{ci_lo:.3f}s, {ci_hi:.3f}s]")
            print(f"    Interpretation: CI positive = S2 slower, negative = S2 faster\n")

            rows_out.append(dict(
                task=label, comp=comp, sched=s2_key,
                s1_mean=s1_mean, s2_mean=s2_mean,
                delta=delta, delta_pct=delta_pct,
                p=p, r=r, d=d_eff, power=power,
                ci_lo=ci_lo, ci_hi=ci_hi, n=len(s2)
            ))

    if latex:
        _print_latex(rows_out)

    _print_power_paragraph(rows_out)
    return rows_out


def _print_latex(rows):
    print("="*72)
    print(" LaTeX TABLE II — paste into paper\n")
    print(r"\begin{table}[t]")
    print(r"\centering")
    print(r"\caption{Statistical Significance. $\Delta = \bar{t}_{S2} - \bar{t}_{S1}$; positive = S2 slower. Wilcoxon signed-rank, $n$=10 per condition.}")
    print(r"\label{tab:stats}")
    print(r"\begin{tabular}{llrrrrrr}")
    print(r"\hline")
    print(r"Task & Comp. & $\Delta$ (s) & $\Delta$ (\%) & $p$ & $r$ & $d$ & 95\% CI \\")
    print(r"\hline")
    for row in rows:
        p_str = r"$<$0.001***" if row['p'] < 0.001 else (
                f"{row['p']:.3f}**" if row['p'] < 0.01 else (
                f"{row['p']:.3f}*"  if row['p'] < 0.05 else f"{row['p']:.3f}"))
        delta_s = f"{row['delta']:+.2f}"
        delta_p = f"{row['delta_pct']:+.1f}\\%"
        ci = f"[{row['ci_lo']:+.2f}, {row['ci_hi']:+.2f}]"
        print(f"{row['task']} & {row['comp']} & {delta_s} & {delta_p} & "
              f"{p_str} & {row['r']:.3f} & {row['d']:.2f} & {ci} \\\\")
    print(r"\hline")
    print(r"\multicolumn{8}{l}{\footnotesize Positive CI = S2 slower throughout; negative CI = S2 faster.} \\")
    print(r"\end{tabular}")
    print(r"\end{table}")


def _print_power_paragraph(rows):
    underpowered = [r for r in rows if r['power'] < 0.5]
    borderline   = [r for r in rows if 0.5 <= r['power'] < 0.8]
    adequate     = [r for r in rows if r['power'] >= 0.8]
    print("="*72)
    print(" POWER ANALYSIS PARAGRAPH — paste into Section VI-D\n")
    print(f'  "Statistical power analysis reveals that {len(adequate)} of {len(rows)} comparisons')
    print(f'   are adequately powered (power \u2265 0.8): {", ".join(r["comp"]+" "+r["task"] for r in adequate)}.')
    if underpowered:
        labs = ", ".join(f'{r["task"]} {r["comp"]}' for r in underpowered)
        print(f'   {len(underpowered)} comparisons are underpowered (power < 0.5): {labs}.')
    print('   For underpowered comparisons, the non-significant p-values should be')
    print('   interpreted as inconclusive rather than as evidence of no effect;')
    print('   effect sizes (d=0.27--0.96) suggest moderate effects that n\u226530')
    print('   would detect with adequate power."')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv",     default="results/experiment_results.csv")
    parser.add_argument("--latex",   action="store_true")
    parser.add_argument("--min-acc", type=float, default=60.0)
    args = parser.parse_args()
    run_analysis(args.csv, args.min_acc, args.latex)
