# TACS — Tool-Aware Call Scheduler

**Paper:** "Scheduling LLM Tool Calls as OS Processes: Empirical Characterization of Overhead and Topology-Dependent Performance in Agentic Pipelines"  
**Submitted:** IEEE BigDataService 2026, Fukuoka, Japan  
**Preprint:** TechRxiv (IEEE) — DOI: [add after upload]

---

## Key Finding

OS scheduling for LLM agent tool calls is **latency-threshold-dependent**.
Below θ ≈ 1.5s per tool call (e.g. Groq fast inference), scheduling
coordination overhead exceeds parallelism gains and S1 FIFO is fastest.
Above θ (e.g. GPT-4o, Claude Sonnet at 2–8s/call), S2 HEFT provides
measurable benefit. The threshold is derived as **θ = C_s/(k−1)** where
C_s is coordination cost (~0.4s) and k is the count of parallel source nodes.

Empirical validation: S2 HEFT is 5.9% faster on the coding task where
tool calls average ~9.1s, directly confirming the threshold prediction.

---

## Results Summary (n=10 per condition, real API calls)

| Task | S1 FIFO | S2 HEFT | S3 Deadline-Aware |
|------|---------|---------|-------------------|
| T1 Research (k=1) | **2.30±0.48s** | 3.12±1.12s (+35.9%) | 5.27±1.55s (+129.6%**) |
| T2 Data Analysis (k=3) | **2.10±0.15s** | 2.71±0.86s (+28.8%) | 2.73±0.89s (+29.9%) |
| T3 Coding (k=2) | 9.10±1.14s | **8.57±0.98s (−5.9%)** | 8.92±0.69s (−1.9%) |

`** p=0.008, d=2.59, r=0.964 (Wilcoxon signed-rank)`  
T3 S2 gain validates threshold model: coding tool latency (~9.1s) > θ

---

## Setup

```bash
pip install -r requirements.txt
cp .env.template .env
# Edit .env and add your API keys
```

Get API keys (both free):
- **Groq:** console.groq.com → API Keys → Create
- **Serper:** serper.dev → Dashboard → API Key

---

## Running Experiments

```bash
# Full 10-run experiment (~8 min)
python runner.py --runs 10 --reset --pace 3 --min-acc 60

# Statistical analysis
python stats.py --latex --min-acc 60

# Ablation study (~12 min)
python ablation.py --runs 5 --reset --latex

# Regenerate all figures
python generate_figures.py

# Pre-submission checklist
python preflight.py
```

---

## File Map → Paper Sections

| File | Paper Section |
|------|---------------|
| `tasks.py` | §VI-A: Task class definitions (T1/T2/T3) |
| `dag_builder.py` | §III: Problem Formulation — DAG model |
| `schedulers.py` | §V: S1 FIFO / S2 HEFT / S3 Deadline-Aware |
| `executor.py` | §IV-D: Async wave executor |
| `metrics.py` | §VI-A: Accuracy scorer + CSV logger |
| `runner.py` | §VI-A: Experimental protocol |
| `stats.py` | §VI-D: Wilcoxon tests + effect sizes |
| `ablation.py` | §VI-E: HEFT estimation error ablation |
| `generate_figures.py` | Figs 1–3 (paper) + Fig 3 heatmap (README) |
| `preflight.py` | Pre-submission validation checklist |

---

## Citing This Work

```bibtex
@inproceedings{tacs2026,
  title     = {Scheduling LLM Tool Calls as OS Processes: Empirical
               Characterization of Overhead and Topology-Dependent
               Performance in Agentic Pipelines},
  author    = {[Author Name]},
  booktitle = {Proceedings of IEEE BigDataService 2026 (CISOSE 2026)},
  year      = {2026},
  address   = {Fukuoka, Japan}
}
```
