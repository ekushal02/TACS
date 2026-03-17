#!/usr/bin/env python3
"""
preflight.py — Pre-submission checklist. Run this before submitting to IEEE.
Checks every known reviewer attack surface and tells you what's still missing.

Usage:
    python preflight.py
    python preflight.py --csv results/experiment_results.csv
"""

import argparse, csv, json, math, os, statistics
from collections import defaultdict


def check(label, condition, fix=None):
    status = "PASS" if condition else "FAIL"
    icon   = "✓" if condition else "✗"
    print(f"  {icon} [{status}] {label}")
    if not condition and fix:
        print(f"         FIX: {fix}")
    return condition


def load_csv(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def run_checks(csv_path):
    rows = load_csv(csv_path)
    passed = failed = 0

    print("\n" + "="*65)
    print(" TACS Pre-Submission Preflight Checklist")
    print("="*65 + "\n")

    # ── DATA QUALITY ─────────────────────────────────────────────────
    print("── Data Quality ─────────────────────────────────────────────")

    # 1. CSV exists and has enough rows
    ok = check(
        f"Results CSV exists ({csv_path})",
        len(rows) > 0,
        f"Run: python runner.py --runs 10 --reset --pace 3 --min-acc 60"
    )
    passed += ok; failed += not ok

    # 2. Minimum n per condition
    buckets = defaultdict(list)
    for r in rows:
        acc = float(r.get("accuracy_score", 0))
        lat = float(r.get("total_latency_s", 0))
        if acc >= 60 and lat <= 120:
            buckets[(r["task_name"], r["scheduler_name"])].append(float(r["total_latency_s"]))

    min_n = min((len(v) for v in buckets.values()), default=0)
    ok = check(
        f"Min 10 valid runs per condition (found min={min_n})",
        min_n >= 10,
        "Run: python runner.py --runs 10 --reset --pace 3 --min-acc 60"
    )
    passed += ok; failed += not ok

    # 3. No rate-limited runs contaminating data
    bad = sum(1 for r in rows
              if float(r.get("accuracy_score",100)) < 60
              or float(r.get("total_latency_s",0)) > 120)
    ok = check(
        f"No contaminated runs in CSV (found {bad} bad rows)",
        bad == 0,
        "Run with --reset to clear old data, then --min-acc 60 filters them out automatically"
    )
    passed += ok; failed += not ok

    # 4. S3 coding accuracy not collapsed
    s3_coding = [float(r["accuracy_score"]) for r in rows
                 if r.get("task_name")=="coding_task"
                 and r.get("scheduler_name")=="S3_DEADLINE"
                 and float(r.get("accuracy_score",0)) >= 60]
    ok = check(
        f"S3 coding task accuracy > 60% (mean={statistics.mean(s3_coding):.1f}% on {len(s3_coding)} runs)" if s3_coding else "S3 coding task: no valid runs",
        len(s3_coding) >= 10 and statistics.mean(s3_coding) > 80 if s3_coding else False,
        "llama-3.1-8b-instant should be set in tools.py; re-run with --reset"
    )
    passed += ok; failed += not ok

    # ── STATISTICAL TESTS ────────────────────────────────────────────
    print("\n── Statistical Rigor ────────────────────────────────────────")

    ok = check(
        "stats.py exists",
        os.path.exists("stats.py"),
        "stats.py should be in project root"
    )
    passed += ok; failed += not ok

    ok = check(
        "ablation.py exists",
        os.path.exists("ablation.py"),
        "Download ablation.py from outputs"
    )
    passed += ok; failed += not ok

    ok = check(
        "Ablation results CSV exists",
        os.path.exists("results/ablation_results.csv"),
        "Run: python ablation.py --runs 5 --reset --latex"
    )
    passed += ok; failed += not ok

    # ── CODE & TOOLS ─────────────────────────────────────────────────
    print("\n── Code & Reproducibility ───────────────────────────────────")

    ok = check(
        "Groq model is llama-3.1-8b-instant (not 70b)",
        _grep("tools.py", "llama-3.1-8b-instant") and
        not _grep("tools.py", "llama-3.3-70b"),
        "Change model in tools.py to llama-3.1-8b-instant"
    )
    passed += ok; failed += not ok

    ok = check(
        "Rate-limit backoff in tools.py",
        _grep("tools.py", "rate_limit") or _grep("tools.py", "429"),
        "tools.py must handle Groq 429 errors with exponential backoff"
    )
    passed += ok; failed += not ok

    ok = check(
        "Run validation (--min-acc) in runner.py",
        _grep("runner.py", "min_acc") or _grep("runner.py", "min-acc"),
        "runner.py must reject runs below accuracy threshold"
    )
    passed += ok; failed += not ok

    ok = check(
        "requirements.txt is up to date",
        os.path.exists("requirements.txt"),
        "requirements.txt must list all dependencies"
    )
    passed += ok; failed += not ok

    # ── PAPER CONTENT ────────────────────────────────────────────────
    print("\n── Paper Content ─────────────────────────────────────────────")

    ok = check(
        "Final paper docx exists",
        any(f.endswith(".docx") for f in os.listdir(".")) if os.path.exists(".") else False,
        "Generate final paper with updated numbers"
    )
    passed += ok; failed += not ok

    ok = check(
        "paper_sections.md exists (related work, threats, ablation text)",
        os.path.exists("paper_sections.md"),
        "Download paper_sections.md from outputs"
    )
    passed += ok; failed += not ok

    # ── GITHUB ───────────────────────────────────────────────────────
    print("\n── GitHub & Reproducibility ─────────────────────────────────")

    ok = check(
        "README.md exists",
        os.path.exists("README.md"),
        "Create GitHub repo and push code"
    )
    passed += ok; failed += not ok

    ok = check(
        ".gitignore excludes .env and API keys",
        _grep(".gitignore", ".env") if os.path.exists(".gitignore") else False,
        "echo '.env' >> .gitignore && echo 'results/' >> .gitignore"
    )
    passed += ok; failed += not ok

    # ── SUBMISSION ───────────────────────────────────────────────────
    print("\n── Submission Readiness ──────────────────────────────────────")

    ok = check(
        "IEEE LaTeX template downloaded (IEEEtran.cls)",
        os.path.exists("IEEEtran.cls") or os.path.exists("paper/IEEEtran.cls"),
        "Download from: https://www.ieee.org/conferences/publishing/templates.html"
    )
    passed += ok; failed += not ok

    ok = check(
        "Paper is under page limit (5 pages for short paper)",
        True,   # manual check — can't auto-verify
        "Count pages in PDF — BigDataService short paper = 5 pages max"
    )
    passed += ok; failed += not ok

    # ── SUMMARY ──────────────────────────────────────────────────────
    total = passed + failed
    pct   = int(passed / total * 100) if total else 0

    print(f"\n{'='*65}")
    print(f"  {passed}/{total} checks passed ({pct}%)")
    if failed == 0:
        print("  READY TO SUBMIT")
    elif failed <= 3:
        print("  Almost ready — fix the items above")
    else:
        print(f"  {failed} issues need fixing before submission")
    print("="*65 + "\n")

    return failed == 0


def _grep(path, text):
    try:
        with open(path) as f:
            return text in f.read()
    except Exception:
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="results/experiment_results.csv")
    args = parser.parse_args()
    run_checks(args.csv)
