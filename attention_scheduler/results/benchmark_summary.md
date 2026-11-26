# CityU Attention-NN Course Scheduling Benchmark Summary

- **Device:** `cuda`
- **Checkpoint:** `checkpoints/attention_scheduler.pt`
- **Runtime Architecture:** Standalone PyTorch `AttentionScheduler` served via FastMCP (`cityu-timetable-attention`) + Antigravity Agent Skill (zero external LLM API keys; offline training oracle never called at runtime).
- **Teammate CSP Adapter Hook:** Available via `--teammate-csp-module <pkg.mod:Solver>` (`ExternalCSPSolver` protocol in `src/dataset.py`).
- **Zero-Shot CRN-Invariance Check (15 unseen problems with randomized CRNs):** `100.0%` identical schedules (`max_abs_logit_diff = 0.0`, `max_score_diff = 0.0`)

## 1. In-Distribution Synthetic Test Split (N=200)

| Method | Feasibility (%) | Avg Pref Sat (%) | Exact Match (%) | Min Days-Off Met (%) | Avg Gaps (h) | Avg Latency (ms) | P95 Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Training Oracle (Exact Ref) | 100.0% | 82.25% | 100.0% | 90.4% | 1.40 | 1.77 | 4.10 |
| Attention-NN (Raw Unmasked Greedy) | 95.5% | 77.52% | 70.0% | 82.4% | 1.44 | 23.53 | 37.97 |
| Attention-NN (Conflict-Masked Greedy) | 95.5% | 77.52% | 70.0% | 82.4% | 1.44 | 22.99 | 36.27 |
| Attention-NN (Conflict-Masked Beam-3) | 98.0% | 79.48% | 73.0% | 85.6% | 1.51 | 28.42 | 45.90 |
| Random Greedy Baseline | 96.0% | 68.49% | 16.0% | 72.0% | 2.39 | 0.22 | 0.34 |

## 2. Zero-Shot Unseen-Courses + Shuffled-CRNs Test Split (N=200)

| Method | Feasibility (%) | Avg Pref Sat (%) | Exact Match (%) | Min Days-Off Met (%) | Avg Gaps (h) | Avg Latency (ms) | P95 Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Training Oracle (Exact Ref) | 100.0% | 82.86% | 100.0% | 90.8% | 1.49 | 2.27 | 5.69 |
| Attention-NN (Raw Unmasked Greedy) | 96.0% | 78.02% | 67.0% | 84.4% | 1.73 | 23.85 | 37.57 |
| Attention-NN (Conflict-Masked Greedy) | 96.0% | 78.02% | 67.0% | 84.4% | 1.73 | 23.44 | 36.05 |
| Attention-NN (Conflict-Masked Beam-3) | 96.5% | 78.47% | 66.0% | 85.1% | 1.72 | 30.13 | 49.85 |
| Random Greedy Baseline | 95.0% | 69.32% | 16.0% | 73.8% | 2.57 | 0.22 | 0.32 |

## 3. Realistic CityU Student Profiles (Structured Skill Preferences -> Attention-NN)

| Profile | Slots | Training Oracle Ref (%) | Attn Raw Feas / Sat | Attn Masked Greedy Feas / Sat | Attn Masked Beam-3 Feas / Sat | Beam-3 Free Days | Beam-3 Latency (ms) | After Feedback Sat (%) | MCP Tool Verified |
|---|---:|---:|---|---|---|---|---:|---:|---|
| `cs_year4_real_anon` | 3 | 94.1% | Yes / 94.1% | Yes / 94.1% | Yes / 94.1% | 3 | 36.63 | 97.4% | Yes |
| `cs_year1_semB_syn` | 6 | 80.8% | Yes / 71.4% | Yes / 71.4% | Yes / 71.4% | 1 | 40.84 | 71.4% | Yes |
| `cs_year2_semB_syn` | 5 | 86.8% | Yes / 86.8% | Yes / 86.8% | Yes / 86.8% | 3 | 47.86 | 84.2% | Yes |
| `cs_year3_semB_syn` | 5 | 87.5% | Yes / 82.8% | Yes / 82.8% | Yes / 82.5% | 2 | 50.03 | 82.8% | Yes |

## 4. Conflict-Aware Attention Analysis

- Analyzed problem with `20` candidate sections and `57` cross-slot time-conflict pairs.
- Mean head-averaged attention weight: **Conflicting pairs = `0.04120`**, **Same-slot competitors = `0.04742`**, **Compatible cross-slot pairs = `0.06449`**.

## 5. Generated Artifacts

- `results/benchmark_summary.json`
- `results/benchmark_summary.md`
- `results/fig_benchmark_comparison.png`
- `results/fig_timetable_heatmap.png`
- `results/fig_attention_weights.png`
