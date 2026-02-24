# CLEAR Benchmark Brief (Manager Share)

Date: 2026-02-24  
Run: GAIA fixed 40 tasks x 8 repeats (`20260224T013537Z`)  
Source report: `arcgentica/output/reports/gaia_fixed40_repeat8_20260224T013537Z.json`

## Headline Scores

| Eff% | Joint | CNA | SLA% | PAS | R@8/pass@8 | CLEAR Score |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 13.12 | 0.2813 | 2643.64 | 94.69 | 0.2891 | 0.0750 (3/40) | 46.47 |

## What Each Score Tells Us (Simple)

| Metric | Plain meaning | What our score says |
| --- | --- | --- |
| Joint | How often we got both the right issue type and the right location together. | `0.2813`: about 28% joint correctness overall. |
| Eff% | How many tasks were exactly right end-to-end in a run. | `13.12%`: only a small share were exact full wins. |
| CNA | Quality delivered per dollar spent (higher is better). | `2643.64`: cost-efficiency is relatively strong. |
| SLA% | How often we finished within the time target (90s). | `94.69%`: strong timeliness. |
| PAS | How often we were correct on policy-critical items. | `0.2891`: policy-critical correctness is still low. |
| R@8/pass@8 | How many tasks succeeded exactly in all 8 repeats (consistency). | `0.0750` (`3/40`): reliability across repeats is low. |
| CLEAR Score | One combined 0-100 enterprise-readiness score across Cost, Latency, Efficacy, Assurance, Reliability. | `46.47`: mid-level overall, held back by consistency and assurance. |

## Executive Readout

1. Accuracy by itself can look acceptable (`Joint 0.2813`), but repeatability and policy-critical quality remain weak (`R@8 0.075`, `PAS 0.2891`, `Eff% 13.12`).
2. This system is currently fast and cost-aware (`SLA% 94.69`, strong `CNA`) but not yet consistently dependable.
3. This directly supports the CLEAR paper's core claim: accuracy alone is not enough for enterprise agent evaluation.

## CLEAR Paper Link

- arXiv abstract: https://arxiv.org/abs/2511.14136  
- arXiv PDF: https://arxiv.org/pdf/2511.14136
