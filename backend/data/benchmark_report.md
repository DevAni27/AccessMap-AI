# Benchmark: 20 benchmark places

## What each agent adds (ablation)

| Evidence used | Places with a score | Features settled per place | Mean confidence | Scores moved |
|---|---|---|---|---|
| Map tags only (OpenStreetMap) | 1/20 | 0.1 | 1.2% | - |
| + web text (text model) | 14/20 | 1.8 | 17.9% | 16 |
| + photos (photo model) | 14/20 | 1.9 | 18.4% | 3 |
| + visitor reports | 14/20 | 1.9 | 18.4% | 0 |

## Speed per agent (seconds)

| Agent | Runs | Median | Max |
|---|---|---|---|
| Web evidence retrieval | 20 | 0.06 | 0.17 |
| Image analysis | 20 | 11.76 | 70.94 |
| Text analysis | 20 | 1.48 | 14.92 |
| Evidence fusion & scoring | 20 | 0.0 | 0.0 |
| Guideline RAG | 20 | 2.62 | 11.17 |
| Recommendation | 13 | 0.56 | 0.68 |

Re-scored from the stored observations of each place's latest assessment. Evidence retrieval time is near 0 when an assessment reused stored evidence.
