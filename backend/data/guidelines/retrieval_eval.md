# Guideline retrieval evaluation

30 questions (3 per feature) over all 294 clauses, no section routing. Relevant = a clause from the sections that govern the feature (the guideline's own table of contents).

| Method | Precision@3 | MRR |
|---|---|---|
| BM25 only | 0.64 | 0.78 |
| Embeddings only (MiniLM + pgvector) | 0.62 | 0.77 |
| Hybrid (BM25 + embeddings, RRF) | 0.72 | 0.86 |
| Hybrid + cross-encoder re-ranking | 0.63 | 0.88 |

In the app, retrieval is also restricted to the governing sections first (routing), so these numbers are the harder, unrouted case.
