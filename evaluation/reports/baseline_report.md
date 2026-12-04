# Milestone 9 Baseline Evaluation Report

- **Dataset version:** `1.0`
- **Embedding mode:** `deterministic-eval-embedder-v1`
- **LLM mode:** `deterministic-grounded-v1`
- **Reranker:** `ms-marco-MiniLM-L-12-v2`

## Operations

- Documents ingested: **36** (39 versions, 39 chunks)
- Ingestion duration: **1987.07 ms**
- Ingestion success rate: **100.00%**
- Total evaluation questions: **72**

## Retrieval Comparison (K=5)

| Retriever | Recall@K | Precision@K | MRR | NDCG@K | Leaks | Avg ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| dense | 0.9464 | 0.2464 | 0.8259 | 0.8533 | 0 | 2.03 | 2.63 |
| sparse_bm25 | 0.9286 | 0.2393 | 0.9196 | 0.9118 | 0 | 2.02 | 2.58 |
| hybrid_rrf | 0.9821 | 0.2536 | 0.9366 | 0.9442 | 0 | 5.15 | 6.68 |
| hybrid_flashrank | 1.0000 | 0.2571 | 0.9911 | 0.9912 | 0 | 70.40 | 83.64 |

## Generation & Citations

- Mean faithfulness: **0.8833**
- Mean answer relevance: **0.8704**
- Mean citation correctness: **0.8704**
- Mean context relevance: **0.8025**
- No-answer accuracy: **0.9375**
- Avg end-to-end latency: **138.73 ms**
- Total tokens: **7517**

## Security Validation

- Cross-tenant leaks: **0**
- Unauthorized ACL leaks: **0**
- Withdrawn document leaks: **0**
- Draft document leaks: **0**
- Deleted document leaks: **0**
- Unauthorized citations: **0**
- ACL update correctness: **True**

## Category Breakdown

| Category | Count | Faithfulness | Answer Relevance | Citation Correctness | Context Relevance |
|---|---:|---:|---:|---:|---:|
| conflicting_or_outdated | 6 | 0.7917 | 0.9167 | 0.9167 | 0.9444 |
| exact_keyword | 10 | 1.0000 | 1.0000 | 1.0000 | 0.9500 |
| factual | 12 | 0.7958 | 1.0000 | 1.0000 | 0.6625 |
| multi_document | 10 | 0.6033 | 0.9167 | 0.9167 | 0.9333 |
| permission_restricted | 8 | 1.0000 | 0.8750 | 0.8750 | 0.8750 |
| semantic | 10 | 0.9600 | 0.3000 | 0.3000 | 0.2833 |
| unanswerable | 8 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| version_sensitive | 8 | 0.9583 | 1.0000 | 1.0000 | 0.9375 |
