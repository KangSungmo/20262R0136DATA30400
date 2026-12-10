# DATA304 final project: review -> product matching

Given five reviews of an unknown product, rank the 50,000 catalog products (Recall@10).

Final system (`v2/`): BM25 + fine-tuned ModernBERT bi-encoder (BE) -> fused top-50 -> fine-tuned ModernBERT
cross-encoder (CE) -> final fusion with inverted softmax over the query set -> review-date (era) rerank.

* Reproduce / run on a new query file: [REPRODUCE.md](REPRODUCE.md)
* Pipeline details: [v2/README.md](v2/README.md)
* Earlier ColBERT experiments and CE training: the notebooks in this directory
