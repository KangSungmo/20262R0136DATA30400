Executed copies (with cell outputs) of the notebooks that produced the CE checkpoint's lineage, as run on SageMaker.
Their code cells are identical to the notebooks in `phase2_finetuned_rerank/base_ce_notebooks/` except for environment setup lines
(`nvidia-smi`, `pip install transformers datasets faiss-cpu`). Order: ColBERT_MultiAspect -> Additional_Training ->
Additional_Training_Epoch_5_6 -> ModernBERT_Cross_Training_PairLoss (CE epoch_02).
