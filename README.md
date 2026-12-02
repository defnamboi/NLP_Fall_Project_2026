# NLP Project 2026: GPT-2 for English Natural Language Inference (Group 11)

SUTD 50.040 NLP, Fall 2026, default final project. We implement GPT-2 and AdamW from scratch, fine-tune the official pretrained GPT-2 small weights for English NLI (XNLI), and investigate whether parameter-efficient fine-tuning can cut training cost without losing accuracy.

NLI labels: `0` = entailment, `1` = contradiction, `2` = neutral. Classification is cast as next-token prediction: the model reads `Premise: … Hypothesis: … Label:` and generates a single label token.

**Team:** Nguyen Thanh Nam, Skipper Zhen-He Smahon, Ojasvi Ranee Nundah, Goh Pei Ning Shanice, Que Xin Xuan.

---

## Repository layout

| Path | Contents |
|---|---|
| `default_final_project.ipynb` | Tasks 1 and 2 (starter notebook, completed), plus the starter's multilingual cross-lingual analysis |
| `config.py`, `utils.py`, `optimizer_test.npy` | Shared starter code and the AdamW reference weights used by the checks |
| `build_it_break_it - build_it_break_it.csv.csv` | Our Build-it-Break-it test cases |
| `task3/` | Task 3 (efficient fine-tuning): notebook, model, utilities, tests, requirements |

---

## Task 1: GPT-2 implementation and toy pretraining

Completed the components left empty in the starter code:

- `CausalSelfAttention.attention`: scaled dot-product attention with a causal mask and padding mask, softmax, attention dropout, and head merging.
- `GPT2Layer` (`add`, `forward`): pre-LayerNorm Transformer block with residual connections.
- `GPT2Model.embed` and `hidden_state_to_token`: token plus position embeddings, and weight-tied output projection.
- `AdamW.step`: first and second moments, bias correction, and decoupled weight decay.

**Verification:** our model's hidden states match HuggingFace's `GPT2Model` with identical weights (including padded inputs), and our AdamW matches the reference weights in `optimizer_test.npy`.

**Toy pretraining:** a small GPT-2 (hidden 128, 2 layers, 4 heads, max length 128) trained on the supplied OpenWebText subset (`pretrain.txt`, 5,778 examples) with batch size 4, 3 epochs, learning rate 1e-3, weight decay 1e-4. Training loss fell from 10.86 (about ln 50,257, a uniform guess) to a cumulative average of 6.53 over 4,335 steps, confirming that the model, optimiser and loop learn together.

---

## Task 2: English NLI fine-tuning

- Implemented greedy text generation (`generate_gpt2`). Official GPT-2 gives fluent continuations; the toy model only produces frequent-word fragments, showing that fluency comes from large-scale pretraining.
- Fine-tuned official pretrained GPT-2 (124M parameters) on the English XNLI data (392,702 train / 2,490 validation / 5,010 test). The loss is computed on the label token only, so no classification head is needed; at test time one token is generated and anything outside {0, 1, 2} counts as wrong.
- Baseline: batch size 4, 1 epoch, learning rate 5e-5, weight decay 0.01. Result: **80.08% validation, 79.34% test accuracy** (training time about 2h29m).
- Zero-shot transfer of the English model to the other 14 XNLI languages stays near chance for non-Latin scripts. Accuracy is strongly negatively correlated with tokenizer fertility (Spearman rho = -0.92); this analysis is in the report appendix.
- **Build-it-Break-it:** we contributed 20 English test cases (9 entailment, 7 contradiction, 4 neutral) targeting quantifiers and exceptions, negation, argument swaps, temporal and world knowledge, and lexical near-misses.

---

## Task 3: Parameter-efficient fine-tuning (custom extension)

**Question:** can GPT-2 keep its NLI accuracy while updating far fewer parameters? Compared on identical settings (same data, prompt, one epoch, batch size 4, max length 256, seed 42, one NVIDIA RTX 4000 Ada):

- **Full fine-tuning** (124.4M trainable parameters)
- **Partial freezing:** only the first 3 or only the last 3 of the 12 blocks (21.3M each)
- **LoRA** on the query and value projections, rank 4 and 8 (0.15M and 0.29M)
- **Follow-up:** full, the selected freezing method and the selected LoRA retrained on a fixed 10% subset

Choices (checkpoint, freezing method, LoRA rank, LoRA learning rate) were made on the validation set only; the test set was opened once at the end.

### Results (10% of the training data)

A quick trial on a fixed, label-stratified 10% subset (39,269 examples), run before the full dataset to compare the methods and to choose the LoRA learning rate. Full fine-tuning and the first 3 blocks (picked on validation) use 5e-5 while LoRA is shown at both learning rates.

| Method | LR | Test acc. | Val. acc. | Trainable params | Train time | Peak GPU |
|---|---|---|---|---|---|---|
| **Full fine-tuning** | 5e-5 | **73.97** | 73.61 | 124.4M | 8.5 min | 2.54 GB |
| First 3 blocks | 5e-5 | 68.68 | 69.84 | 21.3M | 3.4 min | 1.42 GB |
| LoRA r=4 | 5e-5 | 62.65 | 61.85 | 147K (0.12%) | 2.9 min | 1.22 GB |
| LoRA r=4 | 4.5e-4 | 72.06 | 73.90 | 147K (0.12%) | 2.9 min | 1.22 GB |
| LoRA r=8 | 5e-5 | 65.65 | 65.42 | 295K (0.24%) | 3.2 min | 1.22 GB |
| LoRA r=8 | 4.5e-4 | 73.37 | 73.21 | 295K (0.24%) | 2.9 min | 1.22 GB |

### Results (full training data)

| Method | LR | Test acc. | Val. acc. | Trainable params | Train time | Peak GPU |
|---|---|---|---|---|---|---|
| **LoRA r=4** | 4.5e-4 | **79.18** | 78.84 | 147K (0.12%) | 29 min | 1.22 GB |
| LoRA r=4 | 5e-5 | 75.35 | 75.18 | 147K (0.12%) | 31 min | 1.22 GB |
| LoRA r=8 | 4.5e-4 | 78.00 | 78.63 | 295K (0.24%) | 29 min | 1.23 GB |
| LoRA r=8 | 5e-5 | 77.41 | 76.71 | 295K (0.24%) | 32 min | 1.22 GB |
| Full fine-tuning | 5e-5 | 77.92 | 79.40 | 124.4M | 85 min | 2.54 GB |
| Last 3 blocks | 5e-5 | 77.27 | 76.43 | 21.3M | **25 min** | **0.91 GB** |
| First 3 blocks | 5e-5 | 75.71 | 76.83 | 21.3M | 34 min | 1.42 GB |

### Findings

1. **LoRA needs a higher learning rate.** At the shared 5e-5 it under-fits. A search on the 10% subset (5e-5 to 1e-3) selected 4.5e-4, which raised LoRA r=4 from 75.35% to 79.18% test accuracy (+3.8 points, McNemar p < 0.001).
2. **Tuned LoRA matches full fine-tuning** with about 840x fewer trainable parameters, about a third of the training time and half the peak memory. The +1.3 point edge over full fine-tuning is borderline (p = 0.023, one seed); it is safest to claim "matches", not "beats".
3. **Last 3 blocks beat first 3** at equal parameter count (+1.6 points, p = 0.01) and are the cheapest method overall. Updating early blocks still requires backpropagating through all 12.
4. **Rank 4 is enough on the full data:** rank 8 adds parameters without extra accuracy (78.00 vs 79.18 test). On the 10% subset rank 8 is ahead on test (73.37 vs 72.06) but behind on validation (73.21 vs 73.90), so the two are within noise.
5. **Full fine-tuning loses the least with 10% of the data** (-3.95 points), with tuned LoRA r=8 close behind (-4.63); first 3 blocks and LoRA r=4 lose about 7. The 10% runs also get 10x fewer updates, so the drop mixes less data with less training.
6. **Neutral is the hardest label;** the main confusions are entailment to neutral and neutral to contradiction.

**Limitations:** single seed; only LoRA's learning rate was tuned (on the 10% subset); validation and test disagree on close calls because the 2,490-example validation set is small; float32 and batch size 4 were inherited from Task 2.

Per-label results, confusion matrices and the full analysis are in the final report; the results above come from `task3/task3_experiments.ipynb` (summary tables are written to `task3/task3_outputs/experiment_v1/`). The two LoRA r=8 10% test accuracies were evaluated afterwards with the notebook's `final_test` function and are not part of its section 9 output.

### Reproducing Task 3

1. Python 3.10+ with a CUDA build of PyTorch, then `pip install -r task3/requirements-task3.txt` (pins `huggingface_hub<1.0`, required by transformers 4.x).
2. Extract the supplied archives so that `XNLI-MT-1.0/` and `XNLI-1.0/` sit in the project root (or set `DATA_ROOT` in the notebook).
3. Open `task3/task3_experiments.ipynb` and run it top to bottom. The notebook order is: offline tests, data audit, full-data runs, LoRA learning-rate search (6b), tuned full-data LoRA (6c), validation-only selection (7), 10% follow-up (8), final test (9) and plots (10).
4. `RUN_FINAL_TEST` is deliberately a separate switch: enable it only after all configuration choices are fixed. Completed runs are reused on rerun; interrupted runs restart from scratch.

Outputs (checkpoints, CSV summaries, plots) are written to `task3/task3_outputs/experiment_v1/`.


