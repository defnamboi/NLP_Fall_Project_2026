# Task 3 — Session notes (30 Nov 2026)

Handover notes for continuing Task 3 (efficient GPT-2 fine-tuning for English NLI) in a new session.
All experiments are **complete**, including the final test-set evaluation. Remaining work is the report write-up.

---

## 1. Project context

- **Task:** English NLI (premise + hypothesis → 0 = entailment, 1 = contradiction, 2 = neutral), solved as next-token prediction with GPT-2 small (custom `GPT2Model` in `task3/task3_model.py`, official HF `gpt2` weights). Loss only on the label token; evaluation = one greedy token, anything other than 0/1/2 is wrong.
- **Data:** train = MultiNLI English (`XNLI-MT-1.0/multinli/multinli.train.en.tsv`, 392,702); validation = XNLI dev English (2,490); test = XNLI test English (5,010). All label-balanced.
- **Proposal (Group 11, Sections 3.1–3.3):** compare first-3 vs last-3 block freezing, LoRA rank 4 vs 8 (selected by validation), a 10%-data follow-up, and an accuracy/efficiency comparison with per-label error analysis. Distillation was optional and **not** done.
- **Shared settings (all runs):** 1 epoch, batch size 4, AdamW (wd 0.01), grad clip 1.0, max_length 256, float32, seed 42, validation every 1,000 updates, best-validation checkpoint kept. GPU: NVIDIA RTX 4000 Ada (20 GB).
- **Notebook:** `task3/task3_experiments.ipynb`. Outputs: `task3/task3_outputs/experiment_v1/`.

---

## 2. What was done today

### Fixes
1. **Tokenizer crash** (`RemoteEntryNotFoundError` on `additional_chat_templates`): caused by `huggingface_hub` 1.x with `transformers` 4.57. Pinned `huggingface_hub>=0.34,<1.0` in `task3/requirements-task3.txt`. After reinstalling, the kernel must be **restarted**.
2. **Interrupted runs:** added `run_or_restart()` in section 6. It reuses completed runs and deletes and retrains incomplete ones (there is no optimizer-state resume). The section 6 markdown text was kept as original at the user's request.

### Notebook additions and restructuring
- **6b. LoRA learning-rate search:** lora4 and lora8 on the fixed 10% subset at LR ∈ {5e-5, 1e-4, 3e-4, 4.5e-4, 1e-3}; choose per rank by best validation accuracy (ties go to the lower LR). Saves `lora_lr_search_results.csv`, `lora_lr_selection.json`, `lora_lr_search.png`.
- **6c. Full-data LoRA at the tuned LR:** reads the selected LR (falls back to `lora_lr_selection.json`). Builds:
  - `selected_main_results` = full/first3/last3 @ 5e-5 + lora4/lora8 @ tuned LR
  - `lora_reference_results` = LoRA @ 5e-5 (untuned reference)
- **Section 7:** selects freezing and LoRA rank from `selected_main_results` and records `selected_lora_lr`.
- **Section 8:** 10% follow-up for full, the selected freezing method and the selected LoRA at its tuned LR.
- **Section 9:** tests 11 models, tagged by `role` (main / reduced / reference) and `variant` (LoRA labelled with its LR).
- **Section 10:** plots and the drop table use `variant`.
- A batch-size-16 section (8d) was added and then **removed**. A timing test showed batch 16 is only about 7% faster (229 → 246 examples/s) while peak memory rises from 1.2 to 3.4 GB, because training is compute-bound in float32. The partial batch-16 run folder was deleted.

### Other artifact
- Standalone restore and inference script for the full fine-tuned checkpoint (custom class plus batch prediction; verified at 79.40% on dev). It is in the session scratchpad as `task3_full_inference.py`. Copy it into `task3/` if needed. The checkpoint holds the custom key names (`word_embedding`, `gpt_layers.N...`), so it cannot be loaded into HF `GPT2Model`.

### Rationale notes (for the write-up)
- **Why tune the LoRA LR:** LoRA's B starts at 0 and updates reach the weights only through scale × B × A (A is about ±0.036), so at the same LR LoRA moves the weights about 5× more slowly than full fine-tuning. At 5e-5, LoRA had the highest training loss and its 10% run was still rising when training ended.
- **Why search on 10%:** about 4 min per run instead of about 37 min; the search only needs the right LR range.
- **Why batch size 4:** inherited from the starter code and Task 2 for a controlled comparison; not tuned.

---

## 3. Results

### 3.1 LR search (10% subset, validation accuracy)

| LR | lora4 | lora8 |
|---|---|---|
| 5e-5 | 61.8 | 65.4 |
| 1e-4 | 66.6 | 68.5 |
| 3e-4 | 71.6 | 72.9 |
| **4.5e-4** | **73.9** | **73.2** |
| 1e-3 | 71.4 | 50.6 (collapsed) |

Selected: 4.5e-4 for both ranks.

### 3.2 Final test results — full training data

| Method | LR | Test acc | Val acc | Trainable params | Train time | Peak GPU |
|---|---|---|---|---|---|---|
| **lora4** | 4.5e-4 | **79.2** | 78.8 | 147,456 | 29.0 min | 1.22 GB |
| lora8 | 4.5e-4 | 78.0 | 78.6 | 294,912 | 29.2 min | 1.23 GB |
| full | 5e-5 | 77.9 | 79.4 | 124,439,808 | 84.7 min | 2.54 GB |
| last3 | 5e-5 | 77.3 | 76.4 | 21,263,616 | 24.6 min | 0.91 GB |
| first3 | 5e-5 | 75.7 | 76.8 | 21,263,616 | 33.6 min | 1.42 GB |
| *lora8 (untuned)* | 5e-5 | 77.4 | 76.7 | 294,912 | 31.6 min | 1.22 GB |
| *lora4 (untuned)* | 5e-5 | 75.3 | 75.2 | 147,456 | 31.2 min | 1.22 GB |

Validation selection (section 7): **first3** (76.8 vs 76.4) and **lora4** (78.8 vs 78.6).

### 3.3 Final test results — 10% data follow-up (39,269 examples, 9,818 updates)

| Method | LR | Full-data test | 10% test | Drop (points) |
|---|---|---|---|---|
| full | 5e-5 | 77.9 | **74.0** | **−4.0** |
| first3 | 5e-5 | 75.7 | 68.7 | −7.0 |
| lora4 | 4.5e-4 | 79.2 | 72.1 | −7.1 |
| *lora4 (untuned)* | 5e-5 | 75.3 | 62.7 | −12.7 |

### 3.4 Per-label test accuracy (E / C / N)

| Run | Entailment | Contradiction | Neutral |
|---|---|---|---|
| full | 74.4 | 82.9 | 76.5 |
| first3 | 73.8 | 80.4 | 72.9 |
| last3 | 75.1 | 77.7 | 79.0 |
| lora4 (tuned) | 79.9 | 83.9 | 73.7 |
| lora8 (tuned) | 79.5 | 80.1 | 74.4 |
| full @10% | 75.6 | 75.3 | 71.0 |
| first3 @10% | 70.8 | 68.6 | 66.6 |
| lora4 @10% | 73.2 | 75.3 | 67.7 |

Confusion matrices (rows = gold E/C/N; columns = predicted E/C/N; 0 invalid everywhere):
- **full:** E→[1242, 167, 261], C→[73, 1384, 213], N→[154, 238, 1278]
- **lora4 tuned:** E→[1335, 124, 211], C→[85, 1401, 184], N→[173, 266, 1231]

### 3.5 Paired significance on test (McNemar, exact binomial)

| Comparison | Diff (points) | p | Verdict |
|---|---|---|---|
| lora4 tuned vs lora4 untuned | +3.8 | <0.0001 | clear |
| last3 vs first3 | +1.6 | 0.010 | real |
| lora4 tuned vs full | +1.3 | 0.023 | borderline |
| lora4 vs lora8 (tuned) | +1.2 | 0.021 | borderline |
| full vs last3 | +0.7 | 0.27 | tie |
| lora8 tuned vs full | +0.1 | 0.91 | tie |
| full vs lora4 @10% | +1.9 | 0.001 | real |
| full vs first3 @10% | +5.3 | <0.0001 | clear |
| lora4 vs first3 @10% | +3.4 | <0.0001 | clear |

The p-values capture test-sample variance only, not training-seed variance (single seed), and are not corrected for multiple comparisons.

---

## 4. Analysis

1. **Tuned LoRA matches or slightly beats full fine-tuning.** lora4 reaches 79.2% vs 77.9% with about 840× fewer trainable parameters (0.12% of the model), about 3× less training time and about half the peak memory. lora8 ties with full fine-tuning.
2. **The LoRA learning rate is critical.** At the shared 5e-5, LoRA underfits. Tuning gives +3.8 points on test for lora4 and nearly halves its 10%-data drop (−12.7 → −7.1). Without tuning, the comparison would have unfairly favoured full fine-tuning.
3. **Later blocks matter more than earlier ones.** last3 beats first3 on test (+1.6, p = 0.01) at the same parameter count, which supports the proposal's hypothesis (motivated by Tzach et al., 2025). last3 is also the cheapest method overall (24.6 min, 0.91 GB), because backpropagation stops after the top 3 blocks. first3 must backpropagate through all 12 blocks to reach the early layers, so it is slower and uses more memory than last3 despite equal parameter counts.
4. **Rank 8 adds nothing over rank 4.** The two are tied or rank 4 is slightly better, at half the adapter size. Rank 4 already has enough capacity for 3-way NLI with GPT-2 small. At low LR, rank 8 only looked better because a larger rank gives larger effective steps, which also made it unstable at 1e-3.
5. **Parameter count is not compute.** LoRA trains about 140× fewer parameters than last3 but is slower (29 vs 25 min) and uses more memory (1.22 vs 0.91 GB), because it still backpropagates through every block.
6. **With 10% of the data, full fine-tuning is most robust** (−4.0 vs about −7 for lora4 and first3). This contradicts the validation-based impression (where lora4 lost the least) and the "fewer parameters overfit less" intuition. A likely factor is the update budget: at 10% every method gets only 9,818 updates, and methods that adapt fewer weights may need more steps. The LoRA LR was tuned on the 10% subset, yet LoRA still drops more on test.
7. **Errors:** neutral is the hardest class for most models. The dominant confusions are entailment → neutral and neutral → contradiction. Tuned LoRA improves entailment sharply (79.9 vs 74.4 for full) but is weaker on neutral (73.7 vs 76.5). last3 is the most balanced (best neutral at 79.0). No invalid outputs in any run.
8. **Validation vs test disagreements:** validation preferred first3 over last3 (76.8 vs 76.4) and full over lora4 (79.4 vs 78.8); test reverses both. The 2,490-example validation set (about ±1.6 points 95% CI) is too small to separate methods within about 1–2 points. **Do not reselect using test results.** Report the validation-based choices as made, and discuss the disagreement.

---

## 5. Limitations to state

- Single training seed (42); no estimate of seed variance.
- Only LoRA's LR was tuned (on the 10% subset, 5-point grid). full/first3/last3 use 5e-5 from Task 2.
- At 10%, methods also get 10× fewer updates (one epoch), so the drop mixes less data with less training.
- Batch size 4, max_length 256 and float32 were inherited and not tuned. Batch 16 gave only +7% throughput on this GPU; mixed precision would likely help more (future work).
- Small validation set, so selection is noisy (see analysis item 8).
- Distillation (proposal alternative) not done; the reduced-data follow-up was chosen instead.

---

## 6. Files (in `task3/task3_outputs/experiment_v1/`)

- **Summary tables:** `final_summary.csv`, `final_results.csv`, `reduced_data_accuracy_drop.csv`, `selected_main_validation_results.csv`, `tuned_lora_validation_results.csv`, `lora_lr_search_results.csv`
- **Selections:** `validation_selection.json`, `lora_lr_selection.json`, `data_manifest.json`
- **Plots:** `accuracy_efficiency.png`, `validation_convergence.png`, `loss_curves.png`, `lora_lr_search.png`
- **Per run** (`<method>_data<frac>_seed42_<hash>/`): `config.json`, `history.csv`, `result.json`, `best_trainable.pt`, `test_result.json`, `test_predictions.csv`, `test_per_label.csv`, `test_confusion.csv`
- Test results are locked: `train_run` refuses to overwrite a run that has `test_result.json`.

---

## 7. Next steps

1. Write the Task 3 report section, in this order: research question and hypothesis → controls → freezing results → LoRA results (rank, plus untuned vs tuned LR) → 10% follow-up → accuracy/efficiency trade-off → per-label error analysis → limitations.
2. Use the proposal's mark breakdown: freezing (3), LoRA (3), follow-up (2), comparative evaluation (2).
3. Optional, if time allows: more seeds (43, 44) for the key runs to quantify seed variance. Do **not** change any configuration based on test results.
