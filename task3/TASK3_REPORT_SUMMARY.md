# Task 3: Parameter-Efficient Fine-Tuning of GPT-2 for English NLI

## Research question
Can GPT-2 retain its English NLI accuracy while updating far fewer parameters? Specifically: (i) does updating the last three transformer blocks preserve more accuracy than updating the first three; (ii) how do LoRA ranks 4 and 8 compare; and (iii) which method loses the least accuracy when only 10% of the training data is available?

## Experimental setup
All runs start from the official pretrained GPT-2 small weights and use our custom `GPT2Model` with the Task 2 objective: the prompt `Premise: … Hypothesis: … Label:` is followed by a single numeric label token (0 = entailment, 1 = contradiction, 2 = neutral), and the loss is computed on that token only. Models are trained on MultiNLI English (392,702 examples), checkpoints and configurations are selected on the XNLI English validation set (2,490), and each final model is evaluated once on the XNLI English test set (5,010). Any output other than 0/1/2 counts as incorrect (no run produced an invalid output).

Shared settings: one epoch, batch size 4, AdamW (weight decay 0.01), gradient clipping 1.0, maximum length 256 tokens, float32, seed 42, validation every 1,000 updates, keeping the best validation checkpoint. All runs used the same NVIDIA RTX 4000 Ada GPU.

| Method | Trainable parameters | Description |
|---|---|---|
| Full fine-tuning | 124.4M (100%) | All weights except the unused pooler |
| First 3 / Last 3 | 21.3M (17%) | Only blocks 1–3 or 10–12 are updated |
| LoRA r = 4 / r = 8 | 0.15M / 0.29M (0.12% / 0.24%) | Low-rank adapters on query and value projections in all 12 blocks; base weights frozen; α/r = 2 |

## LoRA learning-rate tuning
We initially used Task 2's learning rate (5e-5) for every method. At this rate LoRA under-fitted: it had the highest training loss, and on the 10% subset its validation accuracy was still rising steeply when training ended. This is expected. LoRA initialises its B matrix to zero and changes the weights only through the product B·A, so at equal learning rate the effective weight update is several times smaller than in full fine-tuning.

We therefore searched learning rates for LoRA on the 10% training subset, selecting by validation accuracy only:

| Learning rate | 5e-5 | 1e-4 | 3e-4 | **4.5e-4** | 1e-3 |
|---|---|---|---|---|---|
| LoRA r = 4 (val. acc.) | 61.8 | 66.6 | 71.6 | **73.9** | 71.4 |
| LoRA r = 8 (val. acc.) | 65.4 | 68.5 | 72.9 | **73.2** | 50.6 |

A learning rate of 4.5e-4 (9× the shared rate) was selected for both ranks. Rank 8 diverged at 1e-3, consistent with larger ranks amplifying the effective step size. Retraining on the full data at 4.5e-4 raised LoRA r = 4 test accuracy from **75.3% to 79.2% (+3.8 points, McNemar p < 0.001)** and reduced its accuracy loss on 10% data from 12.7 to 7.1 points. The other methods kept 5e-5.

## Results

**Full training data (test set)**

| Method | Test acc. | Val. acc. | Trainable params | Training time | Peak GPU memory |
|---|---|---|---|---|---|
| **LoRA r = 4 (lr 4.5e-4)** | **79.2** | 78.8 | 0.15M | 29 min | 1.22 GB |
| LoRA r = 8 (lr 4.5e-4) | 78.0 | 78.6 | 0.29M | 29 min | 1.23 GB |
| Full fine-tuning | 77.9 | **79.4** | 124.4M | 85 min | 2.54 GB |
| Last 3 blocks | 77.3 | 76.4 | 21.3M | **25 min** | **0.91 GB** |
| First 3 blocks | 75.7 | 76.8 | 21.3M | 34 min | 1.42 GB |
| LoRA r = 4 (lr 5e-5, untuned) | 75.3 | 75.2 | 0.15M | 31 min | 1.22 GB |

**Reduced data (10%, 39,269 examples; methods selected on validation)**

| Method | Full-data test | 10% test | Drop |
|---|---|---|---|
| Full fine-tuning | 77.9 | **74.0** | **−4.0** |
| LoRA r = 4 (lr 4.5e-4) | 79.2 | 72.1 | −7.1 |
| First 3 blocks | 75.7 | 68.7 | −7.0 |

**Per-label test accuracy (entailment / contradiction / neutral):** full 74.4 / 82.9 / 76.5; LoRA r = 4 79.9 / 83.9 / 73.7; last 3 75.1 / 77.7 / 79.0; first 3 73.8 / 80.4 / 72.9.

## Analysis

**Freezing.** Updating the last three blocks outperformed updating the first three at identical parameter counts (77.3% vs 75.7%, p = 0.01), supporting the hypothesis that task-specific adaptation is most effective in later layers. Last 3 was also the cheapest method overall: gradients only need to flow through the top three blocks, whereas updating the first three blocks requires backpropagation through the whole network. Validation slightly favoured first 3 (76.8 vs 76.4), so first 3 was the method carried into the follow-up. The reversal on test shows that the 2,490-example validation set cannot reliably separate methods within about 1–2 points.

**LoRA.** With a tuned learning rate, LoRA r = 4 matched or slightly exceeded full fine-tuning while training about 840× fewer parameters, using about 3× less training time and about half the peak memory. Rank 8 gave no benefit over rank 4 (78.0% vs 79.2%), so a rank of 4 already provides enough capacity for three-way NLI with GPT-2 small. Trainable parameter count is not the same as compute: LoRA trains about 140× fewer parameters than Last 3 but is slightly slower and uses more memory, because it must still backpropagate through all 12 frozen blocks.

**Why did LoRA score higher than full fine-tuning on test?** We read this result cautiously. The gap is small (+1.3 points, p = 0.023 over test examples, single seed), LoRA r = 8 is tied with full fine-tuning (p = 0.91), and validation ranked full fine-tuning first (79.4% vs 78.8%). Likely contributing factors:

1. **Unequal tuning.** LoRA's learning rate was tuned over five values, whereas full fine-tuning used the untuned Task 2 rate. A small search for full fine-tuning might close the gap.
2. **Checkpoint-selection optimism.** Validation accuracy fluctuated by about ±0.9 points (standard deviation over the last 40 checks) for all methods. Full fine-tuning's best checkpoint (79.4%) sat well above its typical late-training level (78.0%), so its validation score is optimistically biased and its test score regresses towards that average.
3. **Implicit regularisation of LoRA.** LoRA keeps all pretrained weights frozen and restricts updates to a low-rank subspace. Full fine-tuning can overwrite pretrained knowledge, including the tied embedding matrix that also produces the output label. Consistent with this, both models reach the same final training loss (0.69), but LoRA has a lower validation loss (0.61 vs 0.67), suggesting better-calibrated, less over-confident predictions.
4. **Weight decay.** Our AdamW decays every trainable weight towards zero. In full fine-tuning this shrinks all pretrained weights, including LayerNorm gains, by roughly 5% over 98k updates. In LoRA it only shrinks the adapters, i.e. pulls the model back towards the pretrained weights.

Factors 1 and 2 alone could explain a gap of this size, so the safest conclusion is that **tuned LoRA matches full fine-tuning at a fraction of the cost**, rather than that it is strictly better.

**Reduced data.** With 10% of the data, full fine-tuning lost the least accuracy (−4.0 points), followed by LoRA and first 3 (about −7 points each). This contradicts the intuition that methods with fewer parameters overfit less and therefore cope better with scarce data. Because the epoch budget is fixed, each method also receives 10× fewer updates (9,818), and methods that adapt only a small part of the network appear to need more steps to converge. The drop therefore reflects both less data and less training.

**Error analysis.** Neutral was the hardest class for most models. The dominant confusions were entailment → neutral and neutral → contradiction (for full fine-tuning: 261 and 238 of 5,010 examples). Tuned LoRA was markedly better on entailment (79.9% vs 74.4%) but weaker on neutral (73.7% vs 76.5%). Last 3 was the most balanced across labels.

## Limitations
Results are from a single training seed, so seed variance is unmeasured and the reported p-values reflect test-set sampling only. Only LoRA's learning rate was tuned, and the search used the 10% subset. Batch size (4), maximum length (256) and float32 precision were inherited from Task 2. A timing test showed batch size 16 increased LoRA throughput by only about 7% on our GPU, so mixed precision is the more promising route to faster training. Knowledge distillation, proposed as an alternative follow-up, was not carried out.

## Conclusion
Parameter-efficient methods retain almost all of GPT-2's NLI accuracy. LoRA r = 4, with an appropriately increased learning rate (4.5e-4 rather than 5e-5), matched full fine-tuning on the test set while training only 0.12% of the parameters in about a third of the time. Among freezing strategies, adapting the last three blocks was both more accurate and cheaper than adapting the first three. Full fine-tuning remained the most robust when training data was reduced to 10%. The learning-rate result is the key practical lesson: comparing LoRA at a learning rate tuned for full fine-tuning would have understated LoRA's accuracy by almost 4 points.
