"""Controlled English NLI experiments using the project's custom GPT-2.

No downloads or training happen on import. See task3_experiments.ipynb.
"""
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
import copy
import gc
import hashlib
import json
import math
import platform
import random
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm

from task3_model import GPT2Model, AdamW

LABELS = {"entailment": 0, "contradiction": 1, "contradictory": 1, "neutral": 2}
METHODS = ("full", "first3", "last3", "lora4", "lora8")


@dataclass(frozen=True)
class RunConfig:
    method: str = "full"
    seed: int = 42
    train_fraction: float = 1.0
    epochs: int = 1
    batch_size: int = 4
    eval_batch_size: int = 8
    gradient_accumulation: int = 1
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    max_length: int = 256
    lora_scale: float = 2.0  # alpha / rank is held constant across ranks
    lora_dropout: float = 0.0
    eval_every_updates: int = 1000
    num_workers: int = 0  # portable to Windows/Jupyter
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    model_name: str = "gpt2"
    model_revision: str = "main"  # pin a Hugging Face commit for long-term reproducibility
    tokenizer_revision: str = "main"
    max_updates: int | None = None  # smoke checks only; leave None for final runs

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError(f"Unknown method: {self.method}")
        if not 0 < self.train_fraction <= 1:
            raise ValueError("train_fraction must be in (0, 1].")
        if min(self.epochs, self.batch_size, self.eval_batch_size,
               self.gradient_accumulation, self.eval_every_updates) < 1:
            raise ValueError("Epochs, batch sizes, accumulation, and evaluation interval must be positive.")
        if not 32 <= self.max_length <= 1024:
            raise ValueError("max_length must be between 32 and 1024 for GPT-2.")
        if self.max_updates is not None and self.max_updates < 1:
            raise ValueError("max_updates must be positive or None.")
        if self.model_name != "gpt2":
            raise ValueError("This notebook uses the 12-block GPT-2 small model.")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def read_split(path, split):
    """Read supplied XNLI TSVs; normalize their two contradiction spellings."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Set DATA_ROOT in the notebook to your extracted XNLI folder.")
    # Keep the starter's plain tab-splitting convention for translated train data.
    if split == "train":
        with path.open(encoding="utf-8-sig") as handle:
            header = next(handle).rstrip("\r\n").split("\t")
            records = []
            malformed = 0
            for line in handle:
                row = line.rstrip("\r\n").split("\t")
                if len(row) == len(header):
                    records.append(row)
                else:
                    malformed += 1
        if malformed:
            raise ValueError(f"{path}: {malformed} malformed TSV rows; inspect the file before training.")
        frame = pd.DataFrame(records, columns=header)
        rename = {"hypo": "hypothesis"}
    else:
        frame = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
        frame = frame.loc[frame["language"].eq("en")].copy()
        rename = {"sentence1": "premise", "sentence2": "hypothesis", "gold_label": "label"}
    frame = frame.rename(columns=rename)
    required = {"premise", "hypothesis", "label"}
    if not required.issubset(frame.columns):
        raise ValueError(f"{path}: expected {required}; got {list(frame.columns)}")
    frame["label"] = frame["label"].str.strip().str.lower()
    valid = frame["label"].isin(LABELS)
    valid &= frame["premise"].str.strip().ne("") & frame["hypothesis"].str.strip().ne("")
    print(f"{split}: kept {int(valid.sum())}/{len(frame)} English examples")
    frame = frame.loc[valid, ["premise", "hypothesis", "label"]].copy()
    frame["label"] = frame["label"].map(LABELS).astype(int)
    # Preserve source row identity before resetting the positional index.
    frame["example_id"] = [f"{split}:{i}" for i in frame.index]
    frame = frame.reset_index(drop=True)
    if frame.empty:
        raise ValueError(f"No usable English examples in {path}")
    return frame


def data_fingerprint(frame):
    payload = frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def subset_indices(frame, fraction, subset_seed=2026):
    """One nested, stratified subset shared by all methods and training seeds."""
    if fraction == 1:
        return list(range(len(frame)))
    rng = np.random.default_rng(subset_seed)
    indices = []
    for label in sorted(frame.label.unique()):
        group = np.flatnonzero(frame.label.to_numpy() == label)
        count = max(1, int(len(group) * fraction))
        indices.extend(rng.permutation(group)[:count].tolist())
    return sorted(indices)


class NLIDataset(Dataset):
    """Right-padded prompt-only inputs with a separate, single-token target.

    The last prompt hidden state predicts the numeric label, exactly the sole
    unmasked term in a shifted label-token language-model loss. This avoids
    constructing [batch, sequence, vocabulary] logits and losing labels to truncation.
    """
    def __init__(self, frame, tokenizer, max_length=256):
        self.frame = frame.reset_index(drop=True)
        self.max_length = max_length
        self.examples = []
        self.truncated = 0
        targets = [tokenizer.encode(str(i), add_special_tokens=False) for i in range(3)]
        if any(len(ids) != 1 for ids in targets):
            raise ValueError("Each numeric label must encode as one token.")
        self.label_token_ids = [ids[0] for ids in targets]
        budget = max_length - 1  # reserve one position for the conceptual label token
        for row in tqdm(self.frame.itertuples(index=False), total=len(self.frame), desc="Tokenizing"):
            prefix = f"Premise: {row.premise}\nHypothesis: {row.hypothesis}\nLabel:"
            ids = tokenizer.encode(prefix, add_special_tokens=False)
            was_truncated = len(ids) > budget
            if len(ids) > budget:
                self.truncated += 1
                # Preserve both fields and the Label: suffix. Trim longer content first.
                premise = tokenizer.encode(row.premise, add_special_tokens=False)
                hypothesis = tokenizer.encode(row.hypothesis, add_special_tokens=False)
                while len(ids) > budget:
                    excess = max(1, len(ids) - budget)
                    content = premise if len(premise) >= len(hypothesis) else hypothesis
                    remove = min(excess, max(1, len(content) // 2))
                    if not content:
                        raise ValueError("max_length is too small for the prompt template.")
                    del content[-remove:]
                    prefix = (f"Premise: {tokenizer.decode(premise)}\n"
                              f"Hypothesis: {tokenizer.decode(hypothesis)}\nLabel:")
                    ids = tokenizer.encode(prefix, add_special_tokens=False)
            # Ensure tokenizing the actual training continuation agrees with the target.
            full = tokenizer.encode(prefix + str(row.label), add_special_tokens=False)
            target = self.label_token_ids[row.label]
            if full != ids + [target]:
                raise ValueError("Prompt/label BPE boundary differs; revise the prompt consistently for all runs.")
            self.examples.append({"input_ids": ids, "target": target,
                                  "label": row.label, "example_id": row.example_id,
                                  "truncated": was_truncated})
        print(f"Truncated {self.truncated}/{len(self.examples)} prompts; all retain their label target.")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]

    def select(self, indices):
        """Reuse tokenization for a fixed positional subset."""
        selected = copy.copy(self)
        selected.frame = self.frame.iloc[indices].reset_index(drop=True)
        selected.examples = [self.examples[index] for index in indices]
        selected.truncated = sum(row["truncated"] for row in selected.examples)
        return selected


def collate_nli(examples, pad_token_id):
    lengths = torch.tensor([len(row["input_ids"]) for row in examples])
    ids = torch.full((len(examples), int(lengths.max())), pad_token_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for index, row in enumerate(examples):
        ids[index, :lengths[index]] = torch.tensor(row["input_ids"])
        mask[index, :lengths[index]] = 1
    return {"input_ids": ids, "attention_mask": mask,
            "target": torch.tensor([row["target"] for row in examples]),
            "label": torch.tensor([row["label"] for row in examples]),
            "example_id": [row["example_id"] for row in examples]}


class LoRALinear(nn.Module):
    """W x + (alpha/r) B A x, with zero B so initial output equals the base."""
    def __init__(self, base, rank, scale=2.0, dropout=0.0):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.rank = rank
        self.scale = scale
        self.dropout = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features,
                                              device=base.weight.device, dtype=base.weight.dtype))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank,
                                               device=base.weight.device, dtype=base.weight.dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, inputs):
        update = F.linear(F.linear(self.dropout(inputs), self.lora_A), self.lora_B)
        return self.base(inputs) + self.scale * update


def configure_method(model, config):
    model.requires_grad_(False)
    if config.method == "full":
        model.requires_grad_(True)
        # Starter's pooler is never used by the label-token objective.
        model.pooler_dense.requires_grad_(False)
    elif config.method in ("first3", "last3"):
        layers = model.gpt_layers[:3] if config.method == "first3" else model.gpt_layers[-3:]
        for layer in layers:
            layer.requires_grad_(True)
    else:
        rank = int(config.method.removeprefix("lora"))
        for layer in model.gpt_layers:
            for projection in ("query", "value"):
                base = getattr(layer.self_attention, projection)
                setattr(layer.self_attention, projection,
                        LoRALinear(base, rank, config.lora_scale, config.lora_dropout))
    return model


def load_model(config, pretrained=True):
    if not pretrained:
        raise ValueError("Use a tiny GPT2Model directly for offline checks; experiments require pretrained weights.")
    seed_everything(config.seed)
    model = GPT2Model.from_pretrained(config.model_name, revision=config.model_revision)
    return configure_method(model, config).to(config.device)


def parameter_counts(model):
    return {"total_parameters": sum(p.numel() for p in model.parameters()),
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)}


def batch_logits(model, batch, device):
    ids = batch["input_ids"].to(device)
    mask = batch["attention_mask"].to(device)
    hidden = model(ids, mask)["last_hidden_state"]
    last = mask.sum(1) - 1
    hidden = hidden[torch.arange(len(ids), device=device), last]
    return model.hidden_state_to_token(hidden)


def make_loader(dataset, config, pad_token_id, training=False):
    generator = torch.Generator().manual_seed(config.seed)
    return DataLoader(dataset, batch_size=config.batch_size if training else config.eval_batch_size,
                      shuffle=training, generator=generator, num_workers=config.num_workers,
                      collate_fn=partial(collate_nli, pad_token_id=pad_token_id))


@torch.no_grad()
def evaluate(model, loader, tokenizer, device):
    was_training = model.training
    model.eval()
    rows, loss_sum = [], 0.0
    try:
        for batch in loader:
            logits = batch_logits(model, batch, device)
            loss_sum += F.cross_entropy(logits, batch["target"].to(device), reduction="sum").item()
            # Unconstrained vocabulary argmax; do not restrict outputs to three labels.
            predicted_tokens = logits.argmax(-1).cpu().tolist()
            for example_id, gold, token in zip(batch["example_id"], batch["label"].tolist(), predicted_tokens):
                text = tokenizer.decode([token]).strip()
                prediction = int(text) if text in ("0", "1", "2") else -1
                rows.append({"example_id": example_id, "gold": gold, "prediction": prediction,
                             "token_id": token, "generated_text": text, "correct": prediction == gold})
    finally:
        model.train(was_training)
    if not rows:
        raise ValueError("Cannot evaluate an empty dataset.")
    return {"accuracy": sum(row["correct"] for row in rows) / len(rows),
            "loss": loss_sum / len(rows),
            "invalid_rate": sum(row["prediction"] == -1 for row in rows) / len(rows)}, pd.DataFrame(rows)


def synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def run_name(config):
    digest = hashlib.sha256(json.dumps(asdict(config), sort_keys=True).encode()).hexdigest()[:10]
    return f"{config.method}_data{config.train_fraction:g}_seed{config.seed}_{digest}"


def train_run(config, train_dataset, dev_dataset, tokenizer, output_root, *, overwrite=False):
    """Train, validate, and save a best checkpoint. Never touches test data."""
    output = Path(output_root) / run_name(config)
    if any(dataset.max_length != config.max_length for dataset in (train_dataset, dev_dataset)):
        raise ValueError("Dataset tokenization length does not match the run configuration.")
    if overwrite and (output / "test_result.json").exists():
        raise ValueError("This run has final test results. Choose a new output root instead of overwriting it.")
    if (output / "result.json").exists() and not overwrite:
        result = json.loads((output / "result.json").read_text(encoding="utf-8"))
        if (result["train_fingerprint"] != data_fingerprint(train_dataset.frame)
                or result["dev_fingerprint"] != data_fingerprint(dev_dataset.frame)):
            raise ValueError(f"Data changed for {output}; choose a new output root.")
        print(f"Reusing completed run: {output.name}")
        return result
    if output.exists() and any(output.iterdir()) and not overwrite:
        raise FileExistsError(f"Incomplete run in {output}. Use a new output root or explicitly pass overwrite=True.")
    output.mkdir(parents=True, exist_ok=True)
    if overwrite:
        (output / "result.json").unlink(missing_ok=True)
    write_json(output / "config.json", asdict(config))
    write_json(output / "train_example_ids.json", train_dataset.frame.example_id.tolist())
    model = load_model(config)
    counts = parameter_counts(model)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable, lr=config.learning_rate, weight_decay=config.weight_decay,
                      correct_bias=True)
    train_loader = make_loader(train_dataset, config, tokenizer.pad_token_id, training=True)
    dev_loader = make_loader(dev_dataset, config, tokenizer.pad_token_id)
    history, best_accuracy = [], -1.0
    updates, training_seconds, validation_seconds = 0, 0.0, 0.0
    loss_total, seen = 0.0, 0
    if torch.device(config.device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(config.device)
    synchronize(config.device)
    total_start = time.perf_counter()

    def validate(epoch):
        nonlocal best_accuracy, validation_seconds
        synchronize(config.device)
        started = time.perf_counter()
        metrics, predictions = evaluate(model, dev_loader, tokenizer, config.device)
        synchronize(config.device)
        validation_seconds += time.perf_counter() - started
        record = {"epoch": epoch, "update": updates, "training_seconds": training_seconds,
                  "train_loss": loss_total / seen, "validation_loss": metrics["loss"],
                  "validation_accuracy": metrics["accuracy"], "invalid_rate": metrics["invalid_rate"]}
        history.append(record)
        pd.DataFrame(history).to_csv(output / "history.csv", index=False)
        if metrics["accuracy"] > best_accuracy:
            best_accuracy = metrics["accuracy"]
            # Save only trainable tensors. Frozen tensors reconstruct from official weights.
            state = {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}
            torch.save(state, output / "best_trainable.pt")
            predictions.to_csv(output / "best_validation_predictions.csv", index=False)
            write_json(output / "best_validation.json", record)
        print(record)

    try:
        optimizer.zero_grad(set_to_none=True)
        for epoch in range(1, config.epochs + 1):
            model.train()
            batches = iter(train_loader)
            number_of_groups = math.ceil(len(train_loader) / config.gradient_accumulation)
            for _ in tqdm(range(number_of_groups), desc=f"{config.method} epoch {epoch}"):
                synchronize(config.device)
                started = time.perf_counter()
                group = []
                for _ in range(config.gradient_accumulation):
                    batch = next(batches, None)
                    if batch is None:
                        break
                    group.append(batch)
                # Weight by actual example count, including the final short batch/group.
                count = sum(len(batch["target"]) for batch in group)
                for batch in group:
                    size = len(batch["target"])
                    logits = batch_logits(model, batch, config.device)
                    loss = F.cross_entropy(logits, batch["target"].to(config.device))
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Non-finite training loss.")
                    (loss * (size / count)).backward()
                    loss_total += loss.detach().item() * size
                    seen += size
                torch.nn.utils.clip_grad_norm_(trainable, config.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                updates += 1
                synchronize(config.device)
                training_seconds += time.perf_counter() - started
                if updates % config.eval_every_updates == 0:
                    validate(epoch)
                if config.max_updates is not None and updates >= config.max_updates:
                    break
            if not history or history[-1]["update"] != updates:
                validate(epoch)
            if config.max_updates is not None and updates >= config.max_updates:
                break
        synchronize(config.device)
        elapsed = time.perf_counter() - total_start
        is_cuda = torch.device(config.device).type == "cuda"
        result = {**asdict(config), **counts, "run_name": output.name,
                  "train_examples": len(train_dataset), "dev_examples": len(dev_dataset),
                  "train_fingerprint": data_fingerprint(train_dataset.frame),
                  "dev_fingerprint": data_fingerprint(dev_dataset.frame),
                  "updates": updates, "best_validation_accuracy": best_accuracy,
                  "training_seconds": training_seconds, "validation_seconds": validation_seconds,
                  "total_seconds": elapsed,
                  "peak_gpu_allocated_mb": torch.cuda.max_memory_allocated(config.device) / 2**20 if is_cuda else None,
                  "peak_gpu_reserved_mb": torch.cuda.max_memory_reserved(config.device) / 2**20 if is_cuda else None,
                  "gpu": torch.cuda.get_device_name(config.device) if is_cuda else None,
                  "torch_version": torch.__version__, "python_version": platform.python_version(),
                  "checkpoint": str((output / "best_trainable.pt").resolve())}
        write_json(output / "result.json", result)
        return result
    finally:
        del optimizer, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def load_best(result):
    config = RunConfig(**{key: result[key] for key in RunConfig.__dataclass_fields__})
    model = load_model(config)
    state = torch.load(result["checkpoint"], map_location=config.device, weights_only=True)
    expected = {name for name, p in model.named_parameters() if p.requires_grad}
    if set(state) != expected:
        raise ValueError("Checkpoint does not match the configured trainable parameters.")
    model.load_state_dict(state, strict=False)
    return model, config


def final_test(result, test_dataset, tokenizer):
    output = Path(result["checkpoint"]).parent
    existing = output / "test_result.json"
    fingerprint = data_fingerprint(test_dataset.frame)
    if existing.exists():
        saved = json.loads(existing.read_text(encoding="utf-8"))
        if saved["test_fingerprint"] != fingerprint:
            raise ValueError("Test dataset changed since the saved evaluation.")
        return {**result, **saved}
    model, config = load_best(result)
    try:
        metrics, predictions = evaluate(model, make_loader(test_dataset, config, tokenizer.pad_token_id),
                                        tokenizer, config.device)
        predictions.to_csv(output / "test_predictions.csv", index=False)
        confusion = pd.crosstab(predictions.gold, predictions.prediction).reindex(
            index=[0, 1, 2], columns=[0, 1, 2, -1], fill_value=0)
        confusion.index.name = "gold"
        confusion.to_csv(output / "test_confusion.csv")
        predictions.groupby("gold").agg(examples=("correct", "size"), accuracy=("correct", "mean")).to_csv(
            output / "test_per_label.csv")
        saved = {f"test_{key}": value for key, value in metrics.items()}
        saved["test_fingerprint"] = fingerprint
        write_json(existing, saved)
        return {**result, **saved}
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
