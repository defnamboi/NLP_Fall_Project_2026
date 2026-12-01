"""Offline checks: python -m unittest discover -s tests -p test_task3.py -v.

Run from task3/ or use python -m unittest discover -s task3/tests -p test_task3.py -v
from the project root. Uses tiny random models; does not download weights or XNLI.
"""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from config import GPT2Config
from task3_model import GPT2Model, AdamW
from task3_utils import (RunConfig, LoRALinear, NLIDataset, collate_nli,
                         configure_method, parameter_counts, batch_logits,
                         subset_indices, evaluate, make_loader)


class DigitTokenizer:
    """Character tokenizer so truncation checks need no downloaded vocabulary."""
    pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [ord(char) for char in text]

    def decode(self, ids):
        return "".join(chr(int(token)) for token in ids)


def tiny_model():
    return GPT2Model(GPT2Config(vocab_size=128, hidden_size=12,
                              num_hidden_layers=6, num_attention_heads=3,
                              intermediate_size=48, max_position_embeddings=128,
                              hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0))


class Task3Checks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.tokenizer = DigitTokenizer()
        self.frame = pd.DataFrame({"premise": ["A person walks.", "A dog sleeps.", "The sky is blue."],
                                   "hypothesis": ["Someone walks.", "A dog runs.", "It is summer."],
                                   "label": [0, 1, 2], "example_id": ["a", "b", "c"]})

    def test_lora_starts_as_base_and_adapter_receives_gradient(self):
        base = nn.Linear(12, 12)
        layer = LoRALinear(base, rank=4)
        x = torch.randn(2, 5, 12)
        torch.testing.assert_close(layer(x), base(x), rtol=0, atol=0)
        layer(x).square().mean().backward()
        self.assertIsNone(base.weight.grad)
        self.assertGreater(layer.lora_B.grad.abs().sum().item(), 0)
        self.assertEqual(layer.lora_A.numel() + layer.lora_B.numel(), 4 * 24)

    def test_first_and_last_have_equal_parameter_counts(self):
        first = configure_method(tiny_model(), RunConfig(method="first3"))
        last = configure_method(tiny_model(), RunConfig(method="last3"))
        self.assertEqual(parameter_counts(first)["trainable_parameters"],
                         parameter_counts(last)["trainable_parameters"])
        self.assertFalse(first.word_embedding.weight.requires_grad)
        self.assertFalse(last.final_layer_norm.weight.requires_grad)

    def test_frozen_weights_stay_fixed_and_early_blocks_receive_gradients(self):
        dataset = NLIDataset(self.frame, self.tokenizer, max_length=96)
        batch = collate_nli(dataset.examples, self.tokenizer.pad_token_id)
        for method in ("full", "first3", "last3", "lora4", "lora8"):
            with self.subTest(method=method):
                model = configure_method(tiny_model(), RunConfig(method=method))
                before = {name: p.detach().clone() for name, p in model.named_parameters()}
                optimizer = AdamW([p for p in model.parameters() if p.requires_grad], lr=0.01)
                loss = F.cross_entropy(batch_logits(model, batch, "cpu"), batch["target"])
                loss.backward()
                if method == "first3":
                    self.assertGreater(model.gpt_layers[0].self_attention.query.weight.grad.abs().sum().item(), 0)
                optimizer.step()
                changed = []
                for name, p in model.named_parameters():
                    if not p.requires_grad:
                        torch.testing.assert_close(p, before[name], rtol=0, atol=0)
                    elif not torch.equal(p, before[name]):
                        changed.append(name)
                self.assertTrue(changed)

    def test_prompt_only_loss_matches_shifted_label_loss(self):
        dataset = NLIDataset(self.frame.iloc[:1], self.tokenizer, max_length=96)
        batch = collate_nli(dataset.examples, self.tokenizer.pad_token_id)
        model = tiny_model().eval()
        direct = F.cross_entropy(batch_logits(model, batch, "cpu"), batch["target"])
        full_ids = torch.cat([batch["input_ids"], batch["target"][:, None]], dim=1)
        hidden = model(full_ids, torch.ones_like(full_ids))["last_hidden_state"]
        logits = model.hidden_state_to_token(hidden)
        labels = torch.full_like(full_ids, -100)
        labels[:, -1] = batch["target"]
        shifted = F.cross_entropy(logits[:, :-1].reshape(-1, 128), labels[:, 1:].reshape(-1), ignore_index=-100)
        torch.testing.assert_close(direct, shifted)

    def test_truncation_preserves_suffix_and_target(self):
        frame = self.frame.copy()
        frame["premise"] = "a" * 300
        frame["hypothesis"] = "b" * 200
        dataset = NLIDataset(frame, self.tokenizer, max_length=64)
        for example in dataset.examples:
            self.assertLessEqual(len(example["input_ids"]), 63)
            self.assertTrue(self.tokenizer.decode(example["input_ids"]).endswith("\nLabel:"))
            self.assertEqual(example["target"], ord(str(example["label"])))

    def test_right_padding_does_not_change_prediction_logits(self):
        dataset = NLIDataset(self.frame, self.tokenizer, max_length=96)
        model = tiny_model().eval()
        batch = collate_nli(dataset.examples, 0)
        batched = batch_logits(model, batch, "cpu")
        for index, example in enumerate(dataset.examples):
            single = batch_logits(model, collate_nli([example], 0), "cpu")
            torch.testing.assert_close(batched[index], single[0], atol=1e-6, rtol=1e-5)

    def test_invalid_outputs_are_counted_as_incorrect(self):
        class InvalidModel(nn.Module):
            def forward(self, ids, mask):
                return {"last_hidden_state": torch.zeros(*ids.shape, 1)}

            def hidden_state_to_token(self, hidden):
                logits = torch.zeros(len(hidden), 128)
                logits[:, ord("x")] = 10
                return logits

        dataset = NLIDataset(self.frame, self.tokenizer, max_length=96)
        config = RunConfig(device="cpu")
        metrics, rows = evaluate(InvalidModel(), make_loader(dataset, config, 0), self.tokenizer, "cpu")
        self.assertEqual(metrics["accuracy"], 0)
        self.assertEqual(metrics["invalid_rate"], 1)
        self.assertTrue(rows.prediction.eq(-1).all())

    def test_subset_is_reproducible_and_stratified(self):
        frame = pd.concat([self.frame] * 100, ignore_index=True)
        first = subset_indices(frame, 0.1)
        self.assertEqual(first, subset_indices(frame, 0.1))
        self.assertEqual(len(first), 30)
        self.assertEqual(frame.iloc[first].label.value_counts().to_dict(), {0: 10, 1: 10, 2: 10})


if __name__ == "__main__":
    unittest.main()
