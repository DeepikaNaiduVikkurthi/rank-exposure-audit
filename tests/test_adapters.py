"""Property tests for BERT, Sentence-Transformers, and PyTorch adapter contracts."""

from __future__ import annotations

import builtins
import contextlib
import sys
import types
import unittest

from rank_exposure_audit.adapters import (
    AdapterValidationError,
    encode_items_with_sentence_transformers,
    score_pairs_with_bert_reranker,
    score_two_tower_pytorch,
)


class TestAdaptersValidationBeforeImport(unittest.TestCase):
    def test_bert_adapter_validates_inputs_before_importing_transformers(self) -> None:
        real_import = builtins.__import__

        def refuse(name: str, *args, **kwargs):
            if name.startswith(("transformers", "torch")):
                raise ModuleNotFoundError(f"No module named '{name}'")
            return real_import(name, *args, **kwargs)

        builtins.__import__ = refuse
        try:
            with self.assertRaises(AdapterValidationError):
                score_pairs_with_bert_reranker("   ", ["item"])
            with self.assertRaises(AdapterValidationError):
                score_pairs_with_bert_reranker("query", [])
            with self.assertRaises(AdapterValidationError):
                score_pairs_with_bert_reranker("query", [""])
            with self.assertRaises(AdapterValidationError):
                score_pairs_with_bert_reranker("query", ["item"], model_name=" ")
        finally:
            builtins.__import__ = real_import

    def test_bert_adapter_scores_pairs_with_fake_backends(self) -> None:
        fake_torch = types.ModuleType("torch")
        fake_torch.no_grad = contextlib.nullcontext

        class _FakeLogits:
            def squeeze(self, dim):
                return self

            def tolist(self):
                return [0.91, 0.24]

        class _FakeOutput:
            logits = _FakeLogits()

        class _FakeModel:
            @classmethod
            def from_pretrained(cls, name):
                return cls()

            def __call__(self, **kwargs):
                return _FakeOutput()

        class _FakeTok:
            @classmethod
            def from_pretrained(cls, name):
                return cls()

            def __call__(self, *args, **kwargs):
                return {"input_ids": [[1, 2]]}

        fake_tf = types.ModuleType("transformers")
        fake_tf.AutoTokenizer = _FakeTok
        fake_tf.AutoModelForSequenceClassification = _FakeModel

        old_t = sys.modules.get("torch")
        old_tf = sys.modules.get("transformers")
        sys.modules["torch"] = fake_torch
        sys.modules["transformers"] = fake_tf
        try:
            scores = score_pairs_with_bert_reranker("running shoes", ["item A", "item B"])
            self.assertEqual(scores, [0.91, 0.24])
        finally:
            if old_t is None:
                sys.modules.pop("torch", None)
            else:
                sys.modules["torch"] = old_t
            if old_tf is None:
                sys.modules.pop("transformers", None)
            else:
                sys.modules["transformers"] = old_tf

    def test_sentence_transformers_validates_before_import(self) -> None:
        real_import = builtins.__import__

        def refuse(name: str, *args, **kwargs):
            if name.startswith("sentence_transformers"):
                raise ModuleNotFoundError("No module named 'sentence_transformers'")
            return real_import(name, *args, **kwargs)

        builtins.__import__ = refuse
        try:
            with self.assertRaises(AdapterValidationError):
                encode_items_with_sentence_transformers([])
            with self.assertRaises(AdapterValidationError):
                encode_items_with_sentence_transformers(["   "])
            with self.assertRaises(AdapterValidationError):
                encode_items_with_sentence_transformers(["ok"], model_name="")
        finally:
            builtins.__import__ = real_import

    def test_sentence_transformers_encodes_with_fake_backend(self) -> None:
        fake_st = types.ModuleType("sentence_transformers")

        class _FakeModel:
            def __init__(self, name):
                self.name = name

            def encode(self, texts, normalize_embeddings=True):
                return [[0.8, 0.6] for _ in texts]

        fake_st.SentenceTransformer = _FakeModel
        old = sys.modules.get("sentence_transformers")
        sys.modules["sentence_transformers"] = fake_st
        try:
            vecs = encode_items_with_sentence_transformers(["alpha", "beta"])
            self.assertEqual(vecs, [(0.8, 0.6), (0.8, 0.6)])
        finally:
            if old is None:
                sys.modules.pop("sentence_transformers", None)
            else:
                sys.modules["sentence_transformers"] = old

    def test_pytorch_two_tower_validates_before_import_and_scores_fake_backend(self) -> None:
        real_import = builtins.__import__

        def refuse(name: str, *args, **kwargs):
            if name.startswith("torch"):
                raise ModuleNotFoundError("No module named 'torch'")
            return real_import(name, *args, **kwargs)

        builtins.__import__ = refuse
        try:
            with self.assertRaises(AdapterValidationError):
                score_two_tower_pytorch([], [[1.0]])
            with self.assertRaises(AdapterValidationError):
                score_two_tower_pytorch([1.0], [])
            with self.assertRaises(AdapterValidationError):
                score_two_tower_pytorch([1.0, 2.0], [[1.0]])
        finally:
            builtins.__import__ = real_import

        fake_torch = types.ModuleType("torch")
        fake_torch.float32 = "f32"

        class _FakeTensor:
            def __init__(self, val):
                self.val = val

            def tolist(self):
                return self.val

        fake_torch.tensor = lambda v, dtype=None: _FakeTensor(v)
        fake_torch.matmul = lambda m, u: _FakeTensor(
            [sum(a * b for a, b in zip(row, u.val)) for row in m.val]
        )
        old = sys.modules.get("torch")
        sys.modules["torch"] = fake_torch
        try:
            res = score_two_tower_pytorch([1.0, 2.0], [[3.0, 4.0], [0.5, 1.0]])
            self.assertEqual(res, [11.0, 2.5])
        finally:
            if old is None:
                sys.modules.pop("torch", None)
            else:
                sys.modules["torch"] = old


if __name__ == "__main__":
    unittest.main()
