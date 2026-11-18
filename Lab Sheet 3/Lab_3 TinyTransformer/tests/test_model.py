import unittest

import torch

from tiny_transformer_lab.data import NextTokenDataset, build_character_vocabulary, encode_stories
from tiny_transformer_lab.model import TinyTransformerLanguageModel


class TinyTransformerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.vocab = build_character_vocabulary(["hello world", "tiny transformer"])
        self.model = TinyTransformerLanguageModel(
            vocab_size=len(self.vocab),
            block_size=16,
            n_embd=32,
            n_head=4,
            n_layer=2,
            dropout=0.0,
        )
        self.model.eval()

    def test_forward_returns_logits_and_loss(self):
        x = torch.randint(0, len(self.vocab), (2, 8))
        y = torch.randint(0, len(self.vocab), (2, 8))
        logits, loss = self.model(x, y)
        self.assertEqual(tuple(logits.shape), (2, 8, len(self.vocab)))
        self.assertIsNotNone(loss)
        self.assertTrue(torch.isfinite(loss).item())

    def test_attention_is_causal(self):
        first = torch.tensor([[self.vocab["<BOS>"], self.vocab["h"], self.vocab["e"], self.vocab["l"], self.vocab["l"], self.vocab["o"]]])
        changed_future = first.clone()
        changed_future[0, 4:] = self.vocab["<UNK>"]
        with torch.no_grad():
            logits_a, _ = self.model(first)
            logits_b, _ = self.model(changed_future)
        self.assertTrue(torch.allclose(logits_a[:, :4, :], logits_b[:, :4, :], atol=1e-6))

    def test_next_token_dataset_shapes(self):
        tokens = encode_stories(["this is a sufficiently long tiny story"], self.vocab)
        dataset = NextTokenDataset(tokens, block_size=8)
        x, y = dataset[0]
        self.assertEqual(tuple(x.shape), (8,))
        self.assertEqual(tuple(y.shape), (8,))
        self.assertTrue(torch.equal(x[1:], y[:-1]))

    def test_generate_extends_sequence(self):
        prompt = torch.tensor([[self.vocab["<BOS>"], self.vocab["h"]]])
        generated = self.model.generate(prompt, max_new_tokens=5, temperature=1.0, top_k=5)
        self.assertEqual(generated.shape[1], prompt.shape[1] + 5)


if __name__ == "__main__":
    unittest.main()
