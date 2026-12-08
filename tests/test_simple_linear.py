import unittest

import torch

from backbone.linears import SimpleLinear


class SimpleLinearTests(unittest.TestCase):
    def test_forward_preserves_public_mapping_interface(self):
        layer = SimpleLinear(3, 2)
        result = layer(torch.ones(4, 3))

        self.assertEqual(set(result), {"logits"})
        self.assertEqual(tuple(result["logits"].shape), (4, 2))
        self.assertEqual(tuple(layer.weight.shape), (2, 3))
        self.assertEqual(tuple(layer.bias.shape), (2,))
        self.assertTrue(torch.equal(layer.bias, torch.zeros_like(layer.bias)))

    def test_bias_can_be_disabled(self):
        layer = SimpleLinear(3, 2, bias=False)

        self.assertIsNone(layer.bias)
        self.assertEqual(tuple(layer(torch.ones(1, 3))["logits"].shape), (1, 2))


if __name__ == "__main__":
    unittest.main()
