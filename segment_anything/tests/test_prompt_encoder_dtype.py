# Regression test: SAM's random position encoding must cast coords to the dtype
# of its gaussian matrix. Under half precision the buffer is fp16 while coords
# arrive as fp32, making the matmul raise a dtype-mismatch RuntimeError.

import unittest

import torch

from segment_anything.modeling.prompt_encoder import PositionEmbeddingRandom


class TestPositionEmbeddingDtype(unittest.TestCase):
    def _build(self, dtype):
        pe = PositionEmbeddingRandom(num_pos_feats=8)
        pe.positional_encoding_gaussian_matrix = pe.positional_encoding_gaussian_matrix.to(dtype=dtype)
        return pe

    def test_half_precision_forward_with_coords(self):
        pe = self._build(torch.float16)
        coords = torch.rand(2, 3, 2)
        out = pe.forward_with_coords(coords, image_size=(1024, 1024))
        self.assertEqual(out.dtype, torch.float16)
        self.assertEqual(tuple(out.shape), (2, 3, 16))

    def test_half_precision_dense_forward(self):
        pe = self._build(torch.float16)
        out = pe.forward((4, 4))
        self.assertEqual(out.dtype, torch.float16)
        self.assertEqual(tuple(out.shape), (16, 4, 4))

    def test_float32_unchanged(self):
        pe = self._build(torch.float32)
        out = pe.forward_with_coords(torch.rand(2, 3, 2), image_size=(1024, 1024))
        self.assertEqual(out.dtype, torch.float32)
        self.assertEqual(tuple(out.shape), (2, 3, 16))


if __name__ == "__main__":
    unittest.main()
