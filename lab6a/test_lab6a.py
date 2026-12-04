import unittest

import numpy as np

from lab6a import parameter_counts, self_attention, softmax, softmax_jacobian


class Lab6ATests(unittest.TestCase):
    def test_attention_parameters_and_permutation(self):
        self.assertEqual(parameter_counts(3, 2), {
            "qkv": 18, "attention_entries": 9,
            "attention_parameters": 0, "mlp": 84,
        })
        rng = np.random.default_rng(42)
        x = rng.normal(size=(2, 3))
        weights = rng.normal(size=(3, 2, 2))
        biases = rng.normal(size=(3, 2))
        order = [2, 0, 1]
        result = self_attention(x, *weights, *biases)
        permuted = self_attention(x[:, order], *weights, *biases)
        np.testing.assert_allclose(permuted, result[:, order])

    def test_softmax_jacobian(self):
        z = np.array([-1., .5, 2.])
        offsets = 1e-5 * np.eye(z.size)
        numerical = np.column_stack([
            (softmax(z + offset) - softmax(z - offset)) / (2e-5)
            for offset in offsets
        ])
        np.testing.assert_allclose(softmax_jacobian(z), numerical, atol=1e-8)
        saturated = softmax_jacobian([-3., 1., 100., 5., -1.])
        self.assertTrue(5.63e-42 < saturated[2, 2] < 5.65e-42)


if __name__ == "__main__":
    unittest.main()
