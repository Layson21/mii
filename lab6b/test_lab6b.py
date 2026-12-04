import unittest

from lab6b import MODELS, X, Y, golden_section, objective, train


class Lab6BTests(unittest.TestCase):
    def test_golden_section(self):
        z, value = golden_section(lambda t: (t - 2)**2 + 1, -3, 4)
        self.assertAlmostEqual(z, 2, places=6)
        self.assertAlmostEqual(value, 1)
        z, value = golden_section(objective, .35, .65)
        self.assertAlmostEqual(z, .380322, places=6)
        self.assertLess(value, objective(.35))

    def test_training_reduces_loss(self):
        for model in MODELS:
            for method in ("gd", "sgd", "nesterov", "adam"):
                with self.subTest(model=model, method=method):
                    _, history = train(model, X, Y, method, 4, epochs=100, l2=.3)
                    self.assertEqual(len(history), 101)
                    self.assertLess(history[-1], history[0])


if __name__ == "__main__":
    unittest.main()
