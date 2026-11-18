"""Basic tests for the safe calculator utility."""

import unittest
from src.safe_calculator import calculate


class CalculatorTests(unittest.TestCase):
    def test_multiplication(self):
        self.assertEqual(calculate("25 * 4"), "100")

    def test_parentheses(self):
        self.assertEqual(calculate("(10 + 2) * 3"), "36")

    def test_multiplication_symbol(self):
        self.assertEqual(calculate("25 × 4"), "100")

    def test_division_by_zero(self):
        self.assertEqual(calculate("10 / 0"), "Error: division by zero.")

    def test_rejects_python_code(self):
        self.assertTrue(calculate("__import__('os').system('whoami')").startswith("Error:"))


if __name__ == "__main__":
    unittest.main()
