import unittest

from methods import (TooManyNodes, brent_search, dichotomy, fibonacci_search,
                     golden_section, grid_search)


METHODS = (grid_search, dichotomy, golden_section, fibonacci_search, brent_search)


class SearchTests(unittest.TestCase):
    def test_quadratic_accuracy_and_history(self):
        f = lambda x: (x - 0.37) ** 2
        for method in METHODS:
            with self.subTest(method=method.__name__):
                result = method(f, -2, 2, epsilon=1e-4)
                self.assertEqual(result.reason, "accuracy")
                self.assertLessEqual(result.length, 2e-4 + 1e-12)
                self.assertLessEqual(abs(result.x - 0.37), result.length / 2 + 1e-12)
                self.assertEqual(result.fx, f(result.x))
                self.assertEqual(result.history[0]["step"], "start")
                self.assertEqual(result.history[-1]["step"], "finish")

    def test_budget_and_endpoint_counting(self):
        for method in METHODS:
            for budget in (10, 20, 40):
                with self.subTest(method=method.__name__, budget=budget):
                    result = method(lambda x: (x-0.37)**2, -2, 2, budget=budget)
                    self.assertLessEqual(result.nf, budget)
                    self.assertGreaterEqual(result.nf, 3)
                    self.assertEqual(result.reason, "budget")

    def test_boundary_and_plateau(self):
        for method in METHODS:
            with self.subTest(method=method.__name__):
                result = method(lambda x: -x, -2, 2, epsilon=1e-4)
                self.assertEqual(result.reason, "accuracy")
                self.assertIn(2, result.interval)
                flat = method(lambda x: 1, -2, 2, epsilon=1e-4)
                self.assertEqual(flat.fx, 1)

    def test_grid_limit(self):
        with self.assertRaises(TooManyNodes) as error:
            grid_search(lambda x: x*x, -2, 2, epsilon=1e-6)
        self.assertEqual(error.exception.nodes, 4_000_001)

    def test_trial_history_and_fibonacci_reuse(self):
        f = lambda x: (x - 0.37) ** 2
        golden = golden_section(f, -2, 2, epsilon=1e-4)
        fib = fibonacci_search(f, -2, 2, epsilon=1e-4)
        self.assertLessEqual(fib.nf, golden.nf + 1)
        for result in (golden, fib):
            for step in result.history[1:-1]:
                self.assertEqual(step["fc"], f(step["c"]))
                self.assertEqual(step["fd"], f(step["d"]))

    def test_nonunimodal_can_exclude_global_minimum(self):
        g = lambda x: min((x-1.2)**2, (x+0.8)**2+0.15)
        result = golden_section(g, -2, 2, epsilon=1e-4)
        self.assertLess(result.interval[1], 1.2)
        self.assertGreater(result.fx, 0.14)


if __name__ == "__main__":
    unittest.main()
