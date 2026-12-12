import unittest

import numpy as np

from householder_svd import bidiagonalize, householder_svd
from jacobi_svd import jacobi_svd
from matrix_generations import make_hilbert, make_ill_conditioned


class TestDeterministicSVD(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.cases = {
            "tall": rng.standard_normal((40, 12)),
            "wide": rng.standard_normal((12, 40)),
            "square": rng.standard_normal((12, 12)),
            "ill-conditioned": make_ill_conditioned(36, 12)[0],
            "Hilbert": make_hilbert(24, 12),
            "rank-one": np.outer(np.arange(1.0, 9.0), [3.0, 0.0, 2.0, -1.0]),
            "zero": np.zeros((5, 8)),
            "single-column": np.arange(1.0, 5.0)[:, None],
            "repeated-values": np.diag([4.0, 4.0, 1.0, 0.0]),
        }

    def test_svd(self):
        for name, a in self.cases.items():
            ref = np.linalg.svd(a, compute_uv=False)
            norm = np.linalg.norm(a, "fro") or 1.0
            r = min(a.shape)
            for solver in (jacobi_svd, householder_svd):
                with self.subTest(case=name, solver=solver.__name__):
                    u, s, vt = solver(a)
                    self.assertEqual((u.shape, s.shape, vt.shape),
                                     ((a.shape[0], r), (r,), (r, a.shape[1])))
                    self.assertTrue(np.all(s[:-1] >= s[1:]) and np.all(s >= 0))
                    np.testing.assert_allclose(s, ref, rtol=2e-12, atol=2e-13 * norm)
                    self.assertLess(np.linalg.norm(a - (u * s) @ vt, "fro") / norm, 1e-12)
                    np.testing.assert_allclose(u.T @ u, np.eye(r), atol=1e-12, rtol=0)
                    np.testing.assert_allclose(vt @ vt.T, np.eye(r), atol=1e-12, rtol=0)

    def test_bidiagonalization(self):
        for name, a in self.cases.items():
            with self.subTest(case=name):
                q, b, pt = bidiagonalize(a)
                r = min(a.shape)
                rows, cols = np.indices(b.shape)
                mask = ((rows == cols) |
                        (cols - rows == (1 if a.shape[0] >= a.shape[1] else -1)))
                self.assertEqual(b.shape, (r, r))
                self.assertFalse(np.any(b[~mask]))
                np.testing.assert_allclose(q @ b @ pt, a, rtol=0,
                                           atol=1e-12 * (np.linalg.norm(a, "fro") or 1))
                np.testing.assert_allclose(q.T @ q, np.eye(r), atol=1e-12, rtol=0)
                np.testing.assert_allclose(pt @ pt.T, np.eye(r), atol=1e-12, rtol=0)

    def test_iteration_limit(self):
        with self.assertRaises(np.linalg.LinAlgError):
            jacobi_svd(self.cases["tall"], max_sweeps=1)


if __name__ == "__main__":
    unittest.main()
