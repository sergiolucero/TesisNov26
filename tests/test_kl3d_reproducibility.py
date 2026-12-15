"""The same scenario seed must sample the same field on every machine.

np.linalg.eigh leaves the eigenvector sign to the LAPACK build; numpy 2.4.6
(Colab) and 2.5.3 (local) returned opposite signs for some 1D modes, so a seed
certified on the GPU sampled a different K on a laptop.  _eig_1d now fixes the
sign with a deterministic asymmetric functional.
"""
import unittest

import numpy as np

try:
    import full3D_colab_run as f3d
    HAS_F3D = hasattr(f3d, "_eig_1d")
except Exception:
    f3d = None
    HAS_F3D = False


@unittest.skipUnless(HAS_F3D, "full3D_colab_run unavailable")
class KL3DSignCanonicalTest(unittest.TestCase):
    def test_eigenvector_sign_matches_the_fixed_functional(self):
        for L, ell, n in ((200.0, 20.0, 64), (100.0, 20.0, 32), (20.0, 6.0, 16)):
            nu, phi = f3d._eig_1d(L, ell, n)
            w = np.random.default_rng(12345).standard_normal(n)
            self.assertTrue(np.all(phi @ w > 0.0),
                            f"a mode of ({L},{ell},{n}) has the wrong sign")
            # rows orthonormal up to the 1/sqrt(dx) quadrature scaling
            self.assertTrue(np.allclose(phi @ phi.T, np.eye(n) * (n / L),
                                        atol=1e-9))
            self.assertTrue(np.all(np.diff(nu) <= 1e-12))

    def test_seeded_field_is_frozen_across_platforms(self):
        grid = f3d.Grid3D(64, 32, 16, 200.0, 100.0, 20.0)
        kl = f3d.KL3D(grid, 0.5, 20.0, 20.0, 6.0, n_kl=3936, k0=10.0,
                      kv_ratio=0.1, target_variance=0.95, n_kl_cap=4096)
        scen = f3d.sample_scenarios(grid, kl, [612423])
        # canonical value agreed to 1e-13 between numpy 2.4.6/Colab and 2.5.3
        self.assertAlmostEqual(float(scen[0].K.sum()), 452963.79420093755,
                               delta=1e-6)
