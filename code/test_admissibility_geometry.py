"""Independent checks: known feasibility, tangent calculus and forecast derivatives."""
import unittest
from dataclasses import replace

import numpy as np

from admissibility_geometry import (
    AdmissibilityConfig, sample_window, local_geometry, tangent_distance,
    off_tangent_direction, off_tangent_window, linear_predict,
    linear_gradient, polynomial_predict, polynomial_gradient,
    fit_polynomial, finite_directional,
)


class TestAdmissibilityGeometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = AdmissibilityConfig()
        cls.geo = local_geometry(cls.cfg)

    def test_baseline_matches_exact_simulation(self):
        window, target = sample_window(self.cfg)
        np.testing.assert_allclose(self.geo["window"], window, atol=1e-10)
        self.assertAlmostEqual(self.geo["target"], target, places=10)

    def test_exact_feasible_window_is_nontrivial(self):
        changed, target = sample_window(self.cfg, control_offset=0.03, parameter_offset=-0.02)
        self.assertEqual(changed.shape, self.geo["window"].shape)
        self.assertGreater(np.linalg.norm(changed-self.geo["window"]), 1e-5)
        self.assertTrue(np.isfinite(target))

    def test_exceeding_bounds_is_rejected(self):
        with self.assertRaises(ValueError):
            sample_window(self.cfg, control_offset=0.061)
        with self.assertRaises(ValueError):
            sample_window(self.cfg, parameter_offset=-0.061)

    def test_full_rank_and_orthogonality(self):
        self.assertEqual(self.geo["rank"], 2)
        np.testing.assert_allclose(self.geo["basis"].T @ self.geo["basis"], np.eye(2), atol=1e-9)
        n = off_tangent_direction(self.geo)
        np.testing.assert_allclose(self.geo["basis"].T @ n, 0, atol=1e-10)
        self.assertAlmostEqual(np.linalg.norm(n), 1.0)

    def test_tangent_distance_is_exact_for_synthetic_normal(self):
        magnitude = .025
        off = off_tangent_window(self.geo, magnitude)
        self.assertAlmostEqual(tangent_distance(off, self.geo), magnitude, places=10)
        on = self.geo["window"] + .01*self.geo["jacobian"][:, 0]
        self.assertLess(tangent_distance(on, self.geo), 1e-10)

    def test_generator_finite_response_tangent_limit(self):
        # Centered differences cancel the first-order finite-amplitude bias.
        # Refinement is checked independently of the magnitude of the state
        # response; the generator can be quite sensitive near this operating point.
        errors = []
        for h in (0.004, 0.002, 0.001):
            plus, _ = sample_window(self.cfg, control_offset=h)
            minus, _ = sample_window(self.cfg, control_offset=-h)
            numerical = (plus - minus) / (2*h)
            errors.append(float(np.linalg.norm(numerical-self.geo["jacobian"][:, 0])))
        self.assertGreater(errors[0], errors[1])
        self.assertGreater(errors[1], errors[2])
        self.assertLess(errors[-1], 0.01)

    def test_off_distance_is_not_exact_nonreachability_proof(self):
        # An actual nonlinear admissible window can deviate from the LINEAR tangent.
        changed, _ = sample_window(self.cfg, control_offset=.03, parameter_offset=-.02)
        self.assertGreaterEqual(tangent_distance(changed, self.geo), 0)

    def test_linear_jacobian_matches_difference(self):
        rng = np.random.default_rng(7)
        coefs = rng.normal(size=13)
        direction = off_tangent_direction(self.geo)
        f = lambda w: linear_predict(w, coefs)
        self.assertAlmostEqual(finite_directional(f, self.geo["window"], direction),
                               float(linear_gradient(self.geo["window"], coefs) @ direction), places=8)

    def test_quadratic_jacobian_matches_difference(self):
        rng = np.random.default_rng(11)
        x = rng.normal(size=(50, 12))
        y = rng.normal(size=50)
        coefs = fit_polynomial(x, y)
        direction = off_tangent_direction(self.geo)
        f = lambda w: polynomial_predict(w, coefs)
        self.assertAlmostEqual(finite_directional(f, self.geo["window"], direction),
                               float(polynomial_gradient(self.geo["window"], coefs) @ direction), places=8)

    def test_bad_target_grid(self):
        with self.assertRaises(ValueError):
            local_geometry(replace(self.cfg, target_time=44.03))


if __name__ == "__main__":
    unittest.main()
