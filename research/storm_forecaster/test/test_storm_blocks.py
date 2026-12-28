"""Analytic and leakage checks for the development-only whole-storm fit."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import storm_blocks as sb


def sample(times):
    """One informative predictor. A 10 nT shift removes a 10 nT error."""
    n = len(times)
    start = np.full((n, 6), -60.)
    trial = np.broadcast_to(start[:, :, None], (n, 6, 7)).copy()
    inputs = np.repeat(trial[..., None], 4, axis=-1)
    inputs[..., 0] += 10
    return start, trial, inputs, trial + 10


class StormBlocks(unittest.TestCase):
    def setUp(self):
        self.t = 10080000
        self.release = self.t + 7*24*60 + 6*60 + 125

    def test_optimum(self):
        # Projection for orthogonal predictors, with and without a binding sum.
        rhs = np.array([[-1., .4, .1, 0.], [1., 1.5, .2, -1.], [-1.]*4])
        w = sb.simplex(np.tile(np.eye(4), (3, 1, 1)), rhs)
        np.testing.assert_allclose(w, [[0, .4, .1, 0], [.25, .75, 0, 0], [0]*4], atol=1e-14)
        # Independent constrained minimization on correlated predictors.
        rng = np.random.default_rng(128)
        x = rng.normal(size=(10, 8, 4))
        gram = x.transpose(0, 2, 1) @ x + np.eye(4)
        b = rng.normal(size=(10, 4))*5
        for a, y, got in zip(gram, b, sb.simplex(gram, b)):
            def loss(v):
                return v @ a @ v - 2*v @ y
            ref = minimize(loss, np.zeros(4), bounds=[(0., 1.)]*4,
                           constraints={'type': 'ineq', 'fun': lambda v: 1-v.sum()},
                           method='SLSQP', options={'ftol': 1e-11})
            self.assertTrue(ref.success)
            # Well above the optimizer's stopping tolerance in objective units.
            self.assertAlmostEqual(loss(got), ref.fun, delta=1e-8)
            self.assertTrue(np.all(got >= 0) and got.sum() <= 1+1e-14)

    def test_embargo_and_delayed_page(self):
        t = np.array([self.t, self.t + 20*24*60])
        model = sb.fit(t, *sample(t))
        def at(now, arrived):
            return model.lookup(np.array([now]), np.array([arrived]), np.array([0]))[0]
        np.testing.assert_array_equal(at(self.release-1, self.release-1), 0.)
        np.testing.assert_array_equal(at(self.release+180, self.release-1), 0.)
        # 100 w = 100 - 1000 w for a single storm.
        w = at(self.release, self.release)
        np.testing.assert_allclose(w[:, 0], 1/11)
        np.testing.assert_array_equal(w[:, 1:], 0.)
        with self.assertRaises(ValueError):
            at(self.t, self.t+1)

    def test_repeated_hours_no_extra_weight_or_leakage(self):
        t = np.array([self.t, self.t+60, self.t+7*24*60+60, self.t+35*24*60])
        start, trial, inputs, y = sample(t)
        # One storm including a gap of exactly a week, then a second storm.
        model = sb.fit(t, start, trial, inputs, y)
        self.assertEqual(len(model.ready), 2)
        self.assertEqual(model.ready[0], self.release+7*24*60+60)
        np.testing.assert_allclose(model.weights[1, :, :, 0], 1/11)
        y[3] -= 30.
        other = sb.fit(t, start, trial, inputs, y)
        np.testing.assert_array_equal(model.weights[:2], other.weights[:2])
        self.assertFalse(np.array_equal(model.weights[2], other.weights[2]))
        np.testing.assert_array_equal(other.lookup(t, t, np.zeros(len(t), int))[:3], 0.)

    def test_outages_and_leads_are_separate(self):
        t = np.array([self.t])
        start, trial, inputs, y = sample(t)
        inputs[:, 2, 3] = -60.
        start[:, 4] = -20.
        m = sb.fit(t, start, trial, inputs, y)
        self.assertEqual(m.weights[1, 2, 3, 0], 0.)
        np.testing.assert_array_equal(m.weights[1, 4], 0.)
        self.assertGreater(m.weights[1, 2, 4, 0], 0.)
        self.assertGreater(m.weights[1, 1, 3, 0], 0.)
        np.testing.assert_array_equal(sb.regime([5, 1445, 7200, 5, 5, 5],
                                                [5, 1445, 7200, 2885, 5, 5],
                                                [5, 5, 5, 5, 7200, 185]), np.arange(6))

    def test_issue_uses_available_level_and_page_only(self):
        t = np.array([self.t])
        model = sb.fit(t, *sample(t))
        now = np.full(4, self.release+60)
        seen = np.array([self.release-1, self.release, self.release, self.release])
        _, point, inputs, _ = sample(now)
        initial = point[:, 0].copy()
        # Only the second and fourth queries have both an eligible estimate
        # and a mature page. The exact -50 nT boundary is included.
        result = sb.predict(model, now, seen, [np.full(4, 5)]*3,
                            np.array([-60., -50., -49., -51.]), initial, inputs[:, 0])
        np.testing.assert_allclose(result[[1, 3]], -60 + 10/11)
        np.testing.assert_array_equal(result[[0, 2]], -60.)
        np.testing.assert_array_equal(initial, -60.)
        with self.assertRaises(ValueError):
            sb.regime([5], [np.nan], [5])
        with self.assertRaises(ValueError):
            sb.predict(model, now, seen, [np.full(4, 5)]*3, np.zeros(4), initial, inputs)

    def test_bad_grid_and_seals(self):
        t = np.array([self.t, self.t+60])
        for bad in (t[::-1], t+1, t*0, t+4000000):
            with self.assertRaises(ValueError):
                sb.fit(bad, *sample(t))
        start, trial, inputs, y = sample(t)
        y[1, 2, 0] = -80.
        with self.assertRaises(ValueError):
            sb.fit(t, start, trial, inputs, y)
        inputs[1, 0, 2, 1] = np.nan
        with self.assertRaises(ValueError):
            sb.fit(t, start, trial, inputs, sample(t)[3])
        with self.assertRaises(ValueError):
            sb.fit(t, *sample(t[:1]))
        for key in ('HOLD_SCORES', 'STORM_ALLOW_POST2019'):
            with patch.dict(os.environ, {key: '1'}), self.assertRaises(ValueError):
                sb.fit(t, *sample(t))


if __name__ == '__main__':
    unittest.main()
