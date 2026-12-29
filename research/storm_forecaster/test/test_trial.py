"""Small, independent checks for the development trial. No archive required."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import ndtri

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import storm_trial as trial
import trial_sensitivity as sensitivity


def inputs(n):
    p = np.array([.01, .05, .25, .50, .75, .95, .99])
    d = dict(prob=p, tail=np.zeros(n), ref=np.zeros((n, 4, 7)),
             new=np.zeros((n, 8)), q=np.tile(ndtri(p), (n, 8, 1)))
    for name in ('last', 'level', 'driver_now', 'kind', 'dst_age'):
        d[name] = np.zeros(n)
    for name in ('field_age', 'plasma_age', 'index_age', 'level_error', 'view'):
        d[name] = np.ones(n)
    for name in ('p_15', 'p_30b', 'p_60b', 'offset', 'mean_offset'):
        d[name] = np.full(n, np.nan)
    return d


class Trial(unittest.TestCase):
    def test_recovery_thresholds_use_stored_precision(self):
        d = inputs(4)
        d['new'][:] = -190.
        d['core'] = np.full((4, 7), -150.)
        d['plasma_age'][:] = 288
        d['level_error'][:] = 4.
        # The first two values round to the threshold in the table.
        # The nearest Float32 on the weaker side must still switch it off.
        d['level'][:] = [-149.9999999, -150., np.nextafter(np.float32(-150), np.float32(0)), -150.]
        d['dst_change_1'] = np.array([-40., -39.9999999, -40.,
                                      np.nextafter(np.float32(-40), np.float32(0))])
        bias = np.zeros((4, 7))
        live, _ = trial.adjusted(d, bias, plasma_recovery=True)
        stored = dict(d, level=d['level'].astype(np.float32), dst_change_1=d['dst_change_1'].astype(np.float32))
        replay, _ = trial.adjusted(stored, bias, plasma_recovery=True)
        np.testing.assert_array_equal(live, replay)
        np.testing.assert_array_equal(live[:, 0], [-170., -170., -190., -190.])

    def test_plasma_recovery_bounds_age_severity_and_direction(self):
        d = inputs(16)
        d['level'][:] = -150
        d['dst_change_1'] = np.full(16, -40.)
        d['level_error'][:] = 4.
        d['new'][:] = -190
        d['new'][:, 7] = -200
        d['core'] = np.full((16, 7), -150.)
        d['core'][:, 0] = -210.
        d['plasma_age'][:] = 288
        d['plasma_age'][:4] = [36, 162, 288, 1440]
        d['field_age'][1] = d['index_age'][1] = 2
        d['level_error'][3:7] = [1e200, 2., 0., np.nan]
        d['level'][7] = -149.99
        d['dst_change_1'][8:11] = [-39.99, np.nan, -np.inf]
        d['field_age'][11:13] = [3, -1]
        d['index_age'][13:15] = [3, -1]
        d['plasma_age'][15] = np.nan
        bias = np.zeros((16, 7))
        old, ranges = trial.adjusted(d, bias, adaptive=True)
        point, q = trial.adjusted(d, bias, plasma_recovery=True)
        expected = old.copy()
        expected[1:5, 1:7] += np.array([10., 20., 20., 8.])[:, None]
        np.testing.assert_array_equal(point, expected)
        np.testing.assert_array_equal(q, ranges)
        np.testing.assert_array_equal(d['new'], old)
        d['y'] = np.full((16, 7), -500.)
        d['kind'][:] = 5
        np.testing.assert_array_equal(trial.adjusted(d, bias, plasma_recovery=True)[0], expected)
        d['core'][2, 1] = np.nan
        with self.assertRaisesRegex(ValueError, 'nonfinite recovery'):
            trial.adjusted(d, bias, plasma_recovery=True)
        d['core'] = d['core'][:1]
        with self.assertRaisesRegex(ValueError, 'seven equation'):
            trial.adjusted(d, bias, plasma_recovery=True)

    def test_pressure_sign_horizon_and_missing_measurements(self):
        d = inputs(8)
        d['level'][:] = -50
        d['driver_now'][:] = 2
        d['new'][:] = -100
        d['q'] = 10*d['q'] - 100
        d['ref'][:, 1] = -100
        # The three root-pressure windows last 15, 15 and 30 minutes.
        # Their means of 1, 3 and 2 give P=4 and weight (16-9)/(16+9).
        d['p_15'][:] = 1.
        d['p_30b'][:] = 3.
        d['p_60b'][:] = 2.
        d['p_30b'][1] = d['p_60b'][1] = 1.
        d['p_15'][2] = np.nan
        d['field_age'][3] = d['plasma_age'][4] = 3
        d['driver_now'][5] = 1.99
        d['level'][6] = -49.99
        d['p_60b'][7] = -1.
        original, ranges = trial.adjusted(d, np.zeros((8, 7)))
        point, q = trial.adjusted(d, np.zeros((8, 7)), adaptive=True)
        expected = original.copy()
        # At the threshold the Gaussian density is 1/sqrt(2*pi).
        ramp = np.array([1/3, 2/3, 1.])*10/np.sqrt(2*np.pi)
        expected[0, 4:7] -= 7/25*ramp
        expected[0, 7] = expected[0, 6]
        expected[1, 4:7] += 8/10*ramp
        np.testing.assert_allclose(point, expected, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(q, ranges)
        np.testing.assert_array_equal(d['new'], original)

    def test_old_offset_and_uncertainty_in_actual_hours(self):
        d = inputs(6)
        d['level_error'][:] = 0
        d['dst_age'][:] = [11, 12, 59, 72, 72, 72]
        d['offset'][:] = 7.
        d['mean_offset'][:] = 2.
        d['index_age'][4] = 3
        d['level_error'][5] = 1.
        point, q = trial.adjusted(d, np.zeros((6, 7)), adaptive=True)
        # Four hours old gives 30% shrinkage. The last lead gets half.
        np.testing.assert_allclose(point[:, 0], [0, 0, -1.5, -2.5, 0, 0], atol=1e-12, rtol=0)
        np.testing.assert_array_equal(point[:, 6], point[:, 0]/2)
        np.testing.assert_array_equal(point[:, 7], point[:, 0])
        # A 1 nT standard deviation combined with four 1 nT increments.
        np.testing.assert_allclose(q[2, 0], -1.5+np.sqrt(5)*ndtri(d['prob']), rtol=1e-12)
        np.testing.assert_array_equal(q[[0, 4, 5]], d['q'][[0, 4, 5]])
        np.testing.assert_array_equal(q[:, 1:], d['q'][:, 1:])
        self.assertTrue((np.diff(q, axis=2) > 0).all())

    def test_uncertain_onset_uses_only_available_inputs(self):
        d = inputs(3)
        d['dst_age'][:] = 48
        d['level_error'][:] = 0
        d['level'][1] = -50
        d['new'][:] = [-30, -50, -75, -100, -200, -300, -400, -400]
        d['ref'][:, 1] = -40.
        d['index_age'][2] = 1440
        p, q = trial.adjusted(d, np.zeros((3, 7)), adaptive=True)
        np.testing.assert_array_equal(p[0], [-30, -50, -66.25, -70, -120, -170, -220, -400])
        np.testing.assert_array_equal(p[1:], d['new'][1:])
        d.update(y=np.full((3, 7), -500.), kind=np.arange(3), view=np.zeros(3))
        repeated = trial.adjusted(d, np.zeros((3, 7)), adaptive=True)
        np.testing.assert_array_equal(p, repeated[0])
        np.testing.assert_array_equal(q, repeated[1])
        d['p_60b'] = np.ones(1)
        with self.assertRaises(ValueError):
            trial.adjusted(d, np.zeros((3, 7)), adaptive=True)

    def test_clock_maturity_and_interpolation(self):
        # At 00:15 take 3/4 of the midnight estimate and 1/4 of 01:00.
        # An earlier day outside the window and outcomes of this day cannot contribute.
        d, query = inputs(6), inputs(1)
        d['t'] = np.array([0, 24, 2160, 2161, 2184, 2185])
        d['minute'] = (d['t'] + 1)*60
        d['y'] = np.repeat(np.array([6., 3., 5., -70., -999., -999.])[:, None], 7, axis=1)
        d['y'][1, 6] = np.nan
        query['t'] = np.array([2184])
        query['minute'] = (query['t'] + 1)*60 + 15
        query['arrived'] = query['minute']
        first = .75*(3+5)/32 - .25*15/31
        end = .75*5/31 - .25*15/31
        expected = np.array([[first]*6 + [end]])
        self.assertTrue(np.array_equal(trial.clock_correction(d, query), expected))
        d['y'][4:] = 500.
        self.assertTrue(np.array_equal(trial.clock_correction(d, query), expected))
        with self.assertRaises(ValueError):
            trial.clock_correction(d, dict(query, view=np.zeros(1)))
        d['minute'][1] += 5
        with self.assertRaises(ValueError):
            trial.clock_correction(d, query)

    def test_cold_start_and_clock_boundaries(self):
        d = inputs(3)
        d.update(t=np.array([0, 24, 48]), minute=np.array([60, 1500, 2940]), y=np.ones((3, 7)))
        d['arrived'] = d['minute']
        d['level'][1] = -30.
        b = trial.clock_correction(d, d)
        self.assertTrue((b[:2] == 0).all())
        self.assertTrue((b[2] == 1/31).all())
        d['driver_now'][0] = 2.
        self.assertFalse(trial.clock_correction(d, d).any())

    def test_delayed_page_cannot_supply_unresolved_errors(self):
        d = inputs(2)
        d.update(t=np.array([0, 24]), minute=np.array([60, 1500]),
                 y=np.repeat([[3.], [9.]], 7, axis=1))
        q = inputs(3)
        # The first outcome from yesterday's 01 UTC forecast is final at 03:05.
        q.update(t=np.full(3, 48), minute=np.full(3, 2940), arrived=np.array([1624, 1625, 185]))
        bias = trial.clock_correction(d, q)
        np.testing.assert_array_equal(bias[0], np.full(7, 3/31))
        np.testing.assert_array_equal(bias[1], [12/32] + [3/31]*6)
        np.testing.assert_array_equal(bias[2], [3/31] + [0.]*6)
        d['y'][1, 1:] = -15.
        np.testing.assert_array_equal(bias, trial.clock_correction(d, q))
        q['arrived'][0] = q['minute'][0]+1
        with self.assertRaises(ValueError):
            trial.clock_correction(d, q)

    def test_observable_switches_and_lowest(self):
        d = inputs(10)
        d['new'][:, 7] = -10
        d['ref'][:, 1] = -72
        d['last'][:] = -30
        d['field_age'][:4] = [84, 85, 85, 85]
        d['index_age'][2] = 3
        d['level_error'][3] = 0
        d['driver_now'][4:7] = 2
        d['plasma_age'][5] = 3
        d['level'][6:] = [-100, -50, -49, -50]
        d['index_age'][7:] = 1440
        d['level_error'][7:] = np.nan
        d['dst_age'][9] = 289
        out, _ = trial.adjusted(d, np.zeros((10, 7)))
        expected = d['new'].copy()
        expected[1, [0, 7]] = -15
        expected[[4, 7]] = [0, -6, -12, -18, -24, -30, -36, -36]
        np.testing.assert_array_equal(out, expected)
        self.assertTrue((d['new'][:, 7] == -10).all())
        # During a predicted recovery, the lost minute index makes the
        # starting level uncertain. Only that branch receives half the share.
        d['ref'][:, 1] = -36
        expected[4] = [0, -3, -6, -9, -12, -15, -18, -18]
        expected[7] = [0, -1.5, -3, -4.5, -6, -7.5, -9, -10]
        out, _ = trial.adjusted(d, np.zeros((10, 7)))
        np.testing.assert_array_equal(out, expected)
        d['ref'][4, 1, 6] = np.nan
        with self.assertRaises(ValueError):
            trial.adjusted(d, np.zeros((10, 7)))

    def test_clock_taper_only_uses_the_initial_forecast(self):
        d = inputs(5)
        d['new'][:, 7] = [0., -15., -30., -60., -150.]
        out, _ = trial.adjusted(d, np.full((5, 7), 4.))
        np.testing.assert_array_equal(out[:, 0], [4., 3., 2., 2., 2.])
        np.testing.assert_array_equal(out[:, 7], d['new'][:, 7])

    def test_one_sided_gap_and_unchanged_storm_odds(self):
        d = inputs(6)
        d['index_age'][:] = d['dst_age'][:] = [12, 13, 288, 289, 24, 24]
        d['field_age'][4] = d['plasma_age'][4] = 2
        d['q'][:, 0] -= 29
        d['q'][5, 0] -= 1
        _, q = trial.adjusted(d, np.zeros((6, 7)))
        np.testing.assert_array_equal(q[:, 0, 5]-d['q'][:, 0, 5], [0, 1, 1, 0, 0, 0])
        np.testing.assert_array_equal(q[:, 0, :4], d['q'][:, 0, :4])
        np.testing.assert_array_equal(q[:, 1:], d['q'][:, 1:])
        for lim in (-30, -50, -100, -200):
            p = lambda x: trial.score.below(x[:, 0], d['prob'], d['tail'], lim)
            np.testing.assert_array_equal(p(q), p(d['q']))

    def test_severity_mixture(self):
        d = inputs(3)
        d['q'] = 10*d['q'] - 100
        d['q'][0, :7] += 100
        d['ref'][0, 3, 4] = -125  # Fifth hour is the Burton minimum.
        d['ref'][1, 3] = -75
        d['ref'][2, 3] = -1000  # No resolvable mass inside the band.
        def evaluate(x):
            p = [trial.score.below(d['q'][:, k], d['prob'], d['tail'], x) for k in range(8)]
            return trial.window_chance(d, x, p), np.max(p, axis=0)
        p, original = evaluate(-125.)
        # Symmetric translated distribution in [-200,-50] splits the mass in half.
        lo, hi = evaluate(-200.)[1], evaluate(-50.)[1]
        self.assertAlmostEqual(p[0], (original[0]+lo[0]+hi[0])/3, places=13)
        self.assertEqual(p[1], original[1])
        self.assertEqual(p[2], original[2])
        for x in (-300, -200, -50, -30):
            changed, original = evaluate(x)
            np.testing.assert_array_equal(changed, original)
        values = np.stack([evaluate(x)[0] for x in range(-201, -48, 5)])
        self.assertTrue((np.diff(values, axis=0) >= 0).all())

    def test_sealed_experiment(self):
        with patch.object(trial.train, 'post2019_allowed', return_value=True):
            with self.assertRaises(ValueError):
                trial.main()

    def test_both_checks_run_and_report_failures(self):
        with (patch.object(trial.train, 'post2019_allowed', return_value=False),
              patch.object(trial.score, 'collect', return_value={}),
              patch.object(trial, 'clock_correction'),
              patch.object(trial, 'adjusted', return_value=(None, None)),
              patch.object(trial, 'comparison'),
              patch.object(trial.score, 'report', side_effect=trial.score.FullHourCheckError('C3')) as hours,
              patch.object(trial.score_lost, 'report') as gaps):
            with self.assertRaisesRegex(trial.score.FullHourCheckError, 'C3'):
                trial.main(check_full=True, check=True)
            self.assertTrue(hours.call_args.kwargs['check'])
            self.assertEqual(list(hours.call_args.kwargs['expected_years']), list(range(2014, 2020)))
            self.assertTrue(gaps.call_args.kwargs['check'])
            gaps.side_effect = trial.score_lost.OutageCheckError('C8')
            with self.assertRaisesRegex(trial.score_lost.OutageCheckError, 'C3\nC8'):
                trial.main(check_full=True, check=True)

    def test_weekly_loss(self):
        # The best reference switches when the second week is removed.
        e = np.array([[0., 2., 0., 2.5], [0., 2., 2.5, 0.]])
        self.assertEqual(sensitivity.weekly_loss(e, [3, 4]), 'persists')
        self.assertEqual(sensitivity.weekly_loss(e, [3, 3]), 'one week')
        e[0, 1] = 0.  # A tie is sufficient to reverse a loss.
        e[1, 1] = 3.
        self.assertEqual(sensitivity.weekly_loss(e, [3, 4]), 'reverses')
        e[1, 1] = 0.
        self.assertIsNone(sensitivity.weekly_loss(e, [3, 4]))
        with self.assertRaises(ValueError):
            sensitivity.weekly_loss(e, [3])

    def test_invalid_window_probability_is_rejected(self):
        d = inputs(3)
        d.update(t=np.arange(3))
        # At the median each hour has probability 1/2. The chance of any
        # crossing may not be smaller, and the score needs one value per row.
        for bad in (np.ones(2), np.full(3, .49), np.full(3, 1.01), np.full(3, np.nan)):
            with self.assertRaisesRegex(ValueError, 'invalid probability'):
                trial.score.warnings(d, {}, np.ones(3), levels=(0.,),
                                     window_probability=lambda level, p: bad)

    def test_reselect_references_after_deletion(self):
        # A and B each win one group. Removing A leaves a trial error of
        # two against one. Removing B gives one against zero.
        e = np.array([[0., 1., 0., 4.], [0., -1., 0., -4.], [0., 2., 3., 1.]])
        omit, interval = sensitivity.grouped(e, [0, 0, 1])
        np.testing.assert_array_equal(omit, [1., 1.])
        # Drawing both groups gives sqrt(2) - sqrt(3). Drawing the same
        # group twice gives 1. The paired bootstrap must recover both ends.
        np.testing.assert_allclose(interval, [np.sqrt(2)-np.sqrt(3), 1.], rtol=1e-14)
        with self.assertRaises(ValueError):
            sensitivity.grouped(e, [0, 0, 0])
        with self.assertRaises(ValueError):
            sensitivity.grouped(e, [0, 1])


if __name__ == '__main__':
    unittest.main(verbosity=2)
