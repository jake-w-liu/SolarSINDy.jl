"""Synthetic research regressions. Pass the research folder as an optional argument."""
import io
import json
import os
import runpy
from contextlib import redirect_stdout
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

SOURCE = Path(__file__).resolve().parents[1]
if __name__ == '__main__' and len(sys.argv) > 1 and not sys.argv[1].startswith('-'):
    SOURCE = Path(sys.argv.pop(1))
sys.path.insert(0, str(SOURCE.resolve()))
HOME = tempfile.TemporaryDirectory()
ROOT = Path(HOME.name)
TABLE = ROOT/'table'
TABLE.mkdir()
ARCHIVE = ROOT/'archive'
ARCHIVE.mkdir()
os.environ.update(STORM_HOME=str(ROOT),STORM_TABLE=str(TABLE),STORM_ARCHIVE_STORE=str(ARCHIVE),
                  STORM_SHOWN_STORE=str(ARCHIVE),STORM_OLD=str(ROOT/'present.pkl'),VIEW='0',BOOT='500',WORKERS='1')
for key in ('STORM_ALLOW_POST2019','HOLD_SCORES'):
    os.environ.pop(key,None)
import train
import score
import score_lost
import score_training
import score_unseen
import check_months


def write(path, values, dtype='f4'):
    np.asarray(values,dtype=dtype).tofile(path)


def make_rows(minute):
    t=minute//60 - 1
    write(TABLE/'issues.i64', minute,'i8')
    write(TABLE/'arrived.i64', minute,'i8')
    write(TABLE/'known_hours.i64',t,'i8')
    write(TABLE/'kinds.i8',np.zeros(len(t)),'i1')
    write(TABLE/'views.i8',np.zeros(len(t)),'i1')
    write(TABLE/'wind_bin.i64',(minute-5)//5,'i8')
    write(TABLE/'wind_size.f32', np.ones(len(t)))
    return t


def make_run(label,train_bounds,test_bounds,**kwargs):
    f=ROOT/'runs'/label
    f.mkdir(exist_ok=True,parents=True)
    (f/'split.json').write_text(json.dumps(dict(train=train_bounds,test=test_bounds,**kwargs)))
    write(f/'left_out.u8',np.zeros(220000),'u1')
    return f


class Split(unittest.TestCase):
    def test_calendar(self):
        minutes=60*(np.array([720,8752,8753,8760,166368,166560,219136,219136,219137])+1)
        minutes[-2]+=5
        make_rows(minutes)
        f=make_run('origin',[720,166368],[166560,219143])
        tr,te,fold,hour,*_=train.split_masks(str(f))
        np.testing.assert_array_equal(np.flatnonzero(tr),[0,1,3,4])
        np.testing.assert_array_equal(np.flatnonzero(te),[5,6])
        self.assertEqual(fold[3],1996%5)
        self.assertEqual(train.last_target_hour(minutes[-3]),219143)
        self.assertEqual(train.last_target_hour(minutes[-2]),219144)
        self.assertFalse((tr&te).any())
        bins=(minutes-5)//5
        bins[3]=8760*12-1
        bins[4]=0
        write(TABLE/'wind_bin.i64',bins,'i8')
        self.assertFalse(train.wind_targets_in_year(hour)[3])
        self.assertFalse(train.wind_targets_in_year(hour)[4])
        for stage in ('targets','wind'):
            (TABLE/(stage+'_last_hour.txt')).write_text('219143')
        train.preflight(str(f),720,166368)
        with self.assertRaises(ValueError):
            train.preflight(str(f),720,166367)

    def test_gap(self):
        train.read_split(make_run('gap',[720,900],[1076,1800]))
        with self.assertRaises(ValueError):
            train.read_split(make_run('nogap',[720,900],[1075,1800]))

    def test_holdout(self):
        t=make_rows(np.arange(1001,1601)*60)
        f=make_run('held',[1000,1599],[1000,1599],leave_out=-200)
        with self.assertRaises(ValueError):
            train.split_masks(str(f))
        y=np.zeros((len(t),7))
        write(TABLE/'targets.f32',y)
        with self.assertRaises(ValueError):
            train.split(str(f))
        y[300,3]=-210.
        write(TABLE/'targets.f32',y)
        train.split(str(f))
        tr,te,*_=train.split_masks(str(f))
        np.testing.assert_array_equal(t[te],np.arange(1304-72,1304+73))
        self.assertFalse(np.any(tr&te))
        self.assertFalse(tr[300])
        protected=np.fromfile(f/'left_out_targets.u8','u1')
        np.testing.assert_array_equal(np.flatnonzero(protected),np.arange(1233,1384))
        train_hours=set((t[tr,None]+np.arange(1,8)).ravel())
        test_hours=set((t[te,None]+np.arange(1,8)).ravel())
        self.assertFalse(train_hours & test_hours)
        self.assertTrue(tr[t==1225].all() and tr[t==1383].all())
        bins=(t+1)*12-1
        bins[t==1383]=1370*12
        write(TABLE/'wind_bin.i64',bins,'i8')
        self.assertFalse(train.wind_targets_in_year(t,str(f))[t==1383].any())
        protected[1304]=0
        write(f/'left_out_targets.u8',protected,'u1')
        with self.assertRaises(ValueError):
            train.split_masks(str(f))

    def test_interpolated_holdout(self):
        issues=np.array([60*101,60*102+5,60*111])
        protected=train.held_target_hours(issues,np.array([True,True,False]),130)
        np.testing.assert_array_equal(np.flatnonzero(protected),np.arange(101,110))
        overlaps=train.overlaps(protected,np.array([99,100,109,110]),np.array([100,101,115,116]))
        np.testing.assert_array_equal(overlaps,[False,True,True,False])

    def test_seal(self):
        make_run('origin',[720,166368],[166560,219143])
        make_run('held',[1000,1599],[1000,1599],leave_out=-200)
        f=make_run('sealed',[720,218952],[219144,227927])
        with self.assertRaisesRegex(ValueError,'sealed'):
            train.read_split(str(f))
        with self.assertRaisesRegex(ValueError,'sealed'):
            score.collect(['absent'],(2014,2020))
        with self.assertRaisesRegex(ValueError,'sealed'):
            check_months.run('sealed',0)
        with patch.dict(os.environ,HOLD_SCORES='1'):
            for func,args in ((score.collect,(['absent'],(2014,2019))),
                              (score_training.collect,('origin',)),(score_unseen.rows,('held',0))):
                with self.assertRaisesRegex(ValueError,'HOLD_SCORES'):
                    func(*args)


class Calibration(unittest.TestCase):
    def test_capped_second_equation(self):
        # At hour seven the two weights grow as x and x/10. Once the first
        # weight saturates at 0.8, x = 4 is a local minimum. The global
        # minimum solves (2x - 0.2)^2 + (x/10 - 0.4)^2 before that cap.
        level = np.array([-200., -110.])
        delta = np.zeros((2, 8))
        target = np.zeros_like(delta)
        delta[:, 6] = [2., 1.]
        target[:, 6] = [.2, .4]
        fit = train.fit_opinion_slope
        self.assertAlmostEqual(fit(level, delta, target), .44 / 4.01)
        self.assertEqual(fit(level, delta, -target), 0.)
        self.assertEqual(fit(level, delta * 0, target), 0.)
        self.assertEqual(fit(level, delta, 10 * target), 5.)
        # The fallback beyond the training depths remains active at zero slope.
        w = train.opinion_weight(0., -135., level)
        np.testing.assert_allclose(w[0], np.r_[.8 * np.arange(7) / 6, 0.])
        np.testing.assert_array_equal(w[1], 0.)

    def test_opinion_against_direct_loss(self):
        # Independent check at all caps, endpoints and stationary points.
        rng = np.random.default_rng(123)
        for _ in range(25):
            level = rng.choice([-90., -110., -160., -300.], 6)
            delta, target = rng.normal(size=(2, 6, 8))
            trial = train.fit_opinion_slope(level, delta, target)
            def loss(x):
                w = train.opinion_weight(x, -np.inf, level)
                return np.sum((w * delta - target)[:, :7] ** 2)
            cuts = {0., 5.}
            for z in level[level < -100.]:
                for hour in range(1, 7):
                    cuts.add(min(5., 480 / ((-100. - z) * hour)))
            cuts = sorted(cuts)
            candidates = list(cuts)
            for a, b in zip(cuts, cuts[1:]):
                mid = (a + b) / 2
                l, m, r = loss(a), loss(mid), loss(b)
                curvature = l + r - 2 * m
                if curvature > 1e-12:
                    candidates.append(np.clip(mid + (b-a) * (l-r) / (4 * curvature), a, b))
            self.assertGreaterEqual(trial, 0.)
            self.assertLessEqual(trial, 5.)
            self.assertAlmostEqual(loss(trial), min(map(loss, candidates)), places=9)

    def test_inverse(self):
        prob=train.PROB
        q=np.array([[-100,-60,-20,5,11,20,30],[-100,-60,-10,-5,11,20,30]],float)
        tails=np.array([0.,.8])
        for p in (.0005,.01,.123,.4,.5,.95,.99,.9995):
            x=score.quantiles(q,prob,tails,[p])[:,0]
            np.testing.assert_allclose(score.below(q,prob,tails,x),[p,p],atol=1e-12,rtol=0)
        actual=score.below(q,prob,tails,-9.)
        self.assertLess(np.max(actual),.353)
        self.assertGreater(score.below(q.min(0)[None,:],prob,.8,-9.)[0],.428)

    def test_causal_ranges(self):
        q=np.broadcast_to([-60.,-30.,-9.,0.,9.,30.,60.],(9,8,7))
        d=dict(minute=60*np.arange(9),q=q,y=np.full((9,7),40.),level_error=np.zeros(9),nominal_nt=q[:,:7],gap_nt=np.full((9,7),.02))
        lo,hi,width=score.corrected_ranges(d,1,0,np.log(1.3)/.9)
        self.assertAlmostEqual(width[1],1.3)
        self.assertAlmostEqual(hi[1],39.)
        self.assertLess(hi[1],40.)
        self.assertGreater(width[2],width[1])
        for h,view,first in ((1,1,3),(4,0,4),(4,1,6),(7,0,7)):
            width=score.corrected_ranges(d,h,view)[2]
            np.testing.assert_array_equal(width[:first],1.)
            self.assertAlmostEqual(width[first],np.exp(.009))
            perm=np.random.default_rng(42).permutation(len(width))
            shuffled={k:a[perm] for k,a in d.items()}
            np.testing.assert_array_equal(score.corrected_ranges(shuffled,h,view)[2],width[perm])
        d['y'][0]=np.nan
        np.testing.assert_array_equal(score.corrected_ranges(d,1,0)[2][:2],1.)
        d['y'][0]=40.
        d['level_error'][:]=7.
        learned=30**2
        expected=np.sqrt(learned*1.30**2+(7**2-4**2)*score.norm.ppf(.95)**2)
        self.assertAlmostEqual(score.corrected_ranges(d,1,0,np.log(1.3)/.9)[1][1],expected)

    def test_width_before_spacing(self):
        raw=np.array([-1.,-.0001,-.00001,0.,.00001,.0001,1.])
        d=dict(minute=np.array([0,60]),y=np.full((2,7),40.),level_error=np.zeros(2),
               nominal_nt=np.broadcast_to(20*raw,(2,7,7)),gap_nt=np.full((2,7),.020))
        lo,hi,width=score.corrected_ranges(d,1,0,np.log(1.3)/.9)
        self.assertAlmostEqual(width[1],1.30)
        self.assertAlmostEqual(lo[1],-.0026)
        self.assertAlmostEqual(hi[1],.0774)

    def test_false_warning_ties(self):
        free=np.ones(3,bool)
        event=np.zeros(3,bool)
        ref=np.array([-70.,-5.,-3.])
        tied=score.announced(np.full(3,.2),ref,event,free,-50.)
        self.assertEqual(tied[2:],(1,0))
        untied=score.announced(np.array([.3,.2,.1]),ref,event,free,-50.)
        self.assertEqual(untied[2:],(1,1))

    def test_lost_coverage_before_rounding(self):
        # 196/231 prints as 85% when rounded to whole percentages. Hour 2
        # is exactly at the limit. Hour 3 lacks the 200 required outcomes.
        n=231
        y=np.zeros((n,7))
        y[196:,0]=3.
        y[170:200,1]=3.
        y[200:,1]=np.nan
        y[169:199,2]=3.
        y[199:,2]=np.nan
        d=dict(minute=60*np.arange(n),t=np.arange(n),kind=np.full(n,3),view=np.ones(n),
               y=y,last=np.ones(n),level=np.zeros(n),core=np.zeros((n,7)),new=np.zeros((n,8)),
               ref=np.ones((n,4,7)),q=np.broadcast_to(np.arange(-3,4),(n,8,7)))
        d.update({k:np.ones(n) for k in ('arrived','field_age','plasma_age','index_age','dst_age')})
        out=io.StringIO()
        with patch.object(score_lost,'collect',return_value=d),redirect_stdout(out):
            score_lost.main(1995,1995,['synthetic'])
        self.assertIn('84.85% (196/231)',out.getvalue())
        self.assertIn('85.00% (170/200)',out.getvalue())
        self.assertIn("loss cells below 85% with at least 200 targets: [('wind lost', 'all', 1, 196, 231)]\n",
                      out.getvalue())

    def test_quarter_range_and_strict_error(self):
        # One miss either side of an exact boundary must count, including
        # 1901/2001, which still prints as 95.00%. No C8 size cutoff here.
        size = 2001
        n = size * 4 + 1
        minute = 60*np.arange(n) + np.r_[np.repeat([10,15,40,45], size), 10]
        kind = np.zeros(n)
        kind[-1] = 3
        y = np.zeros((n,7))
        q = np.tile(np.arange(-3.,4.), (n,8,1))
        q[1700:size,0] += 3
        q[1700:size,1] += 3
        q[1900:size,2] += 3
        q[1901:size,3] += 3
        q[size:-1] -= 2  # Upper endpoint is inclusive.
        for offset in (size, 2*size, 3*size):
            q[offset:offset+101] -= 1
        q[-1] += 3
        q[:101,5:] += 3
        ref = np.ones((n,4,7))
        ref[-1,0,0] = 0.  # A tie is allowed for a loss cell.
        ref[size-1,3,1] = np.nan
        y[size-1,2] = np.nan
        ref[size:2*size,1,5] = 0    # Equal to the candidate in just this quarter.
        y[2*size:3*size,3] = np.nan
        y[3*size+20:-1,6] = np.nan  # Only 20 paired targets, all missed.
        d = dict(minute=minute, t=np.arange(n), kind=kind, view=np.ones(n),
                 y=y, last=np.ones(n), level=np.zeros(n), core=np.zeros_like(y),
                 new=np.zeros((n,8)), ref=ref, q=q)
        d.update({k:np.ones(n) for k in ('arrived','field_age','plasma_age','index_age','dst_age')})
        d['new'][-1,1] = 2
        out = io.StringIO()
        with patch.object(score_lost, 'collect', return_value=d), redirect_stdout(out):
            score_lost.main(1995,1995,['synthetic'])
        lines = out.getvalue().splitlines()
        self.assertIn("C10 quarter coverage outside 85-95%: [('5 to 10 min after the hour', 1, 1700, 2001), "
                      "('5 to 10 min after the hour', 4, 1901, 2001), "
                      "('45 to 55 min after the hour', 7, 0, 20)]", lines)
        self.assertIn("C10 quarter RMSE tied or worse: [('15 to 25 min after the hour', 6)]", lines)
        self.assertIn("C10 quarters without paired targets: [('30 to 40 min after the hour', 4)]", lines)
        self.assertIn("loss cells below 85% with at least 200 targets: []", lines)
        self.assertIn("Overlapping loss cells with 1-29 targets, higher RMSE in 1 of 6.", lines)
        self.assertIn("loss cells above best RMSE with 1-29 targets: [('wind lost', 'all', 2, 1)]", lines)

    def test_missing_other_targets(self):
        n=36
        y=np.zeros((n,7)); y[:6,6]=np.nan
        d=dict(minute=60*np.arange(n)+5,t=np.arange(n),kind=np.zeros(n),view=np.zeros(n),
               y=y, last=np.ones(n),level=np.zeros(n),core=np.zeros((n,7)),new=np.zeros((n,8)),
               ref=np.ones((n,4,7)),q=np.broadcast_to(np.arange(-3,4),(n,8,7)))
        d.update({k:np.ones(n) for k in ('arrived','field_age','plasma_age','index_age','dst_age')})
        out=io.StringIO()
        with patch.object(score_lost,'collect',return_value=d),redirect_stdout(out):
            score_lost.main(1995,1995,['synthetic'])
        self.assertIn('1h n=36 ',out.getvalue())
        self.assertIn('7h n=30 ',out.getvalue())

    def test_reject_invalid_candidate_before_comparison(self):
        d = dict(t=np.arange(30), new=np.zeros((30,8)),
                 q=np.tile(np.arange(-3.,4.), (30,8,1)))
        for field, index, value in [('new', (1,0), np.nan), ('q', (0,0,1), np.inf),
                                    ('q', (1,6,5), 1.)]:
            broken = dict(d)
            broken[field] = d[field].copy()
            broken[field][index] = value
            for report in (score_lost.report, lambda data: score.report(data, ['norm'])):
                with self.assertRaisesRegex(ValueError, 'finite predictions'):
                    report(broken)

    def test_full_hour_checks(self):
        # A perfect point forecast on 1,000 hours, with exactly 90% coverage.
        # There are 500 hours on each side of the first year boundary.
        n = 1000
        t = np.arange(8760-500, 8760+500)
        d = dict(t=t, run=np.zeros(n, int), y=np.full((n,7), -60.),
                 view=np.zeros(n, int), level=np.full(n, -55.),
                 new=np.full((n,8), -60.), core=np.zeros((n,7)),
                 q=np.tile(np.arange(-63.,-56.), (n,8,1)), prob=train.PROB,
                 ref=np.zeros((n,4,7)), last=np.zeros(n), tail=np.zeros(n))
        d.update({k:np.zeros(n) for k in score.KNOWN})
        for k in ('new', 'y', 'q'):
            d[k][2::25] -= 50.
        target = d['y'][:,0]
        old = pd.DataFrame(dict(run=np.repeat(['A','C'], n), t=np.tile(t, 2),
                                model_step_hours=1, **{k:0. for k in score.FORECASTS}))
        old['superlearner_e_lo_nt'] = -100.
        old['superlearner_e_hi_nt'] = 10.
        old['persistence'] = -55.
        lo, hi = target - 10., target + 10.
        lo[::10] += 15.
        def check():
            score.report(d, ['norm'], check=True)
        with (tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()),
              patch.object(score, 'OLD', str(Path(tmp)/'old.pkl')),
              patch.object(score, 'STEPS', (1,)), patch.object(score, 'VIEW', 0),
              patch.object(score.pd, 'read_pickle', return_value=old),
              patch.object(score, 'archive_dst', return_value=np.full(n, -55.)),
              patch.object(score, 'corrected_ranges', return_value=(lo, hi, None)),
              patch.object(score, 'reference_quantiles', return_value=np.zeros((n,100))),
              patch.object(score, 'warnings', return_value=[]) as warnings):
            Path(score.OLD+'.last_hour').write_text(str(t[-1]))
            check()
            with self.assertRaisesRegex(ValueError, 'view differs'):
                score.report(dict(d, view=np.ones(n)), ['norm'], check=True)
            with self.assertRaisesRegex(ValueError, 'comparison input ref'):
                score.report(dict(d, ref=np.full((n,4,7), np.nan)), ['norm'], check=True)
            d['new'][:,0] = 10.
            with self.assertRaisesRegex(score.FullHourCheckError, 'C2 failures [1-9]'):
                check()
            d['new'][:,0] = target
            with patch.object(score.Weeks, 'rms_diff', return_value=[-1., np.nan]):
                with self.assertRaisesRegex(score.FullHourCheckError, 'C2 failures [1-9]'):
                    check()
            warnings.return_value = [(-50., 'Burton')]
            with self.assertRaisesRegex(score.FullHourCheckError, 'C3 failures 1'):
                check()
            warnings.return_value = []
            with patch.object(score, 'reference_quantiles', return_value=np.tile(target[:,None], (1,100))):
                with self.assertRaisesRegex(score.FullHourCheckError, 'C4 failures .*CRPS'):
                    check()
            with patch.object(score, 'below', return_value=np.zeros(n)):
                with self.assertRaisesRegex(score.FullHourCheckError, 'C4 failures .*100.0'):
                    check()
            # Keep the total at 90%, concentrate the misses in the first year.
            lo[:] = target - 10.
            lo[:100] += 15.
            with self.assertRaisesRegex(score.FullHourCheckError, 'coverage'):
                check()
            lo[:] = target - 10.
            with self.assertRaisesRegex(score.FullHourCheckError, 'coverage'):
                check()
            lo[::10] += 15.
            old.loc[old.run == 'C', 'superlearner_e_lo_nt'] = lo
            old.loc[old.run == 'C', 'superlearner_e_hi_nt'] = hi
            with self.assertRaisesRegex(score.FullHourCheckError, 'interval score against run C'):
                check()  # A tie fails.
            old.loc[n, 'superlearner_e_lo_nt'] = np.nan
            with self.assertRaisesRegex(score.FullHourCheckError, 'invalid run C intervals'):
                check()
            # The rows are present but one baseline is unusable for a whole year.
            old.loc[(old.run == 'C') & (old.t >= 8760), 'direct_gbm'] = np.nan
            with self.assertRaisesRegex(ValueError, 'no paired observations for 1 h in .*1996'):
                score.report(d, ['norm'])

    def test_no_storm_cannot_pass_warning_check(self):
        d = dict(t=np.arange(24), new=np.zeros((24,8)), q=None)
        with redirect_stdout(io.StringIO()):
            lost = score.warnings(d, {'Burton': {}}, np.zeros(24))
        self.assertEqual(lost, [(-50., 'Burton'), (-100., 'Burton')])

    def test_check_outages(self):
        # 9 of 10 covered, strict quarter improvements, ties for all seven
        # outage types. The first five-minute issue follows the full hour.
        n = 47
        kind = np.r_[np.zeros(40, int), np.arange(1,8)]
        minute = 60*np.arange(n) + np.r_[np.repeat([5,15,30,45],10), np.zeros(7,int)]
        q = np.tile(np.arange(-3.,4.), (n,8,1))
        q[:40:10] += 3
        d = dict(t=np.arange(n), minute=minute, kind=kind, view=np.ones(n),
                 y=np.zeros((n,7)), last=np.ones(n), level=np.zeros(n),
                 core=np.zeros((n,7)), new=np.zeros((n,8)), q=q, ref=np.ones((n,4,7)))
        d['last'][40:] = 0.
        d.update({k:np.ones(n) for k in ('arrived','field_age','plasma_age','index_age','dst_age')})
        with redirect_stdout(io.StringIO()):
            score_lost.report(d, check=True)
            # A second late-wind issue loses only in its own age cell.
            # An unknown kind, a missing age or a missing reference used to hide it.
            z = {k:np.concatenate([v, v[40:41]]) for k, v in d.items()}
            z['t'][-1] = n
            z['minute'][-1] = 60*n
            z['field_age'][-1] = 48
            z['last'][[40, -1]] = 1.
            z['new'][-1, 1] = 1.3
            with self.assertRaisesRegex(score_lost.OutageCheckError, 'RMSE losses 1,'):
                score_lost.report(z, check=True)
            for row, field in ((-1, 'field_age'), (41, 'plasma_age'),
                               (45, 'index_age'), (45, 'dst_age')):
                age = z[field].copy()
                age[row] = 0.
                with self.subTest(field=field), self.assertRaisesRegex(score_lost.OutageCheckError, 'zero age'):
                    score_lost.report(dict(z, **{field:age}), check=True)
            # A fresh reading on a different feed must not be rejected.
            unrelated = d['dst_age'].copy()
            unrelated[40] = 0.
            score_lost.report(dict(d, dst_age=unrelated), check=True)
            for name, value in (('kind', 8), ('field_age', np.nan), ('field_age', -1),
                                ('index_age', .5), ('view', 0), ('minute', 77),
                                ('arrived', 60*n+1), ('level', np.inf), ('ref', np.nan),
                                ('core', np.inf), ('last', np.nan)):
                broken = z[name].copy()
                broken[-1] = value
                with self.subTest(field=name, value=value), self.assertRaises(ValueError):
                    score_lost.report(dict(z, **{name:broken}), check=True)
            d['new'][-1,1] = 1
            with self.assertRaisesRegex(score_lost.OutageCheckError, 'RMSE losses 1,'):
                score_lost.report(d, check=True)
            d['new'][-1,1] = 0
            d['y'][-1,1] = np.nan
            with self.assertRaisesRegex(score_lost.OutageCheckError, 'missing comparisons 1'):
                score_lost.report(d, check=True)
            d['y'][-1,1] = 0
            d['new'][:10,0] = 1
            with self.assertRaisesRegex(score_lost.OutageCheckError, 'Quarter RMSE failures 1,'):
                score_lost.report(d, check=True)

    def test_hourly_watch_expiry_and_point_alert(self):
        # At hour 27 the probability crosses the watch threshold. At 28 the
        # point alert alone is active. By 29 both earlier issues have expired.
        t = np.arange(40)
        d = dict(t=t, y=np.where(t[:,None]+np.arange(1,8)==29,-120.,0.),
                 new=np.zeros((40,8)), level=np.zeros(40), prob=score.PROB,
                 q=np.tile(np.arange(-3.,4.),(40,8,1)), tail=np.zeros(40))
        d['q'][27,7] -= 120
        d['new'][28,7] = -120
        # A full-hour gap also breaks the count of consecutive warnings.
        d['q'][9,7] -= 120
        out = io.StringIO()
        with patch.object(score,'collect',return_value=d), patch.object(sys,'argv',['watch_rates.py','2000','2000','synthetic']), redirect_stdout(out):
            runpy.run_path(str(SOURCE/'watch_rates.py'),run_name='__main__')
        intense = out.getvalue().split('intense, -100 nT:')[1].split('extreme, -200 nT:')[0]
        self.assertIn('100.0% of 1 episodes, 100.0% of 1 hours', intense)
        self.assertEqual(intense.count('50.0% of 2 episodes, 50.0% of 2 hours'),4)
        self.assertIn('watch 20%: 100% of 1 announced at least 1 h before, median 2 h', intense)

    def test_watch_missing_quiet_hour(self):
        # At 29 the preceding day contains four unavailable hours. At 54 it is complete.
        t=np.r_[0:11,21:69]
        n=len(t)
        y=np.where(np.isin(t[:,None]+np.arange(1,8),[29,54]),-250.,0.)
        d=dict(t=t,y=y,new=np.zeros((n,8)),level=np.zeros(n),q=np.broadcast_to(np.arange(-3,4.), (n,8,7)),
               prob=score.PROB,tail=np.zeros(n))
        def report():
            out=io.StringIO()
            with patch.object(score,'collect',return_value=d),patch.object(sys,'argv',['watch_rates.py','2000','2000','synthetic']),redirect_stdout(out):
                runpy.run_path(str(SOURCE/'watch_rates.py'),run_name='__main__')
            return out.getvalue()
        self.assertEqual(report().count('of 1 announced'),16)
        d['y'][:]=0
        self.assertEqual(report().count('no storms with a complete preceding day'),4)

        # One unavailable episode, one known crossing and one fully observed quiet episode.
        d.update(t=np.array([0,9,18]),y=np.array([[np.nan]*7,[-250.]+[np.nan]*6,[0.]*7]),
                 new=np.full((3,8),-250.),level=np.zeros(3),q=np.broadcast_to(np.arange(-3,4.),(3,8,7)),tail=np.zeros(3))
        out=report()
        self.assertEqual(out.count('50.0% of 2 forecasts, 1 inconclusive'),4)
        self.assertEqual(out.count('50.0% of 2 episodes, 50.0% of 2 hours'),4)

    def test_arrivals(self):
        delay=np.array([1,3,8,24,72,240])
        d={k:np.ones(6) for k in ('view','index_age','field_age','plasma_age','dst_age')}
        d.update(kind=np.full(6,5),minute=np.full(6,60000),arrived=60000-60*delay)
        groups=dict(score_lost.groups(d))
        for i,a in enumerate(delay):
            np.testing.assert_array_equal(np.flatnonzero(groups[f'hourly Dst late {a} h']),[i])


class Experiment(unittest.TestCase):
    def test_synthetic_two_runs(self):
        t=make_rows(np.arange(721,3001)*60)
        data=np.where(np.arange(3050)%23==0,-160.,-12.) + np.sin(np.arange(3050))
        write(ARCHIVE/'10.f64',data,'f8')
        (ARCHIVE/'history.bin').write_text('0')
        y=data[t[:,None]+np.arange(1,8)[None,:]]
        write(TABLE/'targets.f32',y)
        names=(*score.KNOWN,'field_age','plasma_age','index_age','dst_age','level_error')
        for name,bounds,delta,tail in [('a',[1300,2050],2.,.0),('b',[2051,2999],19.,1.)]:
            f=make_run(name,[720,1100],bounds)
            (f/'names.txt').write_text('\n'.join(names))
            write(f/'inputs.f32',np.ones((len(t),len(names))))
            tr,te,*_=train.split_masks(str(f))
            v=data[t,None] + np.arange(8)[None,:]
            for field in ('final','base'):
                write(f/(field+'.f32'),v)
            for field in ('level','persistence'):
                write(f/(field+'.f32'),data[t])
            refs=np.repeat((data[t,None]+np.arange(7))[...,None,:],4,axis=1)
            refs[tr,1]=y[tr]-delta
            write(f/'references.f32',refs)
            q=v[:,:,None]+np.array([-60.,-30.,-9.,0.,9.,30.,60.])
            for filename,mask in (('range.npz',te),('range_training.npz',tr)):
                np.savez(f/filename,rows=np.flatnonzero(mask),q=q[mask],probabilities=train.PROB,tail=tail,
                         replay_rows=np.flatnonzero(mask),nominal_nt=q[mask,:7],gap_nt=np.full((mask.sum(),7),.02))
        old=[]
        for label in 'AC':
            for h in score.STEPS:
                p=pd.DataFrame({k:data[t] for k in score.FORECASTS})
                p['run']=label
                p['model_step_hours']=h
                p['t']=t
                p['superlearner_e_lo_nt']-=20.
                p['superlearner_e_hi_nt']+=20.
                old.append(p)
        pd.concat(old,ignore_index=True).to_pickle(score.OLD)
        Path(score.OLD+'.last_hour').write_text(str(int(t.max())+7))
        d=score.collect(['b','a'],(1995,1995))
        self.assertEqual(len(d['t']),1699-13)
        self.assertTrue(np.all(d['tail'][d['run']==0]==1.))
        self.assertTrue(np.all(d['tail'][d['run']==1]==0.))
        self.assertTrue(np.all(d['q'][:,7] > d['q'][:,0]))
        ref=score.reference_quantiles(['b','a'],np.array([0,1,0]),1,0,np.zeros(3),np.zeros(3))
        np.testing.assert_allclose(ref[:,50],[19.,2.,19.],atol=2e-5)
        with self.assertRaises(ValueError):
            score.collect(['a','a'],(1995,1995))
        with self.assertRaises(ValueError):
            score_unseen.rows('a',0)
        capture=io.StringIO()
        with redirect_stdout(capture):
            score.main(1995,1995,['a','b'])
            check_months.run('a',0)
        out=capture.getvalue()
        self.assertEqual(out.count('C5 coverage'),6)
        self.assertEqual(out.count('ranked probability score new'),6)
        self.assertEqual(out.count('step 0.01,'),6)
        self.assertEqual(out.count('WARNINGS of'),2)


def tearDownModule():
    HOME.cleanup()


if __name__=='__main__':
    unittest.main(verbosity=2)
