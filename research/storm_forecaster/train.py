"""Trains the learned parts of the storm forecaster with LightGBM on the tables written by build_table.jl.

  train.py split  RUN   hours that are left out of the training
  train.py wind   RUN   wind continuation: five models for each of seven hours, each without one fifth of the years
  train.py pressure RUN pressure in the same hours
  train.py spread RUN   distribution of the wind that followed around these predictions
  train.py mean   RUN   corrections of the equation: five models for each of eight targets
  train.py share  RUN   weight of the second equation in deep storms, and the final forecasts
  train.py range  RUN   quantiles of the error in units of the expected storm size

RUN is a folder with split.json: {"train": [first, last], "test": [first, last]}, in hours after 1995-01-01. Predictions for every row
that is not used for training are written next to the models. With "leave_out": -200 the storms that reached this Dst are not used
for training, with "leave_out_wind": 10 the times with at least this V*B in mV/m, each with three days before and after. The rows
of these times inside the training period are then the test rows. With HOLD_SCORES=1 in the environment no step
prints an error of the test rows, so that all of them can run before the plan of a test is final.
"""
import json, os, sys, time, multiprocessing as mp
import numpy as np, lightgbm as lgb

TABLE = os.environ.get('STORM_TABLE', os.environ.get('STORM_HOME', os.getcwd()) + '/table/'); WORKERS = int(os.environ.get('WORKERS', '4')); FOLDS = 5
TABLE = os.path.join(TABLE, '')
FIRST_TEST_HOUR = int((np.datetime64('2020-01-01T00') - np.datetime64('1995-01-01T00')) / np.timedelta64(1, 'h'))
HORIZON, EMBARGO = 7, 168

def post2019_allowed():
    return os.environ.get('STORM_ALLOW_POST2019') == '1'

def require_assessment(last_hour):
    if os.environ.get('HOLD_SCORES') == '1':
        raise ValueError('HOLD_SCORES=1 disables assessment')
    if last_hour >= FIRST_TEST_HOUR and not post2019_allowed():
        raise ValueError('post-2019 assessment is sealed')

def last_target_hour(issue):
    """Last UTC clock hour used by rolling_hour, including its interpolated offset."""
    return (issue + 59)//60 + HORIZON - 1

def calendar_year(hour):
    stamp = np.datetime64('1995-01-01T00') + np.asarray(hour, dtype=np.int64).astype('timedelta64[h]')
    return stamp.astype('datetime64[Y]').astype(int) + 1970

def has_holdout(s):
    return s.get('leave_out') is not None or s.get('leave_out_wind') is not None

def read_split(run, first=None, last=None):
    with open(os.path.join(run, 'split.json')) as stream:
        s = json.load(stream)
    a, b = s['train']
    c, d = s['test']
    if any(type(t) is not int for t in (a, b, c, d)) or not (0 <= a <= b and 0 <= c <= d):
        raise ValueError('split needs nonnegative, ordered integer hours')
    if not post2019_allowed() and max(b + HORIZON, d) >= FIRST_TEST_HOUR:
        raise ValueError('post-2019 training and assessment are sealed')
    if first is not None and [int(first), int(last)] != s['train']:
        raise ValueError('equation fitting bounds differ from split.json')
    if has_holdout(s):
        if s['test'] != s['train'] or (s.get('leave_out') is not None and s.get('leave_out_wind') is not None):
            raise ValueError('a held-out run needs one criterion and the same period for both masks')
    elif c - (b + HORIZON) - 1 < EMBARGO:
        raise ValueError('the last training target must leave at least 168 hours before the first test anchor')
    if max(b + HORIZON, d) >= FIRST_TEST_HOUR:
        for stage in ('targets', 'wind'):
            with open(os.path.join(TABLE, stage + '_last_hour.txt')) as stream:
                if int(stream.read()) < max(b + HORIZON, d):
                    raise ValueError('rebuild the base tables for the requested period')
    return s

SCORED_VIEWS = () if os.environ.get('HOLD_SCORES') == '1' else ('archive', 'as received')
T0 = time.time(); say = lambda *a: print(f'[{time.time()-T0:5.0f} s]', *a, flush=True)

def load(name, kind, columns=None, folder=TABLE):
    a = np.memmap(os.path.join(folder, name), dtype=kind, mode='r')
    return a if columns is None else a.reshape(-1, columns)

def views(): return np.array(load('views.i8', np.int8))
LEVEL_ERROR_LEARNED = 4.0            # nT, see LEVEL_ERROR_LEARNED_NT in forecaster.jl
def level_changes(issue):
    """rows whose Dst is counted from another zero level at the last target hour than in the newest values that were known; what they would teach or measure is this change. The recalculated
    Dst, which the archive holds from 2021 on, changes its level at the start of every month. The Dst shown in real time (received view, known since February 2011) does so about
    a week later, here at the start of day 9. When the shown values arrive late, those from before the change are the newest ones for hours or days."""
    t0 = np.datetime64('1995-01-01T00:00', 'm'); time = lambda m: t0 + m.astype('timedelta64[m]'); month = lambda m: time(m).astype('datetime64[M]'); day = lambda m: (time(m).astype('datetime64[D]') - month(m).astype('datetime64[D]')).astype(int) + 1
    known = 60*np.array(load('known_hours.i64', np.int64)); known = np.where(issue - known > 1475, issue, known); last = issue + 60*7 - 1; received = views() == 1; arrived = np.array(load('arrived.i64', np.int64))
    level = lambda m: month(m).astype(int) - (day(m) <= 8)
    return np.where(received, (level(arrived) != level(last)) & (month(last) >= np.datetime64('2011-02')), (month(known) != month(last)) & (month(last) >= np.datetime64('2021-01')))
def held_target_hours(issue, test, count):
    """Union of the Dst hours used by the declared holdout, including interpolation."""
    starts = issue[test] // 60
    ends = last_target_hour(issue[test])
    change = np.zeros(count+1, np.int64)
    np.add.at(change, starts, 1)
    np.add.at(change, ends + 1, -1)
    return (np.cumsum(change[:-1]) > 0)

def overlaps(protected, first, last):
    """An inclusive time window intersects a protected hour."""
    prefix = np.r_[0, np.cumsum(protected, dtype=np.int64)]
    return prefix[last+1] > prefix[first]

def split(run):
    """Leave three days on either side of each excluded event, using only mature labels from the training years."""
    s = read_split(run)
    issue = np.array(load('issues.i64', np.int64))
    hour = issue//60 - 1
    a, b = s['train']
    left = np.zeros(int(hour.max()) + 200, np.uint8)
    # Rows outside the training interval can identify events inside the three-day buffer.
    # No label of a later year may decide which hours are held out.
    use = ((hour >= a - 72 - HORIZON) & (hour <= b + 72)
           & (calendar_year(last_target_hour(issue)) <= calendar_year(b)))
    if s.get('leave_out') is not None:
        Y = load('targets.f32', np.float32, HORIZON)[use]
        t = hour[use]
        strong = np.unique(np.concatenate([t[Y[:, k] <= s['leave_out']] + 1 + k for k in range(HORIZON)]))
    elif s.get('leave_out_wind') is not None:
        strong = np.unique(hour[use][load('wind_size.f32', np.float32)[use] >= s['leave_out_wind']])
    else:
        strong = []
    for t in strong:
        left[max(t - 72, 0):t + 73] = 1
    if has_holdout(s) and not left[a:b+1].any():
        raise ValueError('no held-out training hours match the declared criterion')
    # Keep the declared three-day issue window unchanged. Its final seven-hour
    # forecast can reach beyond that window. Exclude shared outcomes from the
    # fit even when the two times of issue are distinct.
    protected = np.zeros(len(left), bool)
    if has_holdout(s):
        eligible = (issue/60-1 >= a) & (issue/60-1 <= b) & ~level_changes(issue)
        protected = held_target_hours(issue, eligible & (left[hour] != 0), len(left))
        if not protected.any():
            raise ValueError('no valid held-out targets')
    protected.astype(np.uint8).tofile(os.path.join(run, 'left_out_targets.u8'))
    left.tofile(os.path.join(run, 'left_out.u8'))
    say(f'{left[a:b+1].sum()} of {b - a + 1} hours of the training period are left out')

def split_masks(run):
    s = read_split(run)
    issue = np.array(load('issues.i64', np.int64))
    hour = issue/60 - 1
    anchor, final = issue//60 - 1, last_target_hour(issue)
    year = calendar_year(anchor)
    kind = np.array(load('kinds.i8', np.int8))
    left = np.fromfile(os.path.join(run, 'left_out.u8'), np.uint8)
    if anchor.min() < 0 or len(left) <= final.max() or np.any(left > 1):
        raise ValueError('invalid held-out hour mask')
    near = left[anchor] != 0
    valid = ~level_changes(issue)
    # A training row may not contribute a target from a different calendar fold.
    # At a five-minute issue, the last offset also uses the next clock hour.
    eligible = (hour >= s['train'][0]) & (hour <= s['train'][1]) & valid
    train = eligible & ~near & (year == calendar_year(final))
    if has_holdout(s):
        test = eligible & near
        if not test.any():
            raise ValueError('no held-out rows match the declared criterion')
        protected = held_target_hours(issue, test, len(left))
        sidecar = os.path.join(run, 'left_out_targets.u8')
        if os.path.isfile(sidecar) and not np.array_equal(np.fromfile(sidecar, np.uint8), protected):
            raise ValueError('held-out targets do not match the test rows')
        train &= ~overlaps(protected, anchor + 1, final)
    else:
        if near.any():
            raise ValueError('unexpected held-out hours in a rolling-origin run')
        test = (hour >= s['test'][0]) & (final <= s['test'][1]) & valid
    if not train.any() or not test.any() or (test & train).any():
        raise ValueError('empty or overlapping training and test rows')
    return train, test, (year % FOLDS), hour, kind, s

def wind_targets_in_year(hour, run=None):
    """Keep wind labels inside their calendar group and outside the excluded storm."""
    measured = load('wind_bin.i64', np.int64)
    first, last = measured//12, (measured + 12*HORIZON - 1)//12
    ok = (measured > 0) & (calendar_year(first) == calendar_year(hour)) & (calendar_year(last) == calendar_year(hour))
    if run is not None and has_holdout(read_split(run)):
        blocked = np.fromfile(os.path.join(run, 'left_out.u8'), np.uint8)
        protected = np.fromfile(os.path.join(run, 'left_out_targets.u8'), np.uint8)
        ok &= ~overlaps(blocked | protected, first, last)
    return ok

def preflight(run, first, last):
    read_split(run, first, last)
    # Older tables timed wind labels from the last permitted bin instead of the last measurement.
    if os.path.getsize(TABLE + 'wind_bin.i64') != os.path.getsize(TABLE + 'issues.i64'):
        raise ValueError('rebuild wind targets to match the issue table')
    for step in ('wind', 'targets'):
        with open(TABLE + step + '_last_hour.txt') as stream:
            if not post2019_allowed() and int(stream.read()) != FIRST_TEST_HOUR - 1:
                raise ValueError('rebuild the tables for the development period')

def tree_text(model):
    """the trees of a LightGBM model as arrays"""
    out = []; cur = None
    for line in model.model_to_string().split('\n'):
        if line.startswith('Tree='): cur = {}; out.append(cur)
        elif line.startswith('end of trees'): break
        elif cur is not None and '=' in line: k, v = line.split('=', 1); cur[k] = v.split()
    return out

def down32(x):
    """largest finite Float32 at or below x, so that a comparison with Float32 inputs gives the same answer"""
    x = min(max(x, -3.4028234663852886e38), 3.4028234663852886e38); f = np.float32(x); return f if float(f) <= x else np.nextafter(f, np.float32(-np.inf))

def tree_file(path):
    """a new tree file; src/trees.jl describes the format"""
    io = open(path, 'wb'); io.write(b'STORMTR1'); return io

def write_mean(io, name, models):
    """the mean of several models as one ensemble"""
    T = [t for m in models for t in tree_text(m)]; c = len(models); leaves = np.array([int(t['num_leaves'][0]) for t in T]); assert leaves.max() <= 127
    nodes = [t for t, n in zip(T, leaves) if n > 1]; column = lambda key, convert: [convert(v) for t in nodes for v in t[key]]; codes = np.array(column('decision_type', int)); assert (codes & 1 == 0).all()      # no categorical inputs
    # bits 4 and 8 of the code give how missing values were seen in training: 0 = never, they then count as zero
    rule = np.where((codes >> 2) & 3 == 0, 2, (codes & 2 != 0).astype(int)); io.write(bytes([len(name)]) + name.encode() + np.int32(len(T)).tobytes() + np.float64(0).tobytes() + leaves.astype(np.uint8).tobytes())
    for kind, values in ((np.int16, np.array(column('split_feature', int)) + 1), (np.float32, column('threshold', lambda v: down32(float(v)))), (np.uint8, rule), (np.int8, column('left_child', int)), (np.int8, column('right_child', int)),
                         (np.float32, [np.float32(float(v)/c) for t in T for v in t['leaf_value']])): io.write(np.array(values, kind).tobytes())

def pool_map(job, tasks):
    # Fixed reduction order keeps the serialized predictions independent of worker scheduling.
    with mp.get_context('fork').Pool(min(WORKERS, len(tasks))) as pool: yield from pool.imap(job, tasks)

# ------------------------------------------------------------------ wind
WIND_LEAF = (300, 1000, 2000, 2000, 6000, 6000, 6000)      # smallest leaf for each hour: one hour gives about four rows, and late hours can be learned only from many storms
def wind(run):
    names = open(TABLE + 'wind_names.txt').read().split('\n'); X = load('wind_inputs.f32', np.float32, len(names)); W = np.array(load('wind_targets.f32', np.float32, 7), float); size = np.array(load('wind_size.f32', np.float32), float)
    train, test, fold, hour, kind, s = split_masks(run); issue = np.array(load('issues.i64', np.int64)); g = np.random.default_rng(1)
    ok = np.isfinite(size) & (size > 0) & (kind != 3); weight = np.clip(size, .3, 30)
    keep = np.clip(size/4, .15, 1); use = train & ok & wind_targets_in_year(hour, run) & (kind <= 2) & (g.random(len(size)) < keep); weight = weight/keep
    P = dict(objective='regression', learning_rate=.05, num_leaves=31, feature_fraction=.35, bagging_fraction=.7, bagging_freq=1, lambda_l2=10., num_threads=1, max_bin=63, verbose=-1, seed=1)
    M = np.array(X[use]); fu = fold[use]; Wu = W[use]; su = size[use]; wu = weight[use]; idx = np.where(ok & (train | test))[0]; Z = np.array(X[idx]); say(f'wind: {use.sum()} training rows of {train.sum()}, {len(idx)} rows to predict')
    global _job
    def _job(a):
        k, f = a; q = (fu != f) & np.isfinite(Wu[:, k]); m = lgb.train(dict(P, min_data_in_leaf=WIND_LEAF[k]), lgb.Dataset(M[q], np.clip(Wu[q, k]/su[q], 0, 5), weight=wu[q]), 200)
        r = (train[idx] & (fold[idx] == f)) | ~train[idx]; return k, f, m, np.where(r)[0], m.predict(Z[r], num_threads=1)
    total = np.zeros((len(size), 7)); count = np.zeros((len(size), 7)); models = {}
    for k, f, m, r, v in pool_map(_call, [(k, f) for k in range(7) for f in range(FOLDS)]): total[idx[r], k] += v; count[idx[r], k] += 1; models[k, f] = m
    out = np.where(count > 0, np.maximum(total/np.maximum(count, 1), 0), np.nan)*size[:, None]; (count == FOLDS).all(1).astype(np.uint8).tofile(run + '/served.u8'); out.astype(np.float32).tofile(run + '/driver.f32')      # served.u8: rows that no fold has used
    with tree_file(run + '/wind.trees') as io:
        for k in range(7):
            write_mean(io, f'wind_{k+1}', [models[k, f] for f in range(FOLDS)])
    for z, name in enumerate(SCORED_VIEWS):
        q = test & (kind == 0) & (issue % 60 == 0) & (views() == z); e = out[q] - W[q]; big = size[q] >= 8; say(name, 'wind errors, hours 1 to 7 [mV/m]: all', np.round(np.sqrt(np.nanmean(e**2, 0)), 3), 'V*B >= 8', np.round(np.sqrt(np.nanmean(e[big]**2, 0)), 2))

def _call(a): return _job(a)

def pressure(run):
    """pressure in the seven hours after the newest measurement: its square root divided by that of the present pressure, only where this is measured"""
    names = open(TABLE + 'wind_names.txt').read().split('\n'); X = load('wind_inputs.f32', np.float32, len(names)); now = np.array(X[:, names.index('p_now')], float); Y = np.array(load('pressure_targets.f32', np.float32, 7), float)
    train, test, fold, hour, kind, s = split_masks(run); g = np.random.default_rng(1); ok = np.isfinite(now) & (now > 0)
    keep = np.clip(np.sqrt(np.where(ok, now, 0))/5, .06, .6); use = train & ok & wind_targets_in_year(hour, run) & (kind <= 1) & (g.random(len(now)) < keep); M = np.array(X[use]); fu = fold[use]; Yu = Y[use]; root = np.sqrt(now[use]); wu = now[use]/keep[use]
    P = dict(objective='regression', learning_rate=.05, num_leaves=31, min_data_in_leaf=300, feature_fraction=.35, bagging_fraction=.7, bagging_freq=1, lambda_l2=10.*np.mean(wu), num_threads=1, max_bin=63, verbose=-1, seed=1)
    idx = np.where(ok & (train | test))[0]; Z = np.array(X[idx]); say(f'pressure: {use.sum()} training rows, {len(idx)} rows to predict')
    global _job
    def _job(a):
        k, f = a; q = (fu != f) & np.isfinite(Yu[:, k]); m = lgb.train(P, lgb.Dataset(M[q], np.clip(Yu[q, k]/root[q], 0, 4), weight=wu[q]), 200); r = np.where((train[idx] & (fold[idx] == f)) | ~train[idx])[0]; return k, f, m, r, m.predict(Z[r], num_threads=1)
    total = np.zeros((len(now), 7)); count = np.zeros((len(now), 7)); models = {}
    for k, f, m, r, v in pool_map(_call, [(k, f) for k in range(7) for f in range(FOLDS)]): total[idx[r], k] += v; count[idx[r], k] += 1; models[k, f] = m
    ratio = np.where(count > 0, np.maximum(total/np.maximum(count, 1), 0), np.nan); (now[:, None]*ratio**2).astype(np.float32).tofile(run + '/pressure.f32')
    with tree_file(run + '/pressure.trees') as io:
        for k in range(7): write_mean(io, f'pressure_{k+1}', [models[k, f] for f in range(FOLDS)])
    relaxed = np.sqrt(2 + (now[:, None] - 2)*np.exp(-(60*np.arange(7) + 30)/600)); issue = np.array(load('issues.i64', np.int64)); rms = lambda e: np.round(np.sqrt(np.nanmean(e**2, 0)), 3)
    for z, name in enumerate(SCORED_VIEWS):
        q = test & ok & (kind == 0) & (issue % 60 == 0) & (views() == z); high = q & (now >= 8); y = np.sqrt(now)[:, None]*ratio; say(name, 'errors of the root of the pressure, hours 1 to 7: all', rms((y - Y)[q]), 'relaxing', rms((relaxed - Y)[q]), '; 8 nPa and more', rms((y - Y)[high]), 'relaxing', rms((relaxed - Y)[high]))

# ------------------------------------------------------------------ distribution of the wind around its prediction
LEVELS = np.r_[.01, .03, np.arange(.075, .93, .05), .97, .99]; CLASSES = np.r_[np.linspace(0, .9, 19), .93, .96, .98, .99, .997, 1.]; WINDS = 64
EDGES = np.array([0, .02, .05, .1, .15, .2, .3, .4, .5, .6, .7, .8, .9]); ORDER = np.array([1, 7, 4, 10, 2, 8, 5, 11, 3, 9, 6, 12]) - 1      # places of the five-minute values of an hour, from the weakest to the strongest
ARCHIVE = os.environ.get('STORM_ARCHIVE_STORE', os.environ.get('STORM_HOME', os.getcwd()) + '/archive')
def spread(run):
    """writes wind_spread.txt, see src/wind_spread.jl. Only training rows with their predictions from other years are used."""
    from scipy.stats import norm
    train, test, fold, hour, kind, s = split_masks(run); W = np.array(load('wind_targets.f32', np.float32, 7), float); size = np.array(load('wind_size.f32', np.float32), float); P = np.array(load('driver.f32', np.float32, 7, run), float)
    full = train & (kind == 0) & (views() == 0); ok = full & wind_targets_in_year(hour, run) & np.isfinite(W).all(1) & np.isfinite(P).all(1) & np.isfinite(size) & (size > .3); r = W[ok]/size[ok, None]; m = P[ok]/size[ok, None]; g = np.random.default_rng(1); score = np.zeros_like(r)
    out = {}; put = lambda key, v: out.__setitem__(key, ','.join(f'{float(x):.7g}' for x in v)); put('levels', LEVELS); put('edges', EDGES)
    for k in range(7):
        edge = np.quantile(m[:, k], CLASSES); c = np.clip(np.searchsorted(edge, m[:, k], 'right') - 1, 0, len(CLASSES) - 2); put(f'centres_{k+1}', [m[c == i, k].mean() for i in range(len(CLASSES) - 1)])
        for i in range(len(CLASSES) - 1):
            x = r[c == i, k]; put(f'quantiles_{k+1}_{i+1}', np.quantile(x, LEVELS)); o = np.sort(x); lo = np.searchsorted(o, x, 'left'); hi = np.searchsorted(o, x, 'right')      # equal values (no driving) get a random order
            score[c == i, k] = norm.ppf(np.clip((lo + g.random(len(x))*(hi - lo))/len(x), 1e-4, 1 - 1e-4))
    # places of the winds: normal scores with the correlation of the hours, from an additive recurrence, in pairs of opposite sign
    L = np.linalg.cholesky(np.corrcoef(score.T)); golden = 1.
    for _ in range(60): golden = (1 + golden)**(1/8)
    z = np.array([L @ norm.ppf((.5 + i*golden**-np.arange(1., 8.)) % 1) for i in range(1, WINDS//2 + 1)]); z = np.stack([z, -z], 1).reshape(WINDS, 7)
    for k in range(7): put(f'places_{k+1}', norm.cdf(z[:, k]))
    # structure within an hour for hours whose mean is a certain share of V*B
    column = lambda i: np.memmap(f'{ARCHIVE}/{i}.f64', dtype=np.float64, mode='r').reshape(-1, 12)[np.unique(hour[full].astype(int))]; bz, b, v = column(3), column(4), column(5); on = np.isfinite(bz*b*v).all(1); e = (v*np.maximum(-bz, 0))[on]; share = e.mean(1)/(v*b)[on].mean(1); c = np.searchsorted(EDGES, share, 'right') - 1
    for i in range(len(EDGES)): q = np.sort(e[(c == i) & (share > 0)], 1); assert len(q) >= 50; put(f'bursts_{i+1}', (q/q.mean(1)[:, None]).mean(0)[ORDER])
    with open(run + '/wind_spread.txt', 'w') as stream:
        stream.write('\n'.join(f'{k} = {v}' for k, v in out.items()) + '\n')
    say(f'spread: {ok.sum()} rows, correlation of the hours', np.round(np.corrcoef(score.T)[0], 2))
    for lo, hi in ((.3, 2), (2, 4), (4, 8), (8, 15), (15, 99)):
        q = (size[ok] >= lo) & (size[ok] < hi)
        if not q.any():
            say(f'V*B {lo} to {hi}: no training rows')
            continue
        say(f'V*B {lo} to {hi}: {q.sum()} rows, mean ratio that followed/predicted in hours 1, 3, 6:', ' '.join(f'{r[q, k].mean():.3f}/{m[q, k].mean():.3f}' for k in (0, 2, 5)))

# ------------------------------------------------------------------ corrections
def targets(Y): return np.column_stack([Y, np.where(np.isfinite(Y).all(1), Y.min(1), np.nan)])
def mean(run):
    names = open(run + '/names.txt').read().split('\n'); X = load('inputs.f32', np.float32, len(names), run); anchor = np.array(load('base.f32', np.float32, 8, run), float); Y = targets(np.array(load('targets.f32', np.float32, 7), float)); level = np.array(load('level.f32', np.float32, None, run), float)
    train, test, fold, hour, kind, s = split_masks(run); issue = np.array(load('issues.i64', np.int64)); g = np.random.default_rng(2)
    active = (level <= -25) | (anchor[:, 7] <= -30) | (np.abs(anchor[:, 7] - level) >= 12) | (level >= 15); keep = np.where(active, 1., .35)
    use = train & (g.random(len(level)) < keep); weight = 1/keep; idx = np.where(train | test)[0]
    M = np.array(X[use]); fu = fold[use]; Yu = Y[use]; au = anchor[use]; wu = weight[use]; say(f'corrections: {use.sum()} training rows of {train.sum()}, {len(names)} inputs')
    P = dict(objective='regression', learning_rate=.07, num_leaves=48, min_data_in_leaf=1500, feature_fraction=.35, bagging_fraction=.7, bagging_freq=1, lambda_l2=5., num_threads=1, max_bin=63, verbose=-1, seed=1)
    cnt = np.zeros((len(level), 8), np.int8); acc = np.zeros((len(level), 8)); models = {}
    global _job
    def _job(a):
        k, f = a; q = (fu != f) & np.isfinite(Yu[:, k]); m = lgb.train(P, lgb.Dataset(M[q], (Yu[:, k] - au[:, k])[q], weight=wu[q]), 300)
        r = np.where((train[idx] & (fold[idx] == f)) | ~train[idx])[0]; v = np.empty(len(r))
        for b in range(0, len(r), 100000): v[b:b+100000] = m.predict(np.array(X[idx[r[b:b+100000]]]), num_threads=1)
        return k, f, m, r, v
    for k, f, m, r, v in pool_map(_call, [(k, f) for k in range(8) for f in range(FOLDS)]): acc[idx[r], k] += v; cnt[idx[r], k] += 1; models[k, f] = m
    out = np.where(cnt > 0, acc/np.maximum(cnt, 1), np.nan) + anchor; out.astype(np.float32).tofile(run + '/mean.f32')
    with tree_file(run + '/corrections.trees') as io:
        for k in range(8): write_mean(io, f'correction_{k+1}', [models[k, f] for f in range(FOLDS)])
    vw = views()
    if not SCORED_VIEWS: return
    for z, name in enumerate(SCORED_VIEWS):
        q = test & (kind == 0) & (issue % 60 == 0) & (vw == z)
        for k in range(8): deep = q & (Y[:, k] <= (s.get('leave_out') or -100)); r = lambda a, m: np.sqrt(np.nanmean((a - Y)[m, k]**2)); say(f'{name} target {k+1}: rms {r(out, q):.3f}, deep hours {r(out, deep):.2f}; equation alone {r(anchor, q):.3f} {r(anchor, deep):.2f}')
    for z in range(1, 8):
        q = test & (kind == z); say(f'lost data {z}: ' + ' '.join(f'{np.sqrt(np.nanmean((out - Y)[q, k]**2)):.2f}' for k in range(8)), '| equation alone ' + ' '.join(f'{np.sqrt(np.nanmean((anchor - Y)[q, k]**2)):.2f}' for k in range(8)))

# ------------------------------------------------------------------ weight of the second equation in deep storms
OPINION_START, OPINION_LIMIT, OPINION_HOURS, BEYOND_TRAINING = -100., .8, 40, 50.
def opinion_weight(slope, known, level, limit=OPINION_LIMIT):
    """the same formula as in second_equation.jl, for the seven hours and, always zero, the lowest value. `slope` and `known` are numbers or hold one value for every row"""
    part = np.append(np.arange(7)/6, 0.); return np.maximum(np.minimum((slope*np.maximum(OPINION_START - level, 0)/100)[:, None]*part, limit), limit*np.clip((known - level)/BEYOND_TRAINING, 0, 1)[:, None]*part)
def fit_opinion_slope(level, difference, target):
    """Minimize squared error on [0, 5] with the same per-hour cap as opinion_weight.

    Each error is linear in the slope until its weight saturates. The sum of squares
    can have several local minima. Solve the quadratic between every pair of caps.
    Hours one and the predicted minimum have zero weight and can be omitted.
    """
    rate = np.maximum(OPINION_START - level, 0)[:, None] * (np.arange(1, 7) / 600)
    delta, residual = difference[:, 1:7], target[:, 1:7]
    use = (rate > 0) & (delta != 0)
    if not use.any():
        return 0.
    cap = OPINION_LIMIT / rate[use]
    order = np.argsort(cap, kind='stable')
    cap = cap[order]
    delta, residual = delta[use][order], residual[use][order]
    gradient = rate[use][order] * delta

    # At each interval the prefix is capped and the suffix is still linear.
    n = np.searchsorted(cap, 5.)
    bounds = np.r_[0., cap[:n], 5.]
    saturated = np.r_[0., np.cumsum((OPINION_LIMIT * delta[:n] - residual[:n]) ** 2)]
    def suffix(values):
        return np.r_[np.cumsum(values[::-1])[::-1], 0.][:n + 1]
    a = suffix(gradient ** 2)
    b = suffix(gradient * residual)
    c = saturated + suffix(residual ** 2)
    roots = np.divide(b, a, out=np.zeros_like(a), where=a > 0)
    slope = np.clip(roots, bounds[:-1], bounds[1:])
    loss = c + slope * (a * slope - 2 * b)
    return float(slope[np.argmin(loss)])

def zero_levels(run):
    """zero level of the index at the time of issue of every row [nT]; depths are counted from it"""
    names = open(run + '/names.txt').read().split('\n'); return np.array(load('inputs.f32', np.float32, len(names), run)[:, names.index('zero_level')], float)
def share(run):
    """The weight of the second equation and the final forecasts of all rows. Its slope comes from least squares over the forecasts for training years that the corrections had not
    seen; `known` is the level that OPINION_HOURS different hours of the training reach. A training with fewer deep hours cannot tell the slope, and only the
    part beyond the training counts. The forecasts for a training year get the weight that the other years give."""
    Y = targets(np.array(load('targets.f32', np.float32, 7), float)); level = np.array(load('level.f32', np.float32, None, run), float); own = np.array(load('mean.f32', np.float32, 8, run), float); second = np.array(load('second.f32', np.float32, 8, run), float); base = np.array(load('base.f32', np.float32, 8, run), float); depth = level - zero_levels(run)
    train, test, fold, hour, kind, s = split_masks(run); issue = np.array(load('issues.i64', np.int64)); vw = views(); use = np.where(train & (kind == 0) & np.isfinite(depth) & np.isfinite(own).all(1) & np.isfinite(second).all(1) & np.isfinite(Y).all(1))[0]; d = (second - own)[use]; e = (Y - own)[use]; l = depth[use]; hours = issue[use]//60
    def fit(rows):
        """slope and known level from some of the rows"""
        u, i = np.unique(hours[rows], return_inverse=True); low = np.full(len(u), np.inf); np.minimum.at(low, i, l[rows]); known = min(np.sort(low)[OPINION_HOURS - 1], 0.) if len(u) >= OPINION_HOURS else 0.; rows = rows[l[rows] <= OPINION_START]
        if len(np.unique(hours[rows])) < OPINION_HOURS: return 0., known
        return fit_opinion_slope(l[rows], d[rows], e[rows]), known
    every = np.arange(len(use)); slope, known = fit(every); slope, known = round(slope, 4), round(known, 1); open(run + '/second_opinion.txt', 'w').write(f'{slope:.4f},{OPINION_START:g},{OPINION_LIMIT:g},{known:.1f}')
    S, K = np.full(len(level), slope), np.full(len(level), known); parts = [fit(every[fold[use] != f]) for f in range(FOLDS)]
    for f, (a, b) in enumerate(parts): r = train & (fold == f); S[r] = a; K[r] = b
    w = np.nan_to_num(opinion_weight(S, K, depth)); final = own + w*(second - own); final.astype(np.float32).tofile(run + '/final.f32')
    say(f'weight of the second equation for the seventh hour 100 nT below {OPINION_START:g} nT: {slope:.4f}, from {np.sum(l <= OPINION_START)} rows, {len(np.unique(hours[l <= OPINION_START]))} hours; level reached in {OPINION_HOURS} hours {known:.1f} nT; without one group of years:', ' '.join(f'{a:.2f}/{b:.0f}' for a, b in parts))
    forecasts = {'corrected': own, 'with the second equation': final, 'only the part beyond the training': own + np.nan_to_num(opinion_weight(0., K, depth))*(second - own), 'second equation alone': second, 'equation alone': base}
    for z, name in enumerate(SCORED_VIEWS):
        q = test & (kind == 0) & (issue % 60 == 0) & (vw == z) & np.isfinite(own).all(1) & np.isfinite(Y).all(1)
        for limit in (999, -50, -100, -150, -200):
            c = q & (level <= limit)
            if c.sum() >= 20:
                say(f'{name}, start {"at any level" if limit == 999 else f"<= {limit} nT"}, {c.sum()} hours')
                for title, v in forecasts.items(): print(f'         {title:34s}', ' '.join(f'{x:6.2f}' for x in np.sqrt(np.mean((v - Y)[c]**2, 0))))

# ------------------------------------------------------------------ ranges
PROB = np.array([.01, .05, .25, .5, .75, .95, .99]); RFOLDS = 3
def storm_size(level, run, spread):
    """size of the error to expect for the eight targets, the same formula as in forecaster.jl; the factors come from size_of_errors.py. `level` and `run` are counted from the zero level"""
    hours = np.minimum(np.arange(1, 9), 7); w = np.nan_to_num(np.asarray(spread, float)); return np.sqrt((2.2 + .45*hours)**2 + (1.3*w)**2 + (.45*w[:, 6:7])**2 + (.5*(run - level[:, None]))**2 + (.07*np.minimum(run, 0))**2)
def final_value(out):
    v = np.clip(out, -2000, 100); v[:, 7] = np.minimum(v[:, 7], np.nanmin(np.where(np.isfinite(v[:, :7]), v[:, :7], 1e9), 1)); return v
def ranges(run, rounds=150):
    names = open(run + '/names.txt').read().split('\n'); X = load('inputs.f32', np.float32, len(names), run)
    Y = targets(np.array(load('targets.f32', np.float32, 7), float)); level = np.array(load('level.f32', np.float32, None, run), float); zero = zero_levels(run); size = storm_size(level - zero, np.array(load('base.f32', np.float32, 8, run), float) - zero[:, None], load('spread.f32', np.float32, 8, run))
    value = final_value(np.array(load('final.f32', np.float32, 8, run), float)); train, test, fold, hour, kind, s = split_masks(run); issue = np.array(load('issues.i64', np.int64)); year = calendar_year(hour); rf = (year//2) % RFOLDS; g = np.random.default_rng(3)
    active = (level <= -25) | (value[:, 7] <= -30) | (np.abs(value[:, 7] - level) >= 12); keep = np.where(active, 1., .25); use = train & np.isfinite(value).all(1) & (g.random(len(level)) < keep); weight = 1/keep
    M = np.array(X[use]); Vu, lu, zu, Yu, su, wu, ru = value[use], level[use], zero[use], Y[use], size[use], weight[use], rf[use]; idx = np.where(test)[0]; Mt = np.array(X[idx]); own = np.where(train & (kind == 0) & (issue % 60 == 0) & np.isfinite(value).all(1))[0]; Mo, ro = np.array(X[own]), rf[own]; say(f'ranges: {use.sum()} training rows')
    P = dict(objective='quantile', learning_rate=.07, num_leaves=16, min_data_in_leaf=250, feature_fraction=.3, bagging_fraction=.6, bagging_freq=1, lambda_l2=5., num_threads=1, max_bin=63, verbose=-1, seed=1)
    global _job
    def _job(a):
        k, f = a; F = np.column_stack([M, Vu[:, k] - zu, Vu[:, k] - lu]).astype(np.float32); Ft = np.column_stack([Mt, value[idx, k] - zero[idx], value[idx, k] - level[idx]]).astype(np.float32); z = (Yu[:, k] - Vu[:, k])/su[:, k]; q = (ru != f) & np.isfinite(z); D = lgb.Dataset(F[q], z[q], weight=wu[q], params=dict(max_bin=63, verbose=-1), free_raw_data=False).construct()
        ms = [lgb.train(dict(P, alpha=float(p)), D, rounds) for p in PROB]; h = np.where(ru == f)[0]; e = np.where(ro == f)[0]; r = own[e]; Fo = np.column_stack([Mo[e], value[r, k] - zero[r], value[r, k] - level[r]]).astype(np.float32); return k, f, ms, e, np.stack([m.predict(Fo, num_threads=1) for m in ms], 1), h, np.stack([m.predict(F[h], num_threads=1) for m in ms], 1), np.stack([m.predict(Ft, num_threads=1) for m in ms], 1)
    Qo = np.full((len(own), 8, len(PROB)), np.nan); Qu = np.full((use.sum(), 8, len(PROB)), np.nan); Qt = np.zeros((len(idx), 8, len(PROB))); models = {}
    for k, f, ms, e, vo, h, v, vt in pool_map(_call, [(k, f) for k in range(8) for f in range(RFOLDS)]): Qo[e, k] = vo; Qu[h, k] = v; Qt[:, k] += vt/RFOLDS; models[k, f] = ms
    Qo.sort(2); Qu.sort(2); Qt.sort(2); say('quantile models'); Z = (Yu - Vu)/su; mid = Qu[:, :, 3]; wide = np.ones(len(PROB)); w3 = np.repeat(wu[:, None], 8, 1)
    def wquantile(x, w, p): o = np.argsort(x); c = np.cumsum(w[o]); return x[o][np.searchsorted(c, p*c[-1])]
    for i, p in enumerate(PROB):
        if i == 3: continue
        den = Qu[:, :, i] - mid; ok = np.isfinite(Z) & np.isfinite(den) & (np.abs(den) > 1e-6); r = ((Z - mid)/np.where(ok, den, 1))[ok]; wide[i] = wquantile(r, w3[ok], 1 - p if p < .5 else p)
    # weight of the tails: the share of errors beyond the 0.1% and 99.9% points should be 0.2%
    from scipy.stats import norm
    def widened(Q):
        q = Q[:, :, 3:4] + wide*(Q - Q[:, :, 3:4])
        # Julia imposes this spacing in units of storm_size before adding the level error.
        for j in range(1, q.shape[2]):
            q[:, :, j] = np.maximum(q[:, :, j], q[:, :, j-1] + 1e-3)
        return q
    s_ = norm.ppf(PROB); q = widened(Qu)
    def beyond(tail): d = norm.ppf(.999) - s_[-1]; g_ = d*(1 + tail*d); lo = q[:, :, 0] - (q[:, :, 1] - q[:, :, 0])/(s_[1] - s_[0])*g_; hi = q[:, :, -1] + (q[:, :, -1] - q[:, :, -2])/(s_[-1] - s_[-2])*g_; ok = np.isfinite(Z) & np.isfinite(lo); return np.sum(w3[ok]*((Z < lo) | (Z > hi))[ok])/np.sum(w3[ok])
    grid = np.arange(0, 3.01, .1); b = [beyond(x) for x in grid]; tail = float(grid[int(np.argmin(np.abs(np.array(b) - .002)))]); say('widening', np.round(wide, 3), 'tail', tail, 'share beyond 99.8% range', round(beyond(tail), 5))
    with tree_file(run + '/range.trees') as io:
        for k in range(8):
            for i in range(len(PROB)): write_mean(io, f'range_{k+1}_{i+1}', [models[k, f][i] for f in range(RFOLDS)])
    def in_nt(rows, Q):
        """quantiles in nT, widened around the middle one, and wider for uncertain start values (with_added_error in distribution.jl)"""
        q = value[rows][:, :, None] + size[rows][:, :, None]*widened(Q); uncertain = np.nan_to_num(np.array(X[rows, names.index('level_error')], float)); added = np.maximum(uncertain**2 - LEVEL_ERROR_LEARNED**2, 0)[:, None]
        sd = (q[:, :, 5] - q[:, :, 1])/(2*norm.ppf(.95)); return (q[:, :, 3:4] + np.sqrt(1 + added/sd**2)[:, :, None]*(q - q[:, :, 3:4])).astype(np.float32)
    # Preserve the unspaced full-hour curves for the live width replay. The
    # service stretches these before imposing a positive gap and adding start
    # uncertainty. Fixed published quantiles alone cannot undo those steps.
    full = np.flatnonzero((kind[idx] == 0) & (issue[idx] % 60 == 0))
    rr = idx[full]
    raw = Qt[full, :7]
    curve = raw[:, :, 3:4] + wide * (raw - raw[:, :, 3:4])
    nominal = value[rr, :7, None] + size[rr, :7, None] * curve
    np.savez(run + '/range.npz', rows=idx, q=in_nt(idx, Qt), probabilities=PROB, widening=wide, tail=tail,
             replay_rows=rr, nominal_nt=nominal, gap_nt=.001*size[rr, :7])
    np.savez(run + '/range_training.npz', rows=own, q=in_nt(own, Qo), probabilities=PROB, widening=wide, tail=tail)       # full hours of the training years, each from models that did not learn from its years
    if not SCORED_VIEWS: return
    z = np.load(run + '/range.npz')['q']; yt = Y[idx]; on = (kind[idx] == 0) & (issue[idx] % 60 == 0) & (views()[idx] == 0); real = (kind[idx] == 0) & (views()[idx] == 1)
    for k in range(8): y = yt[:, k]; c = (y >= z[:, k, 1]) & (y <= z[:, k, 5]); f_ = lambda q: f'{100*np.mean(c[q & np.isfinite(y)]):.1f}% of {np.sum(q & np.isfinite(y))}'; say(f'target {k+1}: 90% range holds in {f_(on)}, start <= -50 {f_(on & (level[idx] <= -50))}, observed <= -50 {f_(on & (y <= -50))}, width {np.mean((z[:, k, 5] - z[:, k, 1])[on]):.1f} nT; as received {f_(real)}, start <= -50 {f_(real & (level[idx] <= -50))}; lost data {f_((kind[idx] > 0))}')

def package(run, out, identity):
    """model.txt and SHA256SUMS of a finished run"""
    import hashlib, shutil
    os.makedirs(out, exist_ok=True); z = np.load(run + '/range.npz'); num = lambda v: ','.join(repr(float(x)) for x in v)
    for n in ('wind_spread.txt', 'wind.trees', 'pressure.trees', 'corrections.trees', 'range.trees'): shutil.copy(run + '/' + n, out)
    with open(out + '/model.txt', 'w') as io: io.write(f"identity={identity}\nequation={open(run + '/equation').read().strip()}\nsecond_opinion={open(run + '/second_opinion.txt').read().strip()}\nprobabilities={num(z['probabilities'])}\nwidening={num(z['widening'])}\ntail={float(z['tail'])!r}\nwind_inputs={','.join(open(TABLE + 'wind_names.txt').read().split(chr(10)))}\ninputs={','.join(open(run + '/names.txt').read().split(chr(10)))}\n")
    rows = z['rows']; g = np.random.default_rng(4); pick = np.sort(g.choice(len(rows), 4000, replace=False)); rows[pick].astype(np.int64).tofile(run + '/check_rows.i64')
    v = final_value(np.array(load('final.f32', np.float32, 8, run)[rows[pick]], float)); np.concatenate([v[:, :, None], z['q'][pick]], 2).astype(np.float32).tofile(run + '/check_values.f32')
    with open(out + '/SHA256SUMS', 'w') as io:
        for n in ('model.txt', 'wind_spread.txt', 'wind.trees', 'pressure.trees', 'corrections.trees', 'range.trees'): io.write(hashlib.sha256(open(out + '/' + n, 'rb').read()).hexdigest() + '  ' + n + '\n')

if __name__ == '__main__':
    read_split(sys.argv[2])
    {'preflight': preflight, 'split': split, 'wind': wind, 'pressure': pressure, 'spread': spread, 'mean': mean, 'share': share, 'range': ranges, 'package': package}[sys.argv[1]](*[a.rstrip('/') for a in sys.argv[2:]])
