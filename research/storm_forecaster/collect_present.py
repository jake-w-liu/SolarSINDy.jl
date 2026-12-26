import sys
# Collects the stored forecasts of the present method (runs A and C) for the released years as one file.
import pandas as pd
import os
from train import FIRST_TEST_HOUR, HORIZON, post2019_allowed, require_assessment
require_assessment(0)
RUNS, OUT = sys.argv[1:3]; C = ['issue_time_utc', 'model_step_hours', 'superlearner_e', 'superlearner_e_lo_nt', 'superlearner_e_hi_nt', 'superlearner_a_floor', 'static_stack', 'persistence', 'burton', 'burton_full', 'obrien', 'climatology', 't1r_analog', 'direct_gbm']
f = []
for run in 'AC':
    for y in range(2014, int(os.environ.get('STORM_BASELINE_LAST_YEAR', '2025')) + 1 if post2019_allowed() else 2020): d = pd.read_csv(f'{RUNS}/{run}/operational/superlearner_rolling/learn_year_{y}.csv', usecols=C); d['run'] = run; f.append(d)
d = pd.concat(f, ignore_index=True)
elapsed = pd.to_datetime(d.issue_time_utc, utc=True) - pd.Timestamp('1995-01-01', tz='UTC')
if elapsed.isna().any() or (elapsed % pd.Timedelta(hours=1) != pd.Timedelta(0)).any():
    raise ValueError('the hourly references need complete UTC hours')
d['t'] = (elapsed // pd.Timedelta(hours=1)).astype(int)
d = d.drop(columns='issue_time_utc')
# Keep the common seven-hour outcome wholly inside the released period.
if not post2019_allowed():
    d = d.loc[d.t + HORIZON < FIRST_TEST_HOUR].copy()
d.to_pickle(OUT)
with open(OUT + '.last_hour', 'w') as stream:
    stream.write(str(int(d.t.max()) + HORIZON))
print(d.groupby(['run', 'model_step_hours']).size()); print(d.isna().sum())
