import tempfile,os,sys,subprocess,numpy as np,pandas as pd
from pathlib import Path
for key in ("STORM_ALLOW_POST2019", "HOLD_SCORES"):
    os.environ.pop(key, None)
T = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
script = T / 'collect_present.py'
assert 'RUNS, OUT = sys.argv[1:3]' in script.read_text()
C = ['issue_time_utc', 'model_step_hours', 'observation_dst_nt', 'superlearner_e', 'superlearner_e_lo_nt', 'superlearner_e_hi_nt', 'superlearner_a_floor', 'static_stack', 'persistence', 'burton', 'burton_full', 'obrien', 'climatology', 't1r_analog', 'direct_gbm', 'oracle_realized']
with tempfile.TemporaryDirectory() as root:
    out=Path(root)/'present.pkl'
    for label in 'AC':
        d=Path(root)/label/'operational/superlearner_rolling'
        d.mkdir(parents=True)
        for year in range(2014,2020):
            f=pd.DataFrame({k:np.ones(2) for k in C})
            f['issue_time_utc']=[f'{year}-12-31T16:00:00Z',f'{year}-12-31T17:00:00Z']
            f.to_csv(d/f'learn_year_{year}.csv',index=False)
    result=subprocess.run([sys.executable,'-B',str(script),root,str(out)],capture_output=True,text=True)
    if result.returncode:
        print(result.stderr)
        sys.exit(result.returncode)
    assert len(pd.read_pickle(out))==22
    assert int(Path(str(out)+'.last_hour').read_text())==219143
    print('UTC Z staging and calendar boundary passed')
