import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

T = Path(__file__).resolve().parents[1]
if __name__ == '__main__' and len(sys.argv) > 1 and not sys.argv[1].startswith('-'):
    T = Path(sys.argv.pop(1))
script = T / 'collect_present.py'
C = ['issue_time_utc', 'model_step_hours', 'observation_dst_nt', 'superlearner_e', 'superlearner_e_lo_nt', 'superlearner_e_hi_nt', 'superlearner_a_floor', 'static_stack', 'persistence', 'burton', 'burton_full', 'obrien', 'climatology', 't1r_analog', 'direct_gbm', 'oracle_realized']


class Baseline(unittest.TestCase):
    def test_utc_z_staging_and_calendar_boundary(self):
        self.assertIn('RUNS, OUT = sys.argv[1:3]', script.read_text())
        env = os.environ.copy()
        for key in ("STORM_ALLOW_POST2019", "HOLD_SCORES"):
            env.pop(key, None)
        with tempfile.TemporaryDirectory() as root:
            out = Path(root)/'present.pkl'
            for label in 'AC':
                d = Path(root)/label/'operational/superlearner_rolling'
                d.mkdir(parents=True)
                for year in range(2014, 2020):
                    f = pd.DataFrame({k: np.ones(2) for k in C})
                    f['issue_time_utc'] = [f'{year}-12-31T16:00:00Z', f'{year}-12-31T17:00:00Z']
                    f.to_csv(d/f'learn_year_{year}.csv', index=False)
            result = subprocess.run([sys.executable, '-B', str(script), root, str(out)],
                                    capture_output=True, text=True, env=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(len(pd.read_pickle(out)), 22)
            self.assertEqual(int(Path(str(out)+'.last_hour').read_text()), 219143)


if __name__ == '__main__':
    unittest.main(verbosity=2)
