from datetime import datetime
from pathlib import Path
import struct, csv, argparse
parser = argparse.ArgumentParser()
parser.add_argument('archive_store',type=Path)
parser.add_argument('baselines',type=Path)
args=parser.parse_args()
origin=datetime(1995,1,1)
first=int((args.archive_store/'history.bin').read_text())
with (args.archive_store/'10.f64').open('rb') as history:
    def expected(t):
        if not 166559 <= t < 166560 + 24*7:
            raise ValueError('Outside the first week of 2014')
        history.seek((t-first)*8)
        return struct.unpack('<d',history.read(8))[0]
    for run in ('A','C'):
        same,previous,count=0,0,0
        with (args.baselines/run/'operational'/'superlearner_rolling'/'learn_year_2014.csv').open() as entry:
            for row in csv.DictReader(entry):
                if int(row['model_step_hours'])!=1:
                    continue
                t=int((datetime.fromisoformat(row['issue_time_utc'])-origin).total_seconds()/3600)
                same+=float(row['latest_dst_nt'])==expected(t)
                previous+=float(row['latest_dst_nt'])==expected(t-1)
                count+=1
                if count==168:
                    break
        print(run,'first week of 2014, aligned issue anchors',same,'of',count,'previous hour',previous)
        if same!=168 or previous==same:
            raise AssertionError('Mismatched hourly reference anchors')
