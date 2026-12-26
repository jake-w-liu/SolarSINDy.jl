"""Resume a training run only from completed, unchanged steps. No forecast scoring here."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent.parent
STEPS = (
    ('split',      'left_out.u8 left_out_targets.u8'),
    ('equation',   'equation'),
    ('wind',       'driver.f32 served.u8 wind.trees'),
    ('pressure',   'pressure.f32 pressure.trees'),
    ('spread',     'wind_spread.txt'),
    ('main',       'inputs.f32 base.f32 spread.f32 level.f32 second.f32 names.txt main_last_hour.txt'),
    ('mean',       'mean.f32 corrections.trees'),
    ('share',      'final.f32 second_opinion.txt'),
    ('range',      'range.npz range_training.npz range.trees'),
    ('references', 'references.f32 persistence.f32'),
)


def digest(path):
    checksum = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


def inputs(run):
    # Bind the split to the code, model inputs and date policy, including station timestamps.
    paths = [run / 'split.json', PACKAGE / 'Project.toml', PACKAGE / 'Manifest.toml']
    paths.extend(HERE.glob('*.jl'))
    paths.extend(HERE.glob('*.py'))
    paths.extend(HERE.glob('*.csv'))
    paths.extend((PACKAGE / 'src' / 'storm_forecaster').glob('*.jl'))
    paths.extend(Path(os.getenv('STORM_TABLE', 'table')).glob('*'))
    for setting, default, patterns in (
        ('STORM_ARCHIVE_STORE', 'archive', ['history.bin', '*.f64']),
        ('STORM_REALTIME_STORE', 'realtime', ['*.f64', '*.f32', '*.i64', '*.u8']),
        ('STORM_SHOWN_STORE', 'shown', ['*.f64']),
    ):
        for pattern in patterns:
            paths.extend(Path(os.getenv(setting, default)).glob(pattern))
    return {'files': {str(p): digest(p) for p in paths if p.is_file()},
            'policy': {k: os.getenv(k, '0') for k in ('HOLD_SCORES', 'STORM_ALLOW_POST2019')}}


def command(step, run, first, last):
    julia = [os.getenv('JULIA', 'julia'), '--startup-file=no', '--project=' + str(PACKAGE),
             '--threads=' + os.getenv('JL_THREADS', '4')]
    if step == 'equation':
        return julia + [HERE / 'fit_equation.jl', run, first, last]
    if step == 'main':
        return julia + [HERE / 'build_table.jl', 'main', run]
    if step == 'references':
        return julia + [HERE / 'references.jl', run, run / 'driver.f32']
    args = [sys.executable, '-u', HERE / 'train.py', step, run]
    return args + ([first, last] if step == 'preflight' else [])


def outputs(run, names):
    files = {name: run / name for name in names.split()}
    for path in files.values():
        if not path.is_file() or path.is_symlink() or not path.stat().st_size:
            raise ValueError(f'incomplete or linked stage output: {path}')
    return {name: digest(path) for name, path in files.items()}


def execute(run, first, last):
    stop = os.getenv('STOP_AFTER', '')
    if stop not in ('', 'mean', 'spread'):
        raise ValueError('STOP_AFTER must be empty, mean or spread')
    subprocess.run(command('preflight', run, first, last), check=True)
    state = run / '.completed.json'
    if os.path.lexists(run / '.completed.tmp') or state.is_symlink():
        raise ValueError('uncommitted or linked progress file; start a fresh run')
    before = inputs(run)
    saved = {'inputs': before, 'steps': {}}
    if state.exists():
        saved = json.loads(state.read_text())
        if saved['inputs'] != before:
            raise ValueError('inputs, source or date policy changed; start a fresh run')
    done = saved['steps']
    if list(done) != [s for s, _ in STEPS][:len(done)]:
        raise ValueError('inconsistent stage order')
    # Check the entire old run before launching anything. An interrupted step can leave nonempty files.
    for stage, files in STEPS:
        if stage in done:
            if outputs(run, files) != done[stage]:
                raise ValueError(f'{stage} changed after completion; start a fresh run')
        elif any(os.path.lexists(run / f) for f in files.split()):
            raise ValueError(f'unverified or partial {stage} output; start a fresh run')
    for stage, files in STEPS:
        if stage not in done:
            subprocess.run(command(stage, run, first, last), check=True)
            done[stage] = outputs(run, files)
            temporary = run / '.completed.tmp'
            with temporary.open('x', encoding='utf-8') as stream:
                json.dump(saved, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, state)
        if stage == stop:
            break
    if inputs(run) != before:
        raise ValueError('training inputs changed during execution; discard this run')
    print('chain finished through', list(done)[-1])


def main(name, first, last):
    if not name or name in ('.', '..') or Path(name).name != name:
        raise ValueError('expect one run name')
    run = Path('runs') / name
    if run.is_symlink() or not (run / 'split.json').is_file():
        raise ValueError('expect a dedicated run folder containing split.json')
    lock = run / '.chain.lock'
    lock.mkdir()
    try:
        execute(run, first, last)
    finally:
        lock.rmdir()


if __name__ == '__main__':
    main(*sys.argv[1:])
