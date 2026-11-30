#!/usr/bin/env python3
"""Consume Stage 1 isolated pairing, numerical checks and unchanged budgets."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from run_stage1_benchmarks import _collect, _numerical_check, _performance_input, _write_plot_and_arrays
from run_stage5_benchmarks import record_gate
from src.stage1_benchmark import compare_performance
from src.stage6_validation import source_checksum


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-repo',type=Path,required=True)
    parser.add_argument('--head-repo',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--repeats',type=int,default=5)
    parser.add_argument('--draws',type=int,default=2048)
    parser.add_argument('--timeout',type=float,default=180.)
    a = parser.parse_args()
    if a.repeats < 3:
        raise ValueError('At least three isolated pairs required')
    out = a.output_dir.resolve(); out.mkdir(parents=True,exist_ok=False)
    spec = dict(consumer_repo=str(a.head_repo.resolve()),consumer_sha256=source_checksum(a.head_repo),draws=a.draws,
                threads=1,repeats=a.repeats,seed=61001,posterior_seed=161001,minimum_ess=256,minimum_accepted=512,
                comparison='same new consumer on both static engines; new feature has no historical transient baseline',
                budgets='unchanged Stage 1 time/memory/MAD and Stage 5 hard 1 GiB RSS')
    (out/'stage6-config.json').write_text(json.dumps(spec,indent=2)+'\n')
    kwargs = dict(base_repo=a.base_repo.resolve(),head_repo=a.head_repo.resolve(),
                  worker=Path(__file__).with_name('stage6_benchmark_worker.py'),output_dir=out,repeats=a.repeats,timeout_seconds=a.timeout)
    report = dict(config=spec,status='failed',cases={})
    try:
        initial = _collect(**kwargs,label='initial')
        performance = {mode:compare_performance(_performance_input(initial[mode]['base']),_performance_input(initial[mode]['head']))
                       for mode in ('cold','warm')}
        confirm = (_collect(**kwargs,label='confirmation') if any(p['status'] == 'confirmation_required' for p in performance.values()) else None)
        for mode in ('cold','warm'):
            sample = initial[mode]
            numerical = _numerical_check(sample,out)
            gates = [record_gate(sample)]
            rows = sample['base']+sample['head']
            if confirm is not None:
                gates.append(record_gate(confirm[mode])); rows += confirm[mode]['base']+confirm[mode]['head']
                other = _numerical_check(confirm[mode],out,reference_record=sample['base'][0])
                numerical['confirmation'] = other
                numerical['passed'] &= other['passed']
                performance[mode] = compare_performance(_performance_input(sample['base']),_performance_input(sample['head']),
                            confirmation_base=_performance_input(confirm[mode]['base']),confirmation_head=_performance_input(confirm[mode]['head']))
            physics = (all(r.get('minimum_ess',0)>=256 and r.get('minimum_accepted',0)>=512 for r in rows)
                       and len({r.get('input_sha256') for r in rows}) == 1)
            report['cases'][mode] = dict(numerical=numerical,record_gates=gates,physics=physics,performance=performance[mode])
        report['status'] = 'passed' if all(c['numerical']['passed'] and c['physics'] and all(g['status']=='passed' for g in c['record_gates'])
                             and c['performance']['status']=='passed' for c in report['cases'].values()) else 'unmet'
        if all(r.get('status')=='completed' for modes in initial.values() for rows in modes.values() for r in rows):
            _write_plot_and_arrays(initial,out)
    except Exception as error:
        report['error'] = str(error)
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    files = sorted(p for p in out.rglob('*') if p.is_file())
    (out/'manifest.json').write_text(json.dumps(dict(files={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}),indent=2)+'\n')
    print(json.dumps(report,indent=2))
    return int(report['status'] != 'passed')


if __name__ == '__main__':
    raise SystemExit(main())
