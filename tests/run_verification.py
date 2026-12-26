"""Run the complete Z2YY v3 feature verification suite.

Usage:
    python tests/run_verification.py
    python tests/run_verification.py --with-100k
    python tests/run_verification.py --existing
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import unittest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def run_new_suite():
    loader = unittest.TestLoader()
    suite = loader.discover(start_dir=os.path.join(PROJECT_ROOT, 'tests'), top_level_dir=PROJECT_ROOT)
    runner = unittest.TextTestRunner(verbosity=2)
    return runner.run(suite)


def run_existing_smoke():
    env = dict(os.environ)
    env.setdefault('PYTHONIOENCODING', 'utf-8')
    scripts = ['test_all_features.py', 'test_bug_fixes.py']
    results = {}
    for script in scripts:
        path = os.path.join(PROJECT_ROOT, script)
        if not os.path.exists(path):
            results[script] = {'status': 'missing'}
            continue
        proc = subprocess.run([sys.executable, path], cwd=PROJECT_ROOT, env=env,
                              capture_output=True, text=True, encoding='utf-8',
                              errors='replace')
        results[script] = {
            'returncode': proc.returncode,
            'tail': (proc.stdout or '')[-4000:],
        }
    return results


def run_100k_benchmark():
    video = os.path.join(PROJECT_ROOT, '_tmp', 'test100k.mp4')
    cmd = [sys.executable, os.path.join(PROJECT_ROOT, 'tools', 'benchmark_100k.py')]
    if os.path.exists(video):
        cmd += ['--video', video]
    else:
        cmd += ['--generate', '--frames', '100000']
    proc = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True,
                          encoding='utf-8', errors='replace')
    report = None
    try:
        report = json.loads(proc.stdout)
    except Exception:
        report = {'raw': proc.stdout[-4000:], 'error': proc.stderr[-4000:]}
    return {'returncode': proc.returncode, 'report': report}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--with-100k', action='store_true')
    parser.add_argument('--existing', action='store_true')
    args = parser.parse_args()

    started = time.time()
    result = run_new_suite()
    report = {
        'timestamp': int(time.time()),
        'duration_seconds': round(time.time() - started, 2),
        'new_suite': {
            'tests_run': result.testsRun,
            'failures': len(result.failures),
            'errors': len(result.errors),
            'skipped': len(result.skipped),
            'success': result.wasSuccessful(),
            'failure_details': [str(x[1])[-2000:] for x in result.failures],
            'error_details': [str(x[1])[-2000:] for x in result.errors],
        },
    }
    if args.existing:
        report['existing_smoke'] = run_existing_smoke()
    if args.with_100k:
        report['benchmark_100k'] = run_100k_benchmark()
    report['success'] = bool(report['new_suite']['success'])
    if 'existing_smoke' in report:
        report['success'] = report['success'] and all(
            v.get('returncode') == 0 for v in report['existing_smoke'].values())
    if 'benchmark_100k' in report:
        report['success'] = report['success'] and report['benchmark_100k'].get('returncode') == 0

    out_path = os.path.join(PROJECT_ROOT, 'verification_report.json')
    with open(out_path, 'w', encoding='utf-8') as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f'Report written to {out_path}')
    return 0 if report['success'] else 1


if __name__ == '__main__':
    sys.exit(main())
