#!/usr/bin/env python3
"""Compile every captured tessellation triplet with modeled resource bindings.

Usage: python3 tools/test_captured_patch_batch.py <shader_cfg_tests> <output-dir> <capture-dir>...
Keep capture binaries, modeled MSL, libraries and logs outside the source tree.
This is a translation/compilation test, not live guest resource validation.
"""
import concurrent.futures
import json
import os
from pathlib import Path
import re
import subprocess
import sys


def main():
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    binary = Path(sys.argv[1]).resolve(strict=True)
    output = Path(sys.argv[2]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    captures = {}
    for name in sys.argv[3:]:
        root = Path(name).resolve(strict=True)
        for meta in sorted(root.glob('*.txt')):
            m = re.fullmatch(r'([0-9a-f]{16}-[0-9a-f]{16}-[0-9a-f]{16})-cp(\d+)-(\d+)-d(\d+)-p(\d+)-t(\d+)\.txt', meta.name)
            if m:
                captures[meta.stem] = (meta, m.groups()[1:])
    if not captures:
        raise SystemExit('No tessellation capture metadata found')
    env = {k: v for k, v in os.environ.items() if not k.startswith('KYTY_')}
    env.update(KYTY_METAL_DISABLE_RAYTRACING='1', KYTY_MSL_DEVICE_COHERENCE='1')

    def check(item):
        key, (meta, shape) = item
        folder = output / key
        folder.mkdir(exist_ok=True)
        inp, out, domain, part, topology = shape
        stages = ['ls', 'hs', 'tes']
        results = []
        try:
            files = [meta.with_name(key + '-' + s + '.bin') for s in stages]
            data = meta.read_text()
            users = []
            for stage, f in zip(stages, files):
                m = re.search(r'^' + stage + r' hash=[0-9a-f]+ dwords=(\d+) user_data_count=(\d+)', data, re.M)
                if not m or not f.is_file() or f.stat().st_size != int(m[1]) * 4:
                    raise ValueError('missing or mismatched ' + stage + ' capture')
                users.append(m[2])
            for i, stage in enumerate(stages):
                msl = folder / (stage + '.metal')
                air = folder / (stage + '.air')
                library = folder / (stage + '.metallib')
                # Preserve each failure and continue with the remaining stages.
                commands = [
                    ('translate', [str(binary), '--tess-msl-shape', str(files[0]), str(files[1]), inp, out, str(files[2]), domain, part, topology, str(i), users[i], '64', str(msl)]),
                    ('compile', ['xcrun', '-sdk', 'macosx', 'metal', '-std=metal3.0', '-c', str(msl), '-o', str(air)]),
                    ('library', ['xcrun', '-sdk', 'macosx', 'metallib', str(air), '-o', str(library)]),
                ]
                row = {'stage': stage, 'success': False}
                for phase, cmd in commands:
                    log = folder / (stage + '-' + phase + '.log')
                    try:
                        with log.open('w') as f:
                            result = subprocess.run(cmd, env={**env, "KYTY_TESS_CAPTURE_METADATA": str(meta)}, stdout=f, stderr=subprocess.STDOUT, timeout=90)
                        if result.returncode:
                            row.update(phase=phase, returncode=result.returncode, log=str(log))
                            break
                    except subprocess.TimeoutExpired:
                        row.update(phase=phase, timeout=True, log=str(log))
                        break
                else:
                    row['success'] = True
                results.append(row)
        except (OSError, ValueError) as exc:
            results.append({'success': False, 'phase': 'metadata', 'error': str(exc)})
        return {'capture': key, 'shape': [int(x) for x in shape], 'stages': results}

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        rows = []
        for row in pool.map(check, sorted(captures.items())):
            rows.append(row)
            print(row['capture'], ' '.join(s.get('stage', '?') + ('=PASS' if s['success'] else '=' + s.get('phase', 'FAIL')) for s in row['stages']), flush=True)
    (output / 'results.json').write_text(json.dumps(rows, indent=2) + '\n')
    passed = sum(s['success'] for row in rows for s in row['stages'])
    total = len(rows) * 3
    print(f'Captured-stage compile coverage: {passed}/{total}; triplets: {len(rows)}', flush=True)
    return 0 if passed == total else 1


if __name__ == '__main__':
    sys.exit(main())
