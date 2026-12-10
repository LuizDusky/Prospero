#!/usr/bin/env python3
"""Replay trusted local PS/CS captures, never materialize guest addresses or publish cache aliases.

The C++ fixture validates the record checksum, static state, resource layout,
full emitted-source fingerprint and native key. Optional .ref input SHA256
is an independent check against the original runtime cache identity.
"""
import argparse
import concurrent.futures
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('executable', type=Path)
    p.add_argument('captures', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--flags', type=Path, required=True, help='effective-flags.txt of the producing run')
    p.add_argument('--refs', type=Path, help='native-functions-v2/<OS build> directory')
    p.add_argument('--jobs', type=int, default=2)
    p.add_argument('--limit', type=int, default=0)
    args = p.parse_args()
    if not 1 <= args.jobs <= 8 or args.limit < 0:
        p.error('jobs must be 1..8 and limit nonnegative')
    exe = args.executable.resolve(strict=True)
    args.output.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith('KYTY_')}
    for line in args.flags.read_text().splitlines():
        key, sep, value = line.partition('=')
        if sep and (key.startswith('KYTY_MSL_') or key in ('KYTY_METAL_TESS_FUSE_FACTORS', 'KYTY_METAL_DISABLE_RAYTRACING')):
            if key in ('KYTY_MSL_OVERRIDE_FILE', 'KYTY_MSL_SKIP_HASH', 'KYTY_MSL_SKIP_STAGE', 'KYTY_MSL_CS_RED', 'KYTY_MSL_PS_RED'):
                p.error('diagnostic shader override/skip is not eligible for exact replay')
            env[key] = value
    inputs = []
    unsupported = 0
    for file in sorted(args.captures.glob('*.variant')):
        with file.open('rb') as f:
            header = f.read(36)
        if len(header) != 36:
            continue
        magic, version, stage, _, _, _, _, lo, hi = struct.unpack('<9I', header)
        if magic != 0x5659544b or version != 1:
            continue
        if stage not in (2, 4):
            unsupported += 1
            continue
        inputs.append((file, f'{lo | (hi << 32):016x}'))
    if args.limit:
        inputs = inputs[:args.limit]

    def run(item):
        file, native = item
        dst = args.output / (file.stem + '.metal')
        log = args.output / (file.stem + '.log')
        try:
            with log.open('wb') as out:
                result = subprocess.run([str(exe), '--native-variant-replay', str(file.resolve()), str(dst.resolve())], env=env, stdout=out, stderr=subprocess.STDOUT, timeout=120)
            if result.returncode != 0:
                return file.name, False, f'replay exit {result.returncode}'
            if args.refs:
                ref = args.refs / (native + '.ref')
                if not ref.is_file():
                    return file.name, False, 'runtime source reference not present'
                parts = ref.read_text().strip().split('/')
                if len(parts) != 3 or hashlib.sha256(dst.read_bytes()).hexdigest() != parts[2]:
                    return file.name, False, 'runtime SHA256 mismatch'
            return file.name, True, 'exact source/key' + (' and runtime SHA256' if args.refs else '')
        except (OSError, subprocess.TimeoutExpired) as exc:
            return file.name, False, str(exc)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(run, inputs))
    for name, ok, reason in results:
        print(('PASS ' if ok else 'FAIL ') + name + ' ' + reason)
    count = sum(ok for _, ok, _ in results)
    print(f'exact={count}/{len(results)} non-PS/CS metadata-only={unsupported}')
    return 0 if results and count == len(results) else 1


if __name__ == '__main__':
    sys.exit(main())
