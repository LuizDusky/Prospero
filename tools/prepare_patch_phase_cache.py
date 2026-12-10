#!/usr/bin/env python3
"""Generate optional LS+HS candidates from local captured stage keys.

Probe names identify exact executed triplets. Consecutive LS/HS/TES creation
logs are weaker candidate provenance, not proof that a pair executed. The
runtime independently checks current IR side effects, exact native keys,
source identity, ABI and pipeline limits before using any fused library.
"""
import argparse
import hashlib
import re
import subprocess
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('helper', type=Path)
    p.add_argument('cache', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('runs', type=Path, nargs='+')
    p.add_argument('--os-build', default=subprocess.check_output(['sysctl', '-n', 'kern.osversion'], text=True).strip())
    args = p.parse_args()
    helper = args.helper.resolve(strict=True)
    refs = args.cache / 'native-functions-v2' / args.os_build
    args.output.mkdir(parents=True, exist_ok=True)
    pairs = {}
    for run in args.runs:
        for f in (run / 'patch-probe').glob('*'):
            m = re.search(r'_LS-([0-9a-f]{16})_HS-([0-9a-f]{16})_TES-[0-9a-f]{16}_(\d+)-', f.name)
            if m and (f / 'complete.txt').is_file():
                pairs[(m[1], m[2])] = (int(m[3]), 'completed-probe')
        log = run / 'run.log'
        if not log.is_file():
            continue
        rows = re.findall(r'\[MetalTess\] stage=(\d+) guest=([0-9a-f]+) native=([0-9a-f]+) LS=(\d+) HS=(\d+)', log.read_text(errors='replace'))
        for a, b, c in zip(rows, rows[1:], rows[2:]):
            if (a[0], b[0], c[0]) == ('6', '7', '8') and a[3:] == b[3:] == c[3:]:
                pairs.setdefault((a[2], b[2]), (None, 'consecutive-stage-candidate'))
    def get(native):
        f = refs / (native + '.ref')
        if not f.is_file(): return None
        parts = f.read_text().strip().split('/')
        if len(parts) != 3 or parts[0] not in ('native-metal3-safe-v1', 'native-metal32-safe-v1') or not re.fullmatch('[a-f0-9]{64}', parts[1]) or parts[1] != parts[2]: return None
        src = args.cache / parts[0] / args.os_build / (parts[1] + '.metal')
        if not src.is_file() or hashlib.sha256(src.read_bytes()).hexdigest() != parts[1]: return None
        return src
    ready = rejected = missing = 0
    unique = set()
    manifest = []
    for (lk, hk), (cp, provenance) in pairs.items():
        ls, hs = get(lk), get(hk)
        if ls is None or hs is None: missing += 1; continue
        m = re.search(r'const uint tess_patch=tess_vertex/(\d+)u;', ls.read_text())
        if not m or (cp is not None and cp != int(m[1])): rejected += 1; continue
        cp = int(m[1]); rb = '1' if 'tess_phase [[buffer(9)]]' in hs.read_text() else '0'
        tmp = args.output / (lk + '-' + hk + '.tmp')
        proc = subprocess.run([str(helper), str(ls), str(hs), str(cp), rb, str(tmp)], capture_output=True)
        if proc.returncode: rejected += 1; continue
        digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
        target = args.output / (digest + '.metal')
        tmp.replace(target); unique.add(digest); ready += 1
        manifest.append(f'{lk} {hk} {cp} {rb} {digest} {provenance}')
    (args.output / 'pairs.txt').write_text('\n'.join(manifest) + '\n')
    print(f'candidate_pairs={len(pairs)} generated_pairs={ready} unique_sources={len(unique)} ineligible={rejected} missing_or_changed_ref={missing}')
    return 0 if ready else 1


if __name__ == '__main__':
    raise SystemExit(main())
