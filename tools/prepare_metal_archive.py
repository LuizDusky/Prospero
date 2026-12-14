"""Build a bounded archive out of process, then verify with a fresh Metal device."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('builder', type=Path)
    p.add_argument('cache', type=Path)
    p.add_argument('tag')
    p.add_argument('--limit', type=int, default=512)
    p.add_argument('--compute-only', action='store_true')
    p.add_argument('--recent-only', action='store_true', help='only first uses from the latest session')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--if-needed', action='store_true', help='skip recording when all eligible keys already hit')
    mode.add_argument('--test-only', action='store_true')
    mode.add_argument('--replay', choices=('driver', 'archive'), help='measure existing pipelines without recording')
    args = p.parse_args()
    if not 1 <= args.limit <= 8192:
        p.error('expected 1 to 8192 jobs')
    if not args.cache.is_dir() or not args.tag.isascii() or not args.tag.replace('-', '').replace('_', '').isalnum() or len(args.tag)>64:
        p.error('invalid existing cache directory or journal tag')
    env = {k:v for k,v in os.environ.items() if not k.startswith(('KYTY_', 'PROSPERO_'))}
    env.update(KYTY_METAL_CACHE_DIR=str(args.cache.resolve()),
               KYTY_METAL_NATIVE_CACHE_DIR=str(args.cache.resolve()),
               KYTY_METAL_PIPELINE_JOURNAL='1', KYTY_METAL_PIPELINE_JOURNAL_TAG=args.tag,
               KYTY_MSL_ONLY='1')
    if args.recent_only:
        env['PROSPERO_RECENT_ONLY'] = '1'
    if args.compute_only:
        env['PROSPERO_COMPUTE_ONLY'] = '1'
    def run(mode, candidate=''):
        return subprocess.check_output([args.builder.resolve(), mode, str(candidate), str(args.limit)],
                                       env=env, text=True, timeout=900).strip()
    dest = Path(run('path'))
    if not dest.is_relative_to(args.cache.resolve()) or not dest.name.endswith('.verified.metallib'):
        raise ValueError('unexpected device archive path')
    if args.replay:
        if args.replay == 'archive':
            if not dest.is_file():
                p.error('no verified archive')
            env['KYTY_METAL_READONLY_ARCHIVE'] = str(dest)
        run('replay')
        return
    if args.if_needed and dest.is_file():
        env['KYTY_METAL_READONLY_ARCHIVE'] = str(dest)
        try:
            run('verify', dest)
        except subprocess.CalledProcessError as error:
            if error.returncode != 8:
                raise
        else:
            print('Already verified', dest)
            return
        finally:
            del env['KYTY_METAL_READONLY_ARCHIVE']
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix='archive-') as tmp:
        candidate = Path(tmp)/'candidate.metallib'
        # Reuse verified inputs for pipeline creation. The recorder uses
        # a separate empty archive and strips binaryArchives on each copy.
        if dest.is_file():
            env['KYTY_METAL_READONLY_ARCHIVE'] = str(dest)
        run('record', candidate)
        env['KYTY_METAL_READONLY_ARCHIVE'] = str(candidate)
        run('verify', candidate)
        print('Verified', candidate.stat().st_size, 'bytes')
        if not args.test_only:
            os.replace(candidate, dest)
            print('Published locally', dest)


if __name__ == '__main__':
    main()
