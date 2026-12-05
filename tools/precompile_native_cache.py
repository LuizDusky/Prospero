#!/usr/bin/env python3
"""Populate Prospero's opt-in native library cache from exact final MSL.
No driver binary archive. Run while the game is closed to avoid CPU contention.
"""
import argparse, concurrent.futures, hashlib, os, pathlib, subprocess, tempfile, time

DEVICE_COHERENCE_MARKER=b"// KYTY_MSL_DEVICE_COHERENCE_3_2"
CACHE_PROFILES=(
    ("native-metal3-safe-v1","-std=metal3.0"),
    ("native-metal32-safe-v1","-std=metal3.2"),
)

def source_profile(data):
    return CACHE_PROFILES[int(DEVICE_COHERENCE_MARKER in data)]

def cmd(*args):
    return subprocess.check_output(args, text=True).strip()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache_dir",type=pathlib.Path)
    p.add_argument("--import-dir",type=pathlib.Path,action="append",default=[])
    p.add_argument("--jobs",type=int,default=os.cpu_count() or 1)
    p.add_argument("--limit",type=int,default=0,help="maximum missing libraries across both language profiles; 0 means all")
    p.add_argument("--import-only",action="store_true")
    a=p.parse_args()
    if a.jobs<1 or a.jobs>min(64,os.cpu_count() or 1) or a.limit<0:p.error("invalid jobs/limit")
    cache_dir=a.cache_dir.resolve()
    os_build=cmd("sysctl","-n","kern.osversion")
    roots={profile:cache_dir/profile/os_build for profile,_ in CACHE_PROFILES}
    for root in roots.values():root.mkdir(parents=True,exist_ok=True)
    imported={profile:0 for profile in roots}
    for directory in a.import_dir:
        for f in sorted(directory.glob("*.metal"),key=lambda f:f.stat().st_mtime):
            data=f.read_bytes()
            profile,_=source_profile(data)
            root=roots[profile]
            dst=root/(hashlib.sha256(data).hexdigest()+".metal")
            if not dst.exists():
                with tempfile.NamedTemporaryFile(dir=root,delete=False) as tmp:
                    tmp.write(data);name=tmp.name
                os.replace(name,dst);imported[profile]+=1
    pending=[]
    for profile,standard in CACHE_PROFILES:
        root=roots[profile]
        sources=list(root.glob("*.metal"))
        missing=[f for f in sources if not f.with_suffix(".metallib").is_file()]
        pending.extend((f,profile,standard) for f in missing)
        print(f"Native cache {root}: imported={imported[profile]} sources={len(sources)} missing={len(missing)}",flush=True)
    pending.sort(key=lambda item:(item[0].stat().st_mtime,str(item[0])))
    print(f"Native cache total: imported={sum(imported.values())} missing={len(pending)} workers={a.jobs}",flush=True)
    if a.import_only:return 0
    compiler=cmd("xcrun","-sdk","macosx","-f","metal")
    sdk=cmd("xcrun","--sdk","macosx","--show-sdk-path")
    if a.limit:pending=pending[:a.limit]
    def compile_one(item):
        f,profile,standard=item
        data=f.read_bytes()
        if hashlib.sha256(data).hexdigest()!=f.stem:return f,False,"content hash mismatch"
        if source_profile(data)!=(profile,standard):
            return f,False,"source language profile mismatch; import it into the matching profile"
        with tempfile.TemporaryDirectory(dir=f.parent,prefix="compile-") as tmp:
            dst=pathlib.Path(tmp)/"output.metallib"
            r=subprocess.run([compiler,"-isysroot",sdk,standard,"-fmetal-math-mode=safe",
                "-fmetal-math-fp32-functions=precise","-w",str(f),"-o",str(dst)],capture_output=True,text=True)
            if r.returncode or not dst.is_file():return f,False,r.stderr[-1000:]
            os.replace(dst,f.with_suffix(".metallib"))
        return f,True,""
    start=time.monotonic();ok=failed=0
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.jobs) as pool:
        for future in concurrent.futures.as_completed([pool.submit(compile_one,item) for item in pending]):
            path,success,error=future.result()
            if success:ok+=1
            else:failed+=1;print(f"Failed {path.name}: {error}",flush=True)
            if (ok+failed)%10==0 or ok+failed==len(pending):print(f"Native cache: {ok} compiled, {failed} failed / {len(pending)} ({time.monotonic()-start:.1f}s)",flush=True)
    return int(failed!=0)

if __name__=="__main__":raise SystemExit(main())
