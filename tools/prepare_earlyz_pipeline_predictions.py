#!/usr/bin/env python3
"""Prepare exact fragment-key predictions, not a new demand trace or PSO alias.

Only capture records whose *effective* pixel sample-shading bit was already
zero are eligible. Replay verifies the capture checksum, static state,
resource layout, full emitted source fingerprint and original native key.
The candidate retains the same specialization base. Its compiler input must
already exist byte-for-byte in the safe native library cache. No game
addresses are read, no shaders or pipelines are substituted at runtime.
Run with the game closed, using local trusted capture and cache files.
"""
import argparse
import concurrent.futures
import hashlib
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("exe", type=Path)
    p.add_argument("capture_run", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    if not 1 <= a.jobs <= 8:
        p.error("jobs must be 1..8")
    for line in subprocess.check_output(["/bin/ps", "-axo", "command="], text=True).splitlines():
        fields = line.strip().split(None, 1)
        if fields and Path(fields[0]).name.startswith("kyty_emulator"):
            p.error("emulator is running")
    exe = a.exe.resolve(strict=True)
    run = a.capture_run.resolve(strict=True)
    cache = a.cache.resolve(strict=True)
    osbuild = subprocess.check_output(["sysctl", "-n", "kern.osversion"], text=True).strip()
    refs = cache / "native-functions-v2" / osbuild
    env = {k: v for k, v in os.environ.items() if not k.startswith("KYTY_")}
    flags = dict(l.split("=", 1) for l in (run / "effective-flags.txt").read_text().splitlines() if l.startswith("KYTY_"))
    if flags.get("KYTY_METAL_EARLY_Z_SINGLE_SAMPLE") != "1" or flags.get("KYTY_MSL_EARLY_Z") not in ("all", "large") or flags.get("KYTY_MSL_EARLY_Z_PURE_IR") == "1":
        p.error("need an original singleton-only capture run")
    denied = {"KYTY_MSL_OVERRIDE_FILE", "KYTY_MSL_SKIP_HASH", "KYTY_MSL_SKIP_STAGE", "KYTY_MSL_CS_RED", "KYTY_MSL_PS_RED", "KYTY_PS_PROBE", "KYTY_DEBUG_PS"}
    if denied.intersection(flags) or flags.get("KYTY_MSL_MATH", "safe") != "safe":
        p.error("diagnostic or non-safe source is ineligible")
    env.update({k:v for k,v in flags.items() if k.startswith("KYTY_MSL_") and k!="KYTY_MSL_FAILURE_CAPTURE_DIR"})
    admitted = set(re.findall(r"\[SingleSampleEarlyZ\] guest=([0-9a-f]{16})", (run/"run.log").read_text(errors="replace")))
    inputs = {}
    for path in sorted((run/"variants").glob("*.variant")):
        data = path.read_bytes()
        if len(data) < 100 or len(data)%4:
            continue
        h = struct.unpack_from("<25I", data)
        if h[:3] != (0x5659544b,1,2) or h[20] < 40 or h[20] > 1024 or h[23]<1024:
            continue
        s = struct.unpack_from("<%dI"%h[20],data,100)
        guest=f"{h[4]:08x}{h[3]:08x}"
        if guest not in admitted or not s[17] or s[18] or s[14] or s[15] or s[16] or s[19]:
            continue
        old=f"{h[8]:08x}{h[7]:08x}"
        inputs.setdefault(old,path)
    print("effective-state unique original variants",len(inputs),flush=True)
    def read_ref(native):
        f=refs/(native+".ref")
        parts=f.read_text().strip().split("/")
        if len(parts)!=3 or parts[0] not in ("native-metal3-safe-v1","native-metal32-safe-v1") or any(not re.fullmatch("[0-9a-f]{64}",x) for x in parts[1:]):
            raise ValueError("invalid ref")
        return parts
    def replay(item):
        old,src=item
        with tempfile.TemporaryDirectory(prefix="earlyz-pred-") as tmp:
            out=Path(tmp)/"original.metal";new=Path(tmp)/"candidate.metal"
            r=subprocess.run([str(exe),"--native-variant-replay",str(src),str(out)],env=env,capture_output=True,timeout=90)
            if r.returncode:return old,None,"original replay failed"
            original=out.read_bytes()
            orig_digest=hashlib.sha256(original).hexdigest()
            profile,digest,input_digest=read_ref(old)
            if digest!=orig_digest or input_digest!=orig_digest or (cache/profile/osbuild/(digest+".metal")).read_bytes()!=original:
                return old,None,"original cache ref mismatch"
            r=subprocess.run([str(exe),"--native-variant-earlyz",str(src),str(new)],env=env,capture_output=True,timeout=90)
            if r.returncode:return old,None,"candidate replay failed"
            m=re.search(rb"\[EarlyZCandidate\] enabled=1 bytes=\d+/\d+ native=([0-9a-f]{16})",r.stdout)
            if not m:return old,None,"ineligible"
            native=m[1].decode();data=new.read_bytes();digest=hashlib.sha256(data).hexdigest()
            if native==old or b"[[early_fragment_tests]]" not in data:
                return old,None,"candidate identity invalid"
            path=cache/profile/osbuild/(digest+".metal")
            if not path.with_suffix(".metallib").is_file() or not path.is_file() or path.read_bytes()!=data:
                return old,None,"exact candidate library missing"
            expected=profile+"/"+digest+"/"+digest
            f=refs/(native+".ref")
            if f.exists() and f.read_text().strip()!=expected:
                return old,None,"candidate ref conflict"
            return old,(native,expected),"ok"
    pairs={};pending={};counts={}
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.jobs) as pool:
        for old,result,reason in pool.map(replay,inputs.items()):
            counts[reason]=counts.get(reason,0)+1
            if result:
                native,ref=result
                if native in pending and pending[native]!=ref:
                    raise RuntimeError("candidate hash collision")
                pairs[old]=native;pending[native]=ref
    print(counts,flush=True)
    # No conflicting or approximate identity may be published.
    if any(k not in ("ok","ineligible","exact candidate library missing") for k in counts):
        raise SystemExit("unexpected replay/ref failure; no publication")
    if not pairs:raise SystemExit("no eligible candidates")
    new_count=0
    for native,ref in pending.items():
        f=refs/(native+".ref")
        if not f.exists():
            # Exclusive create; never overwrite a runtime-recorded ref.
            with f.open("x") as out:out.write(ref)
            new_count+=1
        elif f.read_text().strip()!=ref:
            raise RuntimeError("ref changed while preparing")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    tmp=a.output.with_suffix(".tmp")
    tmp.write_text("KYEZ1\n"+"".join(f"{k} {v}\n" for k,v in sorted(pairs.items())))
    os.replace(tmp,a.output)
    print("validated pairs",len(pairs),"new exact source refs",new_count,"prediction file",a.output,flush=True)
if __name__=="__main__":main()
