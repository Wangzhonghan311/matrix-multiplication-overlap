"""Offline verification from an unpacked release with dependencies installed."""
from pathlib import Path
import subprocess,sys,os,json
if not __debug__: raise SystemExit("Run without -O")
root=Path(__file__).resolve().parent
env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",VECLIB_MAXIMUM_THREADS="1")
for name in ("check","blocks","joint","interval","dual"):
    result=subprocess.check_output([sys.executable,"-B",str(root/"checks"/(name+".py"))],env=env,text=True)
    if name in ("blocks","joint","interval"):
        assert json.loads(result)==json.loads((root/"checks"/(name+".json")).read_text())
    print(name, result.strip() if name in ("check","dual") else "PASS")
