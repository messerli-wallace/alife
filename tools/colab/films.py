"""films.py LIST OUTDIR [PAR]: render long films on one GPU (e.g. a Colab A100).
LIST lines: name|neural --arg v ...   ('OUT/' in the args is replaced with OUTDIR/).
Skips films whose mp4 already exists in OUTDIR, so it can be re-run after a disconnect."""
import concurrent.futures as cf, os, pathlib, subprocess, sys

EXE = os.environ.get("ALIFE_EXE", "target/release/alife")
out = pathlib.Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
par = int(sys.argv[3]) if len(sys.argv) > 3 else 3


def film(line):
    name, args = line.split("|", 1)
    mp4 = out / f"{name}.mp4"
    if mp4.exists() and mp4.stat().st_size > 0:
        return f"{name}: exists"
    tmp = pathlib.Path("/tmp") / f"{name}.mp4"  # write locally, copy when done (Drive dislikes streaming writes)
    argv = args.replace("OUT/", f"{tmp.parent}/").split()
    with open(out / f"{name}.log", "w") as f:
        r = subprocess.run([EXE] + argv, stdout=f, stderr=subprocess.STDOUT)
    if tmp.exists():
        subprocess.run(["cp", str(tmp), str(mp4)])
    return f"{name}: {'ok' if mp4.exists() else 'FAILED rc %d' % r.returncode}"


lines = [l.strip() for l in open(sys.argv[1]) if l.strip() and not l.startswith("#")]
with cf.ThreadPoolExecutor(par) as ex:
    for r in ex.map(film, lines):
        print(r, flush=True)
