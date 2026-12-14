"""Rerun the whole model v2 pipeline (after data prep and calibration) in one command.

    python run_all.py              run every step not yet done (resumable; log in logs/run_all.log)
    python run_all.py --redo STEP  rerun one step and everything after it

Steps: the 32 fitted parameter sets x 2 neighborhoods (run2.py: main scenarios, extra
anonymous shares, anonymity floor), merge, floor sweep, gamma what-ifs, robustness,
paper analyses, convergence checks, learning bots, page data. Calibration (posterior.json)
is not rerun: it fits the ban, which does not use the stores' belief draws.

Worker processes: ABM_WORKERS (default: number of CPUs). With Numba installed the belief
calculations are compiled; the full run takes a few hours on a laptop.
"""
import os, subprocess, sys, time, datetime

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL, LOGS = os.path.join(ROOT, "model"), os.path.join(ROOT, "logs")
os.makedirs(LOGS, exist_ok=True)
LOG = os.path.join(LOGS, "run_all.log")
SITES = ["east_harlem", "hunts_point"]
W = int(os.environ.get("ABM_WORKERS", os.cpu_count() or 4))


def log(msg):
    line = f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def py(args, cwd=MODEL, **extra):
    env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1", ABM_THREADS="1", ABM_WORKERS=str(W))
    env.update({k: str(v) for k, v in extra.items()})
    log(f"  $ python {' '.join(args)}" + (f"   ({', '.join(f'{k}={v}' for k, v in extra.items())})" if extra else ""))
    t = time.time()
    with open(LOG, "a", encoding="utf-8") as f:
        r = subprocess.run([sys.executable] + args, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise RuntimeError(f"python {' '.join(args)} failed (exit {r.returncode}); see {LOG}")
    log(f"    done in {(time.time() - t) / 60:.1f} min")


STEPS = [
    ("run2_main", lambda: [py(["run2.py", s, "0", "32"]) for s in SITES]),
    ("run2_anon", lambda: [py(["run2.py", s, "0", "32"], ANON="0.0,0.2,0.6", TAG="x") for s in SITES]),
    ("run2_floor", lambda: [py(["run2.py", s, "0", "32"], POLS="floor", ANON="0.1,0.4", TAG="fl") for s in SITES]),
    ("merge", lambda: [py(["run2.py", "merge"]), py(["versions.py"])]),
    ("sweep_floor", lambda: py(["sweep_floor.py"])),
    ("whatif", lambda: py(["whatif.py"])),
    ("robust", lambda: [py(["robust2.py", "prcc"]), py(["robust2.py", "checks", "0", "9"]), py(["robust2.py", "merge"])]),
    ("paper_analysis", lambda: [py(["analysis_paper.py", "macro"]), py(["analysis_paper.py", "other"])]),
    ("convergence", lambda: py(["convergence.py"])),
    ("bots", lambda: py(["bots.py", "1000"], ABM_BOT_WORKERS=W)),
    ("page", lambda: [py(["make_page_data.py"]), py(["build_page.py"], cwd=ROOT)]),
]


def main():
    args = sys.argv[1:]
    names = [n for n, _ in STEPS]
    if "--redo" in args:
        for n in names[names.index(args[args.index("--redo") + 1]):]:
            m = os.path.join(LOGS, f"step_{n}.done")
            if os.path.exists(m):
                os.remove(m)
    log(f"==== run_all.py, {W} workers, python {sys.version.split()[0]}")
    t0 = time.time()
    for name, fn in STEPS:
        mark = os.path.join(LOGS, f"step_{name}.done")
        if os.path.exists(mark):
            log(f"-- {name}: already done, skipping")
            continue
        log(f"-- {name}")
        fn()
        open(mark, "w").write(datetime.datetime.now().isoformat())
    log(f"==== done in {(time.time() - t0) / 3600:.2f} h")


if __name__ == "__main__":
    main()
