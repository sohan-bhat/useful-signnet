import argparse
import os
import time
import traceback

from useful import common as C
from useful import collect
from useful.train import KEEP_W, run, run_name


def read_jobs(path):
    jobs = []
    for line in open(path):
        p = line.split("#")[0].split()
        if not p:
            continue
        if p[0] == "base":
            jobs.append(("base", int(p[1]), None))
        elif p[0] == "useful":
            sep = int(p[2])
            assert 1 <= sep <= KEEP_W, sep
            jobs.append(("useful", int(p[1]), sep))
        else:
            raise ValueError(line)
    return jobs


def _alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _lock(d):
    d.mkdir(parents=True, exist_ok=True)
    lk = d / "lock"
    if lk.exists():
        try:
            if _alive(int(lk.read_text())):
                return False
        except ValueError:
            pass
        lk.unlink()
    try:
        fd = os.open(lk, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    return True


def _ready(job):
    method, seed, sep = job
    if method == "base":
        return True
    return (C.RUNS / run_name("base", seed) / f"w{sep:02d}.npz").exists()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", default=str(C.ROOT / "jobs.txt"))
    a = ap.parse_args()
    C.RUNS.mkdir(exist_ok=True)
    stop = C.RUNS / "STOP"
    logf = open(C.RUNS / "runner.log", "a", buffering=1)

    def log(msg):
        logf.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {os.getpid()} {msg}\n")

    def refresh():
        try:
            collect.main()
        except Exception:
            log("collect failed " + traceback.format_exc().replace("\n", " | "))

    log(f"start threads {os.environ.get('OPENBLAS_NUM_THREADS')}")
    data = C.load_data()
    while not stop.exists():
        todo = [j for j in read_jobs(a.jobs) if not (C.RUNS / run_name(*j) / "done.json").exists()]
        if not todo:
            break
        job = None
        for j in todo:
            if _ready(j) and _lock(C.RUNS / run_name(*j)):
                job = j
                break
        if job is None:
            time.sleep(60)
            continue
        d = C.RUNS / run_name(*job)
        try:
            log(f"{run_name(*job)} {run(*job, data, stop_file=stop, log=log, on_epoch=refresh)}")
        except Exception:
            log(f"{run_name(*job)} failed " + traceback.format_exc().replace("\n", " | "))
            (d / "failed").write_text(traceback.format_exc())
            raise
        finally:
            (d / "lock").unlink(missing_ok=True)
        refresh()
    log("exit")


if __name__ == "__main__":
    main()
