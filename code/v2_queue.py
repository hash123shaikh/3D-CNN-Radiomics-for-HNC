"""
Protocol v2: runs every C1-C3 training run one at a time on the shared GPU, giving way to all other GPU jobs.
- A run starts only after no other compute process has been on the GPU for --quiet seconds.
- If another compute process appears during a run, only this queue's own run is stopped; it is repeated later from scratch.
- Never signals a process it did not start. Finished runs (work/preds) are skipped, so the queue can be restarted at any time.
- A run that fails 3 times by itself is skipped and reported at the end.
Start detached:  setsid nohup nice -n 10 python v2_queue.py >> ../work/v2_queue.log 2>&1 < /dev/null &
Stop cleanly:    touch ../work/v2/STOP      (delete that file before starting again)
"""
import argparse, fcntl, os, subprocess, sys, time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent; W = HERE.parent / 'work'; STOP = W / 'v2' / 'STOP'
VARIANT = {'mt': 'v2mt', 'res': 'v2res', 'ctfm': 'v2ctfm'}
TASKS = ['DM', 'LR', 'OS']


def jobs():
    for m in VARIANT:
        for s in (1, 2, 3):
            for t in TASKS:
                for k in range(1, 6): yield m, t, 'cv', k, s
    for m in VARIANT:                                   # leave-one-centre-out, seed 1, for information only
        for t in TASKS:
            for k in range(1, 5): yield m, t, 'loco', k, 1


def out(j):
    m, t, d, k, s = j
    return W / 'preds' / f'{VARIANT[m]}__{t}__{d}{k}__s{s}__bce__last.csv'


def others(own=None):
    """PIDs of compute processes on the GPU other than our own run. A failed query counts as busy."""
    r = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], capture_output=True, text=True)
    if r.returncode: return {-1}
    return {int(x) for x in r.stdout.split()} - {own}


def log(*a): print(time.strftime('%F %T'), *a, flush=True)


def wait_quiet(quiet):
    t0, told = time.time(), False
    while time.time() - t0 < quiet:
        if STOP.exists(): return False
        o = others()
        if o:
            if not told: log('waiting: GPU in use by PID', *sorted(o)); told = True
            t0 = time.time()
        time.sleep(10)
    return True


def run(j):
    """Returns 'ok', 'yield', 'stop' or 'fail'."""
    m, t, d, k, s = j
    env = dict(os.environ, PYTHONNOUSERSITE='1', OMP_NUM_THREADS='4', PYTHONWARNINGS='ignore')
    p = subprocess.Popen([sys.executable, 'v2_train.py', '--method', m, '--task', t, '--design', d, '--fold', str(k), '--seed', str(s)],
                         cwd=HERE, env=env)
    why = None
    while p.poll() is None:
        time.sleep(2)
        why = 'stop' if STOP.exists() else 'yield' if others(p.pid) else None
        if why and p.poll() is None:
            p.terminate()
            try: p.wait(20)
            except subprocess.TimeoutExpired: p.kill(); p.wait()
            break
    if p.returncode == 0 and out(j).exists(): return 'ok'
    out(j).unlink(missing_ok=True)                      # a partly written file of this interrupted run
    return why or 'fail'


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--quiet', type=int, default=300); a = ap.parse_args()
    lock = open(W / 'v2' / 'queue.lock', 'w')
    try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError: sys.exit('another v2_queue.py is already running')
    todo = [j for j in jobs() if not out(j).exists()]; fails = Counter(); need_quiet = True
    log(f'queue started, PID {os.getpid()}, {len(todo)} runs to do')
    while todo:
        if (need_quiet or others()) and not wait_quiet(a.quiet): break
        if STOP.exists(): break
        j = todo[0]; t0 = time.time(); r = run(j); need_quiet = r != 'ok'
        log(r, out(j).stem, f'{time.time() - t0:.0f}s,', len(todo) - (r == 'ok'), 'left')
        if r == 'ok': todo.pop(0)
        elif r == 'fail':
            fails[j] += 1; todo.pop(0)
            if fails[j] < 3: todo.append(j)
    bad = [out(j).stem for j, n in fails.items() if n >= 3]
    log('STOPPED on request' if todo else 'ALL DONE', '; failed 3 times:' if bad else '', *bad)
