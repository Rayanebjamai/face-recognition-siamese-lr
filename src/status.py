"""Makes every notebook cell show whether it is running.

watch() adds to each cell: a start line, a status line that refreshes every
5 seconds (clock + GPU use) and a finish line.
"""
import subprocess
import threading
import time

_state = {"on": False}


def say(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _clock(s):
    return f"{int(s // 60)}m {int(s % 60):02d}s"


def _gpu():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=4).stdout.strip().split("\n")
        return "  |  ".join(f"GPU {i}: {x.split(',')[0].strip()}% busy, {int(x.split(',')[1]) / 1024:.1f} GB"
                            for i, x in enumerate(out) if "," in x)
    except Exception:
        return "no GPU"


def _refresh(handle, start, stop):
    while not stop.wait(5):
        handle.update({"text/plain": f"RUNNING for {_clock(time.time() - start)}  |  {_gpu()}"}, raw=True)


def _before(info=None):
    from IPython.display import display
    start, stop = time.time(), threading.Event()
    say("cell started")
    handle = display({"text/plain": "RUNNING ..."}, raw=True, display_id=True)
    threading.Thread(target=_refresh, args=(handle, start, stop), daemon=True).start()
    _state.update(start=start, stop=stop, handle=handle)


def _after(result=None):
    if "stop" not in _state:
        return
    _state.pop("stop").set()
    failed = result is not None and (result.error_before_exec or result.error_in_exec)
    took = _clock(time.time() - _state["start"])
    text = f"FAILED after {took}: see the red error below" if failed else f"FINISHED in {took}"
    _state["handle"].update({"text/plain": text}, raw=True)
    say(text)


def watch():
    from IPython import get_ipython
    ip = get_ipython()
    if ip is None or _state["on"]:
        return
    _state["on"] = True
    ip.events.register("pre_run_cell", _before)
    ip.events.register("post_run_cell", _after)
