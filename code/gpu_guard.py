"""Pause this project's training process while the GPU is hot, resume when cooler. Results are unaffected. Usage: gpu_guard.py [hot] [cool] [max seconds]"""
import subprocess, sys, time, psutil
hot, cool, lim = (int(a) for a in (sys.argv[1:] + ['90', '82', '36000'][len(sys.argv) - 1:])); t0 = last = rep = time.time(); held = []; paused = 0; top = 0
def temp():                                                             # an unreadable temperature counts as hot, so training pauses until it can be read again
    try: return int(subprocess.run(['nvidia-smi', '--query-gpu=temperature.gpu', '--format=csv,noheader'], capture_output=True, text=True, timeout=20).stdout.strip())
    except (subprocess.TimeoutExpired, ValueError, OSError) as e: print(time.strftime('%H:%M:%S'), 'temperature not readable:', type(e).__name__, flush=True); return 999
def mine():
    r = []
    for p in psutil.process_iter(['name', 'cmdline']):
        if p.info['name'] == 'python.exe' and any(s in (p.info['cmdline'] or []) for s in ('run_cv.py', 'study_c.py', 'ablate.py', 'explain.py')) and any('2026-SHARAF-Oral Cancer/objective1' in c for c in p.info['cmdline']): r.append(p)
    return r
def resume():
    for p in held:
        try: p.resume()
        except psutil.NoSuchProcess: pass
    held.clear()
try:
    while time.time() - t0 < lim:
        ps = mine(); last = time.time() if ps else last
        if time.time() - last > 180: print('no training process for 3 min, stopping'); break
        t = temp(); top = max(top, t if t < 999 else 0)
        if t >= hot and not held: held = ps[:]; [p.suspend() for p in held]; s = time.time()
        elif held and t <= cool: paused += time.time() - s; resume()
        if time.time() - rep > 60: print(time.strftime('%H:%M:%S'), 'temp', t, 'max since last', top, 'paused total', round(paused), 's of', round(time.time() - t0), flush=True); rep = time.time(); top = 0
        time.sleep(1)
finally: resume()
