"""
Pornește / urmărește / oprește antrenări CARMA din notebook-ul Jupyter de pe HPC, în fundal.

Folosire (într-o celulă):
    import sys; sys.path.insert(0, "/home/stefan-daniel.achirei/licenta_teodor/Licenta")
    from hpc.launch_train import start, status, stop, kill, runs, evaluate

    start("smoke1", profile="teacher_clr", gpus="0", overrides={"EPOCHS": 106, "TRAIN_MAX_SAMPLES": 200})
    status("smoke1")            # ultimele rânduri din log + dacă rulează + GPU-uri
    stop("smoke1")              # oprire curată: salvează checkpoint-ul și se oprește
    evaluate("carma_val1000", gpu="2", max_samples=1000)   # CARMA pe 1000 de sample-uri val (fundal)
    kill("smoke1")              # doar în caz de blocaj: omoară procesul

Ce face start():
  - mediu curat: fără PYTHONPATH-ul kernelului, MPLBACKEND=Agg, HOME corect, venv-ul proiectului;
  - CARMA_STAGE=<profile> și CARMA_OVERRIDES din dicționarul `overrides` (se aplică DUPĂ profil);
  - 1 GPU -> python run_train_module.py; mai multe -> torchrun --standalone (DDP);
  - tot ce afișează antrenarea ajunge în training_logs/<nume>/console.out.
Procesul trăiește cât trăiește jobul SLURM al kernelului (nu închide / nu reporni kernelul).
"""
import os
import pwd
import signal
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BASE = REPO.parent                                   # ~/licenta_teodor
VENV = BASE / "venv"
DATA_ROOT = BASE / "data" / "nuscenes"
LOG_ROOT = REPO / "training_logs"

_PROCS = {}                                          # nume -> Popen (ca să nu rămână procese zombi)


def _run_dir(name):
    return LOG_ROOT / name


def _pid(name):
    f = _run_dir(name) / "pid.txt"
    return int(f.read_text().strip()) if f.is_file() else None


def _alive(name):
    p = _PROCS.get(name)
    if p is not None:
        return p.poll() is None
    pid = _pid(name)
    if pid is None:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def start(name, profile="teacher_clr", gpus="0", overrides=None,
          data_root=None, version="v1.0-trainval"):
    """Pornește antrenarea `name` în fundal. gpus: "0", "0,1", "2,3" ..."""
    if _alive(name):
        print(f"'{name}' rulează deja (PID {_pid(name)}). Folosește alt nume sau stop('{name}').")
        return None
    run_dir = _run_dir(name)
    run_dir.mkdir(parents=True, exist_ok=True)
    gpu_list = [g.strip() for g in str(gpus).split(",") if g.strip()]
    overrides = {str(k): str(v) for k, v in (overrides or {}).items()}
    bad = [k for k, v in overrides.items() if ";" in v]
    if bad:
        raise ValueError(f"valorile nu pot conține ';' (separatorul CARMA_OVERRIDES): {bad}")

    env = _base_env(gpu_list, data_root, version)
    env.update({
        "CARMA_STAGE": profile,
        "CARMA_OVERRIDES": ";".join(f"{k}={v}" for k, v in overrides.items()),
        "CARMA_LOG_DIR": str(run_dir),
        "CARMA_STOP_FILE": str(run_dir / "STOP_TRAINING.txt"),
        "CARMA_STOP_VALIDATE_FILE": str(run_dir / "STOP_TRAINING_VALIDATE.txt"),
    })
    if len(gpu_list) <= 1:
        cmd = [str(VENV / "bin" / "python"), "run_train_module.py"]
    else:
        cmd = [str(VENV / "bin" / "torchrun"), "--standalone", f"--nproc_per_node={len(gpu_list)}",
               "run_train_module.py"]
    header = f"profile={profile} | GPU={gpus} | CARMA_OVERRIDES={env['CARMA_OVERRIDES']}"
    return _launch(name, cmd, env, header)


def evaluate(name, gpu="2", checkpoint=None, profile="trainval", max_samples=1000,
             subset_mode="random", seed=42, viz=False, data_root=None, version="v1.0-trainval"):
    """Rulează validate.py în fundal pe un singur GPU.

    profile="trainval" = CARMA original; profile="teacher_clr" = profesorul (checkpoint-ul lui).
    max_samples + subset_mode="random" + seed=42 = exact sample-urile de validare de la antrenare
    (când antrenarea folosește același VAL_MAX_SAMPLES). max_samples=0 = tot val-ul (6019).
    Rezultatele: training_logs/<nume>/<nume>_summary.txt, _stats.json, _per_class.csv.
    """
    if _alive(name):
        print(f"'{name}' rulează deja (PID {_pid(name)}).")
        return None
    run_dir = _run_dir(name)
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt = checkpoint or str(REPO / "checkpoints" / "CARMA_map0.4922.pth")
    env = _base_env([str(gpu)], data_root, version)
    cmd = [str(VENV / "bin" / "python"), "validate.py", "--checkpoint", str(ckpt), "--profile", profile,
           "--max-samples", str(max_samples), "--subset-mode", subset_mode, "--seed", str(seed),
           "--data-root", env["CARMA_TRAINVAL_ROOT"], "--version", version,
           "--out", str(run_dir), "--name", name]
    if not viz:
        cmd.append("--no-viz")
    return _launch(name, cmd, env, f"EVALUARE | profile={profile} | GPU={gpu} | checkpoint={ckpt}")


def _base_env(gpu_list, data_root, version):
    home = pwd.getpwuid(os.getuid()).pw_dir
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)                       # altfel se amestecă pachetele kernelului Jupyter
    env.update({
        "HOME": home,
        "MPLBACKEND": "Agg",
        "PYTHONUNBUFFERED": "1",
        "VIRTUAL_ENV": str(VENV),
        "PATH": f"{VENV / 'bin'}:{env.get('PATH', '')}",
        "CUDA_VISIBLE_DEVICES": ",".join(gpu_list),
        "CARMA_TRAINVAL_ROOT": str(data_root or DATA_ROOT),
        "CARMA_TRAINVAL_VERSION": version,
    })
    return env


def _launch(name, cmd, env, header):
    run_dir = _run_dir(name)
    out = open(run_dir / "console.out", "a", buffering=1)
    out.write(f"\n===== START {time.strftime('%Y-%m-%d %H:%M:%S')} | {header}\n===== {' '.join(cmd)}\n")
    p = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=out, stderr=subprocess.STDOUT,
                         start_new_session=True)
    _PROCS[name] = p
    (run_dir / "pid.txt").write_text(str(p.pid))
    print(f"'{name}' pornit: PID {p.pid} | {header}")
    print(f"log: {run_dir / 'console.out'}")
    return p.pid


def status(name, lines=15):
    """Ultimele rânduri din log, dacă procesul mai rulează și ocuparea GPU-urilor."""
    log = _run_dir(name) / "console.out"
    alive = _alive(name)
    p = _PROCS.get(name)
    code = p.poll() if p is not None else None
    state = "RULEAZĂ" if alive else (f"oprit (cod {code})" if code is not None else "oprit")
    print(f"[{name}] {state} | PID {_pid(name)}")
    if log.is_file():
        tail = log.read_text(errors="replace").splitlines()[-lines:]
        print("\n".join(tail))
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=20)
        print("GPU (index, utilizare, memorie):\n" + q.stdout.strip())
    except Exception:
        pass


def stop(name, validate=False):
    """Oprire curată: antrenarea salvează checkpoint-ul la pasul următor și se oprește.
    validate=True: face și o validare înainte de oprire."""
    fname = "STOP_TRAINING_VALIDATE.txt" if validate else "STOP_TRAINING.txt"
    (_run_dir(name) / fname).write_text("stop\n")
    print(f"Cerere de oprire trimisă pentru '{name}'. Urmărește cu status('{name}').")


def kill(name):
    """Doar dacă stop() nu merge (proces blocat): omoară tot grupul de procese, fără salvare."""
    pid = _pid(name)
    if pid is None or not _alive(name):
        print(f"'{name}' nu rulează.")
        return
    os.killpg(pid, signal.SIGTERM)
    print(f"SIGTERM trimis grupului {pid}. Verifică cu status('{name}').")


def runs():
    """Lista rulărilor din training_logs și starea lor."""
    if not LOG_ROOT.is_dir():
        print("nicio rulare încă")
        return
    for d in sorted(LOG_ROOT.iterdir()):
        if (d / "pid.txt").is_file():
            print(f"{d.name:20s} {'RULEAZĂ' if _alive(d.name) else 'oprit'}")
