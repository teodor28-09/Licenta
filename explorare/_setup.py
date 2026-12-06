"""
Setup comun pentru scripturile de explorare.

Problema pe care o rezolva: config.py din CARMA citeste variabilele de mediu
in momentul in care e importat. Deci trebuie sa setam calea spre dataset si
profilul 'trainval' INAINTE de orice `import config` / `import processing`.
Toate scripturile din folder fac `from _setup import ...` ca prima linie.
"""
import argparse
import contextlib
import io
import os
import sys
from pathlib import Path

EXPLORE_DIR = Path(__file__).resolve().parent
CARMA_DIR = EXPLORE_DIR.parent                      # D:\Licenta\CARMA_setup
DEFAULT_DATA_ROOT = CARMA_DIR / "data" / "nuscenes" / "v1.0-mini"
OUT_DIR = EXPLORE_DIR / "output"

RADAR_NAMES = ["RADAR_FRONT", "RADAR_FRONT_LEFT", "RADAR_FRONT_RIGHT",
               "RADAR_BACK_LEFT", "RADAR_BACK_RIGHT"]
RADAR_FEATURES = ["x", "y", "z", "rcs", "vx", "vy", "dist_n", "speed_n",
                  "time_n", "vx_n", "vy_n", "rcs_n", "h_n"]


def base_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT),
                   help="folderul care contine v1.0-mini/, samples/, sweeps/, maps/")
    p.add_argument("--version", default="v1.0-mini")
    p.add_argument("--split", default="val", choices=["train", "val"])
    p.add_argument("--index", type=int, default=10,
                   help="al catelea sample din split (0 = primul)")
    return p


def init(args, quiet: bool = True):
    """Seteaza mediul exact ca run_train_module.py (profilul 'trainval'),
    dar cu dataset-ul ales. Intoarce obiectul cfg din config.py."""
    os.environ["CARMA_TRAINVAL_ROOT"] = str(args.data_root)
    os.environ["CARMA_TRAINVAL_VERSION"] = str(args.version)
    if str(CARMA_DIR) not in sys.path:
        sys.path.insert(0, str(CARMA_DIR))

    import run_train_module as rtm
    sink = io.StringIO() if quiet else sys.stdout
    with contextlib.redirect_stdout(sink):
        rtm.apply_profile("trainval")

    from config import cfg
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[setup] dataset: {cfg.data.data_root} ({cfg.data.version})")
    print(f"[setup] imagini {cfg.data.img_size}, BEV {cfg.data.bev_h}x{cfg.data.bev_w}, "
          f"radar max {cfg.data.max_radar_points} pct, sweeps {cfg.data.num_radar_sweeps}")
    return cfg


def load_dataset(split: str):
    """NuScenesDataset-ul ORIGINAL din processing.py."""
    from processing import NuScenesDataset
    ds = NuScenesDataset(split)
    print(f"[setup] split '{split}': {len(ds)} sample-uri valide")
    return ds


def check_index(ds, index: int) -> int:
    if not 0 <= index < len(ds):
        raise SystemExit(f"--index {index} invalid: split-ul are {len(ds)} sample-uri (0..{len(ds) - 1})")
    return index


def sample_title(ds, index: int) -> str:
    s = ds.samples[index]
    scene = ds.nusc.get("scene", s["scene_token"])
    return f"{scene['name']} | sample {index} | token {s['token'][:8]}"
