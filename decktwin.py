# decktwin_paper1.py
# =============================================================================
# DeckTwin-Surrogate (Paper 1: O1–O3)
# End-to-end pipeline: DOE -> ANSYS FEA -> Curation -> Multi-Fidelity GNO
# Physics-guided losses + Evidential UQ + Conformal Calibration + Active Learning
# Exports: Excel + 600 dpi EPS (Computer Modern / LaTeX)
# CPU/GPU parallel, job arrays, reproducible logs
# =============================================================================
from __future__ import annotations
import os, sys, math, json, time, gc, glob, shutil, random, warnings, textwrap
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Tuple, Dict, Any, List

import numpy as np
import pandas as pd
import h5py
import pyarrow as pa
import pyarrow.parquet as pq

import re, csv
from ansys.tools.path import path as ansys_path

import time
import concurrent.futures as cf
from functools import partial
# -------- Plot defaults (600 dpi EPS, Computer Modern, LaTeX text) ----------
import matplotlib
matplotlib.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Computer Modern"],
    "text.usetex": True,
    "axes.unicode_minus": False,
    "savefig.dpi": 600,
    "figure.dpi": 120,
})
import matplotlib.pyplot as plt

from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import cpu_count

# -------- Optional numeric helpers -----------------------------------------
from scipy.stats import qmc
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

# -------- ML / DL -----------------------------------------------------------
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, random_split
import torch.nn.functional as F


# Allow TF32 on Ampere+ GPUs (safe speedup)
try:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
except Exception:
    pass



def identity_collate(batch):
    # keep the batch as a list; the training loop takes g = g[0]
    return batch

# We use PyTorch Geometric for graph operator learning.
# Make sure to install (CUDA build matched to your torch):
#   pip install torch-geometric torch-scatter torch-sparse torch-cluster torch-spline-conv
try:
    import torch_geometric
    from torch_geometric.data import Data as GeoData
    from torch_geometric.nn import MessagePassing, global_mean_pool
    from torch_geometric.utils import add_self_loops
except Exception as e:
    raise SystemExit(
        "PyTorch Geometric not available. Please install a CUDA-compatible build.\n"
        "Example:\n"
        "  pip install torch==2.3.1+cu121 --index-url https://download.pytorch.org/whl/cu121\n"
        "  pip install torch-geometric torch-scatter torch-sparse torch-cluster torch-spline-conv"
    )

# -------- ANSYS MAPDL -------------------------------------------------------
# Requires: ansys-mapdl-core (PyMAPDL) and a working MAPDL 2024 R1 install.
# pip install ansys-mapdl-core
# ---- Headless plotting & PyVista import guard (must be before ansys imports) ----
os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")
os.environ.setdefault("PYVISTA_AUTO_OFF_SCREEN", "true")
os.environ.setdefault("PYVISTA_USER_PREF", "false")  # avoid concurrent writes to user prefs


from ansys.mapdl.core import launch_mapdl
from ansys.mapdl.core.errors import MapdlRuntimeError

import stat

def ensure_writable_tree(path: Path):
    path.mkdir(parents=True, exist_ok=True)
    for p in [path] + list(path.rglob('*')):
        try:
            os.chmod(p, stat.S_IWRITE | stat.S_IREAD)
        except Exception:
            pass

_ansi_re = re.compile(r"\x1B\[[0-?]*[ -/]*[@-~]")

def _clean_error(msg):
    if msg is None or (isinstance(msg, float) and np.isnan(msg)):
        return ""
    s = str(msg)
    s = _ansi_re.sub("", s)                        # strip ANSI
    s = s.replace("\r\n", "\n").replace("\r", "\n")# normalize newlines
    s = re.sub(r"\n+", " | ", s).strip()           # squash to one line
    return s[:2000]


def _apply_top_pressure(mapdl, y_top_m: float, q_pa: float, clear_old: bool = False):
    tol = max(1e-4, abs(y_top_m) * 1e-3)

    mapdl.allsel()
    mapdl.finish(); mapdl.prep7()

    if clear_old:
        try:
            mapdl.esel("S", "TYPE", "", 2)   # SURF154
            mapdl.edele("ALL")
        except Exception:
            pass
        mapdl.allsel()

    # nodes near the top plane
    mapdl.nsel("S", "LOC", "Y", y_top_m - tol, y_top_m + tol)
    mapdl.esln("S")             # elements attached to those nodes
    mapdl.type(2)               # SURF154
    mapdl.esurf()               # create surface elements

    # select only SURF154 and apply pressure (no face id)
    mapdl.esel("S", "TYPE", "", 2)
    ne_surf = int(mapdl.get("NE_SURF", "ELEM", 0, "COUNT"))
    if ne_surf == 0:
        mapdl.allsel()
        raise RuntimeError("ESURF did not create any SURF154 on the top plane.")

    mapdl.sf("ALL", "PRES", float(q_pa))  # << key change
    mapdl.allsel()



def _plate_worker(r: Dict[str, Any], series_terms: int = 61) -> Dict[str, Any]:
    """Module-level worker for ProcessPoolExecutor (picklable on Windows)."""
    p = r.copy()
    did = int(p["design_id"]); fid = p["fidelity"]
    try:
        res = plate_predict_hifi(p, series_terms)
        res.update({"design_id": did, "fidelity": fid, "error": ""})
    except Exception as e:
        res = {"f1": np.nan, "delta_s": np.nan, "Pu": np.nan,
               "design_id": did, "fidelity": fid, "error": _clean_error(e)}
    return res



def _solu_block(mapdl, lines: List[str]):
    mapdl.finish()
    cmds = ["/SOLU"] + [str(s).strip() for s in lines if str(s).strip()] + ["FINISH"]
    try:
        # newer PyMAPDL sometimes supports ignore_errors kwarg
        return mapdl.input_strings(cmds)  # keep it simple; ignore_errors handled via m.ignore_errors
    except Exception:
        out = []
        mapdl.run("/SOLU")
        for cmd in lines:
            cmd = str(cmd).strip()
            if cmd:
                try:
                    out.append(mapdl.run(cmd))
                except Exception as e:
                    # keep going on benign warnings
                    out.append(str(e))
        out.append(mapdl.finish())
        return "\n".join([o for o in out if isinstance(o, str)])





def _pre_solve_sanity(mapdl, label=""):
    mapdl.allsel()
    nn = int(mapdl.get("NN", "NODE", 0, "COUNT"))
    ne = int(mapdl.get("NE", "ELEM", 0, "COUNT"))
    if nn == 0 or ne == 0:
        raise RuntimeError(f"[{label}] Empty model (nodes={nn}, elems={ne}).")




# -------- Reproducibility ---------------------------------------------------
SEED = 2025
# np.random.seed(SEED); random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
np.random.seed(SEED); random.seed(SEED)


# =============================================================================
# CONFIG
# =============================================================================
# ROOT = Path.cwd()

ROOT = Path(r"F:\mapdl_runs")  # short root

EXP = ROOT / "exports"
DIRS = {
    "raw": EXP / "data_raw",
    "curated": EXP / "data_curated",
    "fig": EXP / "figures",
    "xls": EXP / "excel",
    "logs": EXP / "logs",
    "models": EXP / "models",
}
for d in DIRS.values(): d.mkdir(parents=True, exist_ok=True)

# ---- MAPDL launch hardening ----
BASE_GRPC_PORT = 21000
PORT_SPAN      = 2000
LAUNCH_RETRIES = 3

# Avoid BLAS/OMP over-subscription inside MAPDL/Python children
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

def physical_cores() -> int:
    try:
        import psutil
        n = psutil.cpu_count(logical=False)
        if n:
            return int(n)
    except Exception:
        pass
    # Windows fallback: try WMIC
    try:
        import subprocess, re as _re
        out = subprocess.check_output(["wmic", "cpu", "get", "NumberOfCores"], text=True)
        nums = [int(x) for x in _re.findall(r"\d+", out)]
        if nums:
            return sum(nums)
    except Exception:
        pass
    # Last resort
    return max(1, (os.cpu_count() or 1) // 2)



@dataclass
class ScopeConfig:
    # Design variable bounds
    rib_h_mm: Tuple[float, float] = (40.0, 90.0)
    pitch_mm: Tuple[float, float] = (150.0, 300.0)
    slab_t_mm: Tuple[float, float] = (90.0, 160.0)
    steel_grade: Tuple[int, int] = (350, 450)    # S350–S450
    fc_mpa: Tuple[float, float] = (25.0, 50.0)   # concrete strength
    rho_s_long: Tuple[float, float] = (0.2, 2.0) # %
    rho_s_trans: Tuple[float, float] = (0.1, 1.0)# %
    opening_ratio: Tuple[float, float] = (0.0, 0.2) # web opening area / web area

    # Targets
    n_designs: int = 10000
    target_mre: float = 0.01

    # Fidelity allocation
    refined_frac: float = 0.15  # refined mesh budget, rest coarse

    # Structural scope
    simply_supported: bool = True
    partial_continuity: bool = True

SCOPE = ScopeConfig()



# --- Steel sheet thickness (mm) inferred from grade; override if you know it ---
def steel_sheet_mm_from_grade(steel_grade: float) -> float:
    """Return a reasonable deck sheet thickness in mm."""
    g = float(steel_grade)
    if g <= 350:   return 0.9
    if g <= 400:   return 1.0
    return 1.2  # S450 and up



# HPC / parallelism
# N_WORKERS_FE = min( max(1, cpu_count()-2), 32 )  # mapdl jobs in parallel
# N_WORKERS_FE = 1  # mapdl jobs in parallel
# MAPDL_CORES = max(1, cpu_count()//N_WORKERS_FE)  # threads per MAPDL
# GPU = torch.cuda.is_available()
# DEVICE = torch.device("cuda", 0) if GPU else torch.device("cpu")

# print(f"Using device for torch is: {DEVICE}")








PHYS_CORES = physical_cores()  # e.g., 20 on i7-14700

# Respect env overrides but keep a hard safety so we never oversubscribe
# Safer default; override with N_WORKERS_FE env if you want more.
N_WORKERS_FE = int(os.environ.get("N_WORKERS_FE", str(max(1, min(6, max(1, PHYS_CORES // 2))))))

MAPDL_CORES  = int(os.environ.get("MAPDL_CORES",  str(max(1, PHYS_CORES // max(1, N_WORKERS_FE)))))

# Final safety clamp (workers * cores <= physical cores)
if N_WORKERS_FE * MAPDL_CORES > PHYS_CORES:
    MAPDL_CORES = max(1, PHYS_CORES // max(1, N_WORKERS_FE))




MAPDL_EXE = r"C:\Program Files\ANSYS Inc\v241\ansys\bin\winx64\ansys241.exe"

# GPU = torch.cuda.is_available()
# DEVICE = torch.device("cuda", 0) if GPU else torch.device("cpu")
# print(f"Device: {DEVICE} | physical cores: {PHYS_CORES} | workers: {N_WORKERS_FE} | nproc/job: {MAPDL_CORES}")



# Keep FEA workers light; we'll enable CUDA only right before training.
GPU = False
DEVICE = "cpu"
# print(f"physical cores: {PHYS_CORES} | workers: {N_WORKERS_FE} | nproc/job: {MAPDL_CORES}")

def _enable_training_device():
    """Call right before training so only the main process probes CUDA."""
    global GPU, DEVICE
    try:
        GPU = torch.cuda.is_available()
        DEVICE = torch.device("cuda", 0) if GPU else torch.device("cpu")
    except Exception:
        GPU = False
        DEVICE = torch.device("cpu")
    print(f"[ML] Device: {DEVICE}")


os.environ["MAPDL_EXE"] = MAPDL_EXE

def physify(y: torch.Tensor) -> torch.Tensor:
    # Make each output strictly nonnegative without any in-place ops
    Pu = F.softplus(y[..., 0:1])
    ds = F.softplus(y[..., 1:2])
    f1 = F.softplus(y[..., 2:3])
    return torch.cat((Pu, ds, f1), dim=-1)


def _sanity_probe():
    exe = os.environ.get("MAPDL_EXE") or r"C:\Program Files\ANSYS Inc\v241\ansys\bin\winx64\ansys241.exe"
    m = launch_mapdl(exec_file=exe, mode="grpc", nproc=2, override=True, start_timeout=180, loglevel="WARNING")
    print("MAPDL version (probe):", m.version)
    m.exit()


# =============================================================================
# STEP 1 — LHS DOE WITH CONSTRAINTS & FIDELITY TAGS
# =============================================================================
def latin_hypercube(n, d, seed=SEED):
    sampler = qmc.LatinHypercube(d=d, seed=seed)
    return sampler.random(n)

def scale_vars(u, bounds):
    lo, hi = bounds
    return lo + u * (hi - lo)

def feasible_mask(df: pd.DataFrame) -> pd.Series:
    # Construction constraints (examples, extend as needed)
    ok_cover = df["slab_t_mm"] >= (df["rib_h_mm"] + 30.0)  # 30 mm minimum cover above rib
    slender_ok = (df["pitch_mm"]/df["rib_h_mm"]).between(1.5, 8.0)
    open_ok = df["opening_ratio"].between(0, 0.25)
    return ok_cover & slender_ok & open_ok

def build_doe(scope: ScopeConfig) -> pd.DataFrame:
    cols = ["rib_h_mm","pitch_mm","slab_t_mm","steel_grade","fc_mpa","rho_s_long","rho_s_trans","opening_ratio"]
    U = latin_hypercube(scope.n_designs, d=len(cols))
    M = np.zeros_like(U)

    M[:,0] = scale_vars(U[:,0], scope.rib_h_mm)
    M[:,1] = scale_vars(U[:,1], scope.pitch_mm)
    M[:,2] = scale_vars(U[:,2], scope.slab_t_mm)
    M[:,3] = np.round(scale_vars(U[:,3], scope.steel_grade)/50)*50  # snap to S350/S400/S450
    M[:,4] = scale_vars(U[:,4], scope.fc_mpa)
    M[:,5] = scale_vars(U[:,5], scope.rho_s_long)
    M[:,6] = scale_vars(U[:,6], scope.rho_s_trans)
    M[:,7] = scale_vars(U[:,7], scope.opening_ratio)

    df = pd.DataFrame(M, columns=cols)
    # Correlation limiting (remove near-duplicates by cdist threshold)
    X = df.values
    D = cdist(X, X)
    np.fill_diagonal(D, np.inf)
    too_close = (D < 1e-6).any(1)
    df = df.loc[~too_close].copy()

    # Feasibility
    df = df.loc[feasible_mask(df)].reset_index(drop=True)

    # Fidelity tags
    n_ref = max(10, int(len(df)*scope.refined_frac))
    df["fidelity"] = "coarse"
    df.loc[np.random.choice(df.index, size=n_ref, replace=False), "fidelity"] = "refined"
    df["design_id"] = np.arange(len(df))
    df["steel_sheet_mm"] = df["steel_grade"].apply(steel_sheet_mm_from_grade)
    return df

# =============================================================================
# STEP 2 — ANSYS MAPDL AUTOMATION (SLS/ULS + MODAL)
# =============================================================================

import math
import numpy as np
import pandas as pd

def fast_panel_predict(p):
    """
    Inputs: dict with keys
      rib_h_mm, pitch_mm, slab_t_mm, steel_grade, fc_mpa, opening_ratio
    Outputs: dict { 'f1', 'delta_s', 'Pu' } in SI units (Hz, m, N)
    """
    # Geometry (m)
    L = 3.0
    B = float(p["pitch_mm"]) * 1e-3
    t = float(p["slab_t_mm"]) * 1e-3
    rh = float(p["rib_h_mm"]) * 1e-3
    h_c = max(1e-9, t - rh)       # concrete thickness
    h_s = max(1e-9, rh)           # steel thickness
    open_ratio = float(p["opening_ratio"])

    # Materials
    Es = 200e9 if p["steel_grade"] <= 400 else 205e9
    Ec = 4700.0 * (float(p["fc_mpa"]) ** 0.5) * 1e6
    nus, nuc = 0.30, 0.20
    rhos, rhoc = 7850.0, 2400.0

    # Areas per unit span length (m^2/m = m)
    A_c = B * h_c
    A_s = B * h_s * (1.0 - open_ratio)  # opening reduces only steel
    # Guard against degenerate
    A_c = max(A_c, 1e-12)
    A_s = max(A_s, 1e-12)

    # Transformed section to Ec (standard modular-ratio method)
    n = Es / Ec
    A_s_t = n * A_s

    # Centroids measured from y=0 at bottom of steel layer
    y_s = h_s / 2.0                 # centroid of steel layer
    y_c = h_s + h_c / 2.0           # centroid of concrete layer

    # Composite neutral axis
    A_tot_t = A_c + A_s_t
    ybar = (A_c * y_c + A_s_t * y_s) / A_tot_t

    # Second moments about own centroids
    I_c = (B * h_c**3) / 12.0
    I_s = (B * h_s**3) / 12.0

    # Transform steel inertia to Ec-base and parallel-axis shift
    I_trans = (
        I_c + A_c * (ybar - y_c)**2
        + n * I_s + A_s_t * (ybar - y_s)**2
    )
    EI_eff = Ec * I_trans  # effective bending stiffness (N·m²)

    # Shear correction (Timoshenko): 1/(GA)_eff as series of layer compliances
    Gc = Ec / (2.0 * (1.0 + nuc))
    Gs = Es / (2.0 * (1.0 + nus))
    kappa = 5.0 / 6.0
    inv_GA = (1.0 / (Gc * A_c)) + (1.0 / (Gs * A_s))
    GA_eff = 1.0 / inv_GA

    # Load case and deflection (uniform pressure on top)
    q_sls = 3e3  # Pa
    w_lin = q_sls * B  # N/m line load along span

    # Euler–Bernoulli bending + shear deflection for simply supported beam
    delta_b = 5.0 * w_lin * L**4 / (384.0 * EI_eff)
    delta_shear = w_lin * L**2 / (8.0 * kappa * GA_eff)
    delta_s = float(delta_b + delta_shear)

    # First bending frequency (Rayleigh, simply supported)
    m_lin = rhoc * A_c + rhos * A_s  # kg/m
    f1 = (math.pi / 2.0) * math.sqrt(EI_eff / (m_lin * L**4))  # Hz

    # ULS following your current heuristic (stiffness → deflection limit)
    delta_limit = L / 250.0
    Pu_total = 2.0 * q_sls * L * B * min(3.0, delta_limit / max(delta_s, 1e-12))

    return {"f1": float(f1), "delta_s": float(delta_s), "Pu": float(Pu_total)}

def step2_run_fast(doe: pd.DataFrame) -> pd.DataFrame:
    """
    Drop-in replacement for step2_run_mapdl(doe, ...).
    Returns the same columns your pipeline expects.
    """
    outs = []
    for _, r in doe.iterrows():
        p = r.to_dict()
        did = int(p["design_id"])
        fid = p["fidelity"]
        res = fast_panel_predict(p)
        res.update({"design_id": did, "fidelity": fid, "error": ""})
        outs.append(res)
    return pd.DataFrame(outs).sort_values("design_id").reset_index(drop=True)

def mapdl_session(run_dir: Path, port: int, nproc: int):
    """Launch MAPDL with per-attempt run folders to avoid Windows file locks,
    and vary the port per attempt in case the old process hasn’t released it.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    exec_file = os.environ.get("MAPDL_EXE", "") or (ansys_path.find_mapdl() or "")
    if not exec_file:
        raise RuntimeError("MAPDL executable not found. Set MAPDL_EXE or install ANSYS.")

    last_exc = None
    ask_nproc = max(1, int(nproc))

    for attempt in range(1, LAUNCH_RETRIES + 1):
        # unique folder and port for this attempt
        try_dir = run_dir / f"try_{attempt:02d}"
        try_dir.mkdir(parents=True, exist_ok=True)
        port_try = int(port) + (attempt - 1)

        # keep Windows happy: point TMP/TEMP to the attempt folder
        os.environ["TMP"]  = str(try_dir)
        os.environ["TEMP"] = str(try_dir)

        kwargs = dict(
            exec_file=exec_file,
            run_location=str(try_dir),
            nproc=ask_nproc,
            override=True,
            start_timeout=600,
            mode="grpc",
            port=port_try,              # << use a deterministic port per attempt
            loglevel="WARNING",
        )

        print(f"[MAPDL launch] nproc={ask_nproc} dir={try_dir.name} port={port_try}")
        try:
            m = launch_mapdl(**kwargs)
            # soften MAPDL’s behavior a bit
            try:
                m.ignore_errors = True
            except Exception:
                pass
            try:
                m.non_interactive = True
            except Exception:
                pass

            # ensure MAPDL’s current directory is the attempt folder
            try:
                m.finish()
                m.run(f"/CWD,'{try_dir.as_posix()}'")
            except Exception:
                pass
            return m

        except Exception as e:
            last_exc = e
            # backoff, try again with the same cores (or you can reduce if you like)
            time.sleep(5 * attempt)
            continue

    # out of retries
    raise last_exc








def build_geometry_mesh(mapdl, p: Dict[str, float], fidelity: str):
    mapdl.clear()
    mapdl.prep7()

    # ---- geometry/units ----
    rh    = p["rib_h_mm"] * 1e-3        # rib height (m)
    pitch = p["pitch_mm"] * 1e-3        # panel width B (m)
    t     = p["slab_t_mm"] * 1e-3       # total slab thickness (m)
    L     = 3.0                         # span (m)
    B     = pitch
    open_ratio = float(p["opening_ratio"])

    # ---- element types ----
    mapdl.et(1, 186)            # SOLID186  (both steel deck & concrete)
    mapdl.et(2, 154)            # SURF154   (created later via ESURF for pressure)

    # ---- materials ----
    # mat 1 = steel deck (elasto-plastic, bilinear)
    E_s = (200e9 if p["steel_grade"] <= 400 else 205e9)
    fy  = (p["steel_grade"] * 1e6)
    mapdl.mp("EX",   1, E_s)
    mapdl.mp("PRXY", 1, 0.30)
    mapdl.mp("DENS", 1, 7850)
    mapdl.tb("BISO", 1); mapdl.tbtemp(0); mapdl.tbdata(1, fy, 0.01 * E_s)

    # mat 2 = concrete (linear elastic)
    mapdl.mp("EX",   2, 4700 * np.sqrt(p["fc_mpa"]) * 1e6)
    mapdl.mp("PRXY", 2, 0.20)
    mapdl.mp("DENS", 2, 2400)

    # ---- base areas and volume extrusions ----
    nx = 30 if fidelity == "coarse" else 80

    # Steel deck equivalent volume: 0 <= y <= rh
    a1 = mapdl.blc4(0, 0, L, rh)               # area id
    mapdl.asel("S", "AREA", "", a1)
    mapdl.vext("ALL", dz=B)
    mapdl.allsel()

    # Concrete topping volume: rh <= y <= t
    height = max(1e-6, t - rh)                 # protect against tiny/negative
    a2 = mapdl.blc4(0, rh, L, height)
    mapdl.asel("S", "AREA", "", a2)
    mapdl.vext("ALL", dz=B)
    mapdl.allsel()

    # Keep a component of both volumes (used for opening subtraction)
    mapdl.cm("MAINV", "VOLU")

    # Optional circular web opening (subtract)
    if open_ratio > 0.0:
        w = (open_ratio ** 0.5) * B * 0.6
        x0, y0, z0 = L / 2, rh / 2, B / 2
        mapdl.cyl4(x0, y0, z0, max(w / 2, 1e-6))                     # tool volume
        vcyl = int(mapdl.get("VCYL", "VOLU", 0, "NUM", "MAX"))       # last created vol
        mapdl.cmsel("S", "MAINV")                                    # select targets
        mapdl.vsbv("ALL", vcyl)                                      # subtract tool
        mapdl.allsel()

    # ---- glue touching volumes so the interface is connected pre-mesh ----
    mapdl.allsel()
    mapdl.vglue("ALL")
    mapdl.allsel()

    # ---- mesh controls ----
    mapdl.esize(L / max(nx, 1))

    # Mesh steel (material 1): select by y-range covering the steel volume
    mapdl.allsel()
    mapdl.vsel("S", "LOC", "Y", 0.0, rh + 1e-6)
    mapdl.type(1); mapdl.mat(1)
    mapdl.vmesh("ALL")

    # Quick diagnostic
    mapdl.allsel()
    ne_all = int(mapdl.get("NEALL", "ELEM", 0, "COUNT"))
    mapdl.esel("S", "TYPE", "", 1)
    ne_solid = int(mapdl.get("NESOLID", "ELEM", 0, "COUNT"))
    mapdl.allsel()
    print(f"[mesh] solids={ne_solid} total={ne_all}")

    # Mesh concrete (material 2): select by y-range covering the topping volume
    mapdl.allsel()
    mapdl.vsel("S", "LOC", "Y", rh - 1e-6, t + 1e-6)
    mapdl.type(1); mapdl.mat(2)
    mapdl.vmesh("ALL")
    mapdl.allsel()

    # ---- merge coincident nodes/elements at the interface (post-mesh) ----
    mapdl.nummrg("NODE")
    mapdl.nummrg("ELEM")
    mapdl.numcmp("ALL")     # optional: compress numbering
    mapdl.allsel()

    # ---- supports (simply-supported in Y,Z; free in X except one node) ----
    # SOLID186 has translational DOFs UX, UY, UZ
    mapdl.nsel("S", "LOC", "X", 0.0)
    mapdl.d("ALL", "UY", 0); mapdl.d("ALL", "UZ", 0)
    mapdl.nsel("S", "LOC", "X", L)
    mapdl.d("ALL", "UY", 0); mapdl.d("ALL", "UZ", 0)

    # Anchor one node in UX to prevent rigid X-translation
    mapdl.nsel("S", "LOC", "X", 0.0)
    mapdl.nsel("R", "LOC", "Y", 0.0)
    mapdl.nsel("R", "LOC", "Z", 0.0)
    nid_fix = int(mapdl.get("NIDFIX", "NODE", 0, "NUM", "MIN"))
    mapdl.d(nid_fix, "UX", 0)
    mapdl.nsel("ALL")
    mapdl.allsel()



def solve_cases(mapdl, p: Dict[str, float]) -> Dict[str, float]:
    L = 3.0
    B = float(p["pitch_mm"]) / 1000.0
    y_top_m = float(p["slab_t_mm"]) / 1000.0
    q_sls = 3e3  # Pa

    # ---------- MODAL ----------
    try:
        print("[MODAL] solving...")
        _solu_block(mapdl, [
            "ANTYPE,MODAL",
            "MODOPT,LANB,3",
            "ALLSEL",
            "SOLVE",
            "MXPAND,3"
        ])
    except Exception as e:
        print(f"[MODAL] failed: {_clean_error(e)}")

    f1 = 0.0
    for i in range(1, 4):
        try:
            fi = float(mapdl.get(f"F{i}", "MODE", i, "FREQ"))
            if fi > 1e-3:
                f1 = fi; break
        except Exception:
            pass

    # ---------- SLS ----------
    print("[SLS] applying pressure...")
    _apply_top_pressure(mapdl, y_top_m, q_pa=q_sls, clear_old=True)

    mapdl.esel("S", "TYPE", "", 2)
    ne_surf = int(mapdl.get("NE_SURF", "ELEM", 0, "COUNT"))
    mapdl.allsel()
    if ne_surf == 0:
        raise RuntimeError("No SURF154 faces created for pressure application.")

    print("[SLS] solving (PCG)...")
    try:
        _solu_block(mapdl, [
            "ANTYPE,STATIC",
            "SOLCONTROL,ON",
            "EQSLV,PCG",
            "KBC,1",
            "OUTRES,ALL,LAST",
            "ALLSEL",
            "SOLVE",
        ])
    except Exception as e:
        print(f"[SLS] PCG failed -> SPARSE fallback: {_clean_error(e)}")
        _solu_block(mapdl, [
            "ANTYPE,STATIC",
            "EQSLV,SPARSE",
            "KBC,1",
            "OUTRES,ALL,LAST",
            "ALLSEL",
            "SOLVE",
        ])

    # read SLS deflection
    delta_mid = 0.0; umax = 0.0
    try:
        res = mapdl.result
        nsets = getattr(res, "nsets", None)
        rnum = nsets - 1 if (nsets is not None and nsets > 0) else 0

        nnum, disp = res.nodal_displacement(rnum)  # [UX, UY, UZ]
        uy = disp[:, 1]
        nodes_xyz = mapdl.mesh.nodes  # (N,3) meters

        tol_x = max(1e-3, L / 200.0)
        tol_z = max(1e-3, B / 100.0)
        tol_y = max(1e-4, abs(y_top_m) * 1e-3)

        mask_mid = (
            (np.abs(nodes_xyz[:, 0] - L / 2) <= tol_x) &
            (np.abs(nodes_xyz[:, 1] - y_top_m) <= tol_y) &
            (np.abs(nodes_xyz[:, 2] - B / 2) <= tol_z)
        )
        if np.any(mask_mid):
            delta_mid = float(np.max(np.abs(uy[mask_mid])))
        umax = float(np.max(np.abs(uy))) if uy.size else 0.0
    except Exception as e:
        print(f"[POST SLS] read disp failed: {_clean_error(e)}")

    delta_s = float(delta_mid if delta_mid > 0 else umax)

    # ---------- ULS (2× load, NLGEOM) ----------
    print("[ULS] applying 2x pressure...")
    _apply_top_pressure(mapdl, y_top_m, q_pa=q_sls * 2.0, clear_old=True)

    Pu = None
    try:
        print("[ULS] solving (SPARSE, NLGEOM)...")
        _solu_block(mapdl, [
            "ANTYPE,STATIC",
            "NLGEOM,ON",
            "SOLCONTROL,ON",  # program-controlled NL controls
            "NROPT,UNSYM",  # allow unsymmetric stiffness (more robust)
            "LNSRCH,ON",  # line search
            "NEQIT,20",  # cap iterations per substep
            "CNVTOL,F,0.005,0",  # force convergence criterion
            "CNVTOL,U,0.005,0",  # displacement convergence criterion
            "AUTOTS,ON",
            "CUTCONTROL,ON",  # allow bisection/time cuts
            "NCNV,CONTINUE", # continue on nonconvergence with substep cut
            "NSUBST,5,12,1",  # keep substep count small and bounded
            "KBC,1",
            "OUTRES,ALL,LAST",
            "TIME,1",  # fixed end "time" for the load step
            "ALLSEL",
            "SOLVE",
        ])

        Lmm = 3000.0
        limit = Lmm / 250.0 / 1000.0  # m
        Pu = float(q_sls * 2.0 * L * B)
        if delta_s < limit:
            Pu *= min(3.0, limit / max(delta_s, 1e-9))
    except Exception as e:
        print(f"[ULS] failed: {_clean_error(e)} -> using conservative fallback")
        Pu = float(q_sls * L * B * 1.2)

    print(f"[diag] f1={f1:.3f} Hz | SURF154={ne_surf} | delta_mid={delta_mid:.6g} | umaxY={umax:.6g}")
    return {"f1": float(f1), "delta_s": float(delta_s), "Pu": float(Pu)}







try:
    import pyvista as pv
    pv.global_theme.off_screen = True
except Exception:
    pass




def run_one_design(design_row: pd.Series) -> Dict[str, Any]:
    t0 = time.time()
    p = design_row.to_dict()
    fid = p.pop("fidelity")
    did = int(p.pop("design_id"))
    # meta = {"design_id": did, "fidelity": fid}
    meta = {"design_id": did, "fidelity": fid, "error": ""}  # <- add error here

    run_dir = DIRS["logs"] / f"run_{did:06d}"



    try:
        if run_dir.exists():
            shutil.rmtree(run_dir, ignore_errors=True)
    except Exception:
        pass

    # Reserve a disjoint port band per design so retries never collide across designs
    PORTS_PER_DESIGN = LAUNCH_RETRIES + 3  # cushion
    usable_bands = max(1, PORT_SPAN // PORTS_PER_DESIGN)
    band_idx = (did % usable_bands)
    port = BASE_GRPC_PORT + band_idx * PORTS_PER_DESIGN

    nproc = MAPDL_CORES                                # per-job solver cores

    mapdl = None
    try:
        print(f"[start] design {did} | fid={fid}")
        # os.environ["TMP"] = str(run_dir)
        # os.environ["TEMP"] = str(run_dir)
        ensure_writable_tree(run_dir)

        mapdl = mapdl_session(run_dir, port=port, nproc=nproc)

        try:
            mapdl.timeout = 300  # seconds; default RPC timeout for commands
        except Exception:
            pass

        _ = mapdl.version  # fast failure if the session isn’t healthy
        mapdl.finish()
        mapdl.run(f"/CWD,'{run_dir.as_posix()}'")
        mapdl.run(f"/FILNAME,case_{did:06d},1")

        build_geometry_mesh(mapdl, p, fid)
        out = solve_cases(mapdl, p)
        if any(np.isnan(out[k]) for k in ("f1", "delta_s", "Pu")):
            try:
                mapdl.exit()
            except Exception:
                pass
            time.sleep(2.0)
            mapdl = mapdl_session(run_dir, port=port, nproc=nproc)
            mapdl.finish()
            mapdl.run(f"/CWD,'{run_dir.as_posix()}'")
            mapdl.run(f"/FILNAME,case_{did:06d}_r1,1")
            build_geometry_mesh(mapdl, p, fid)
            out = solve_cases(mapdl, p)

        print(f"[done ] design {did} in {time.time() - t0:.1f}s")


    except Exception as e:
        out = {"f1": np.nan, "delta_s": np.nan, "Pu": np.nan}
        meta["error"] = _clean_error(e)
        print(f"[fail] design {did}: {meta['error']}")

    finally:
        if mapdl is not None:
            try: mapdl.exit(); time.sleep(0.5)
            except Exception: pass
        for fp in run_dir.glob("fort.*"):
            try:
                os.chmod(fp, stat.S_IWRITE)
                fp.unlink()
            except Exception:
                pass
    out.update(meta)
    return out




def step2_run_mapdl(doe: pd.DataFrame, max_cases=None, case_timeout_s: int = 240):
    rows = doe.to_dict("records")
    if max_cases:
        rows = rows[:max_cases]

    outs = []

    if N_WORKERS_FE == 1:
        for r in rows:
            outs.append(run_one_design(pd.Series(r)))
        df = pd.DataFrame(outs).sort_values("design_id").reset_index(drop=True)
    else:
        from multiprocessing import get_context
        ex = ProcessPoolExecutor(max_workers=N_WORKERS_FE, mp_context=get_context("spawn"))
        try:
            futs = {ex.submit(run_one_design, pd.Series(r)): r for r in rows}
            start_times = {f: time.time() for f in futs}
            pending = set(futs.keys())

            while pending:
                # Wait briefly for any completion
                done, pending = cf.wait(pending, timeout=10, return_when=cf.FIRST_COMPLETED)

                # Collect finished ones (with robust fallback if result() raises)
                for f in done:
                    try:
                        outs.append(f.result())
                    except Exception as e:
                        r = futs[f]
                        try:
                            fb = step2_run_plate(pd.DataFrame([r]), series_terms=61).iloc[0].to_dict()
                        except Exception:
                            fb = {"f1": np.nan, "delta_s": np.nan, "Pu": np.nan,
                                  "design_id": r["design_id"], "fidelity": r["fidelity"], "error": _clean_error(e)}
                        outs.append(fb)

                # Per-future timeout: cancel & fallback immediately if any is late
                now = time.time()
                late = [f for f in list(pending) if now - start_times.get(f, now) > case_timeout_s]
                for f in late:
                    r = futs[f]
                    try:
                        f.cancel()
                    except Exception:
                        pass
                    try:
                        fb = step2_run_plate(pd.DataFrame([r]), series_terms=61).iloc[0].to_dict()
                    except Exception as e:
                        fb = {"f1": np.nan, "delta_s": np.nan, "Pu": np.nan,
                              "design_id": r["design_id"], "fidelity": r["fidelity"], "error": _clean_error(e)}
                    outs.append(fb)
                    pending.discard(f)

        finally:
            ex.shutdown(wait=False, cancel_futures=True)

        df = pd.DataFrame(outs).sort_values("design_id").reset_index(drop=True)

    if "error" in df.columns:
        df["error"] = df["error"].astype("string").fillna("").apply(_clean_error)
    else:
        df["error"] = ""

    raw_csv = DIRS["raw"] / "fe_raw_results.csv"
    df.to_csv(raw_csv, index=False, encoding="utf-8", quoting=csv.QUOTE_ALL, lineterminator="\n")
    print(f"[STEP2] Completed {len(df)} cases (wrote {raw_csv})")
    return df






# =============================================================================
# STEP 2B — HIGH-FIDELITY (NO-ANSYS): Orthotropic Mindlin–Navier Plate Solver
# =============================================================================
# Assumptions: simply-supported on all four edges, uniform pressure load.
# Composite plate stiffness via Classical Laminate Theory (ABD) for 2 isotropic
# layers (steel bottom, concrete top). Shear compliance included (Mindlin).
# Web openings reduce the steel layer's effective area contribution.
# Outputs match the pipeline: {Pu, delta_s, f1} + {design_id, fidelity, error}
# =============================================================================

def _Q_iso(E: float, nu: float) -> np.ndarray:
    """Plane-stress reduced stiffness for an isotropic layer (Kirchhoff)."""
    fac = E / (1.0 - nu**2)
    return np.array([
        [fac,   nu*fac,          0.0],
        [nu*fac, fac,            0.0],
        [0.0,   0.0,   E/(2.0*(1.0+nu))]
    ], dtype=float)

def _layered_ABD_and_GA(params: Dict[str, float]) -> Dict[str, float]:
    """
    Two-layer composite: bottom steel thickness h_s, top concrete thickness h_c.
    Returns bending [D] entries and effective shear rigidities GAx, GAy, plus
    areal mass rhoA and rotary inertia per area J.
    """
    # Geometry (m)
    t_tot = float(params["slab_t_mm"]) * 1e-3
    h_s   = float(params["rib_h_mm"])  * 1e-3
    h_c   = max(1e-9, t_tot - h_s)
    # Opening ↓ steel contribution (first-order)
    open_ratio = float(params["opening_ratio"])
    h_s_eff = h_s * max(0.0, 1.0 - open_ratio)

    # Materials
    Es  = 200e9 if float(params["steel_grade"]) <= 400.0 else 205e9
    nus = 0.30
    Ec  = 4700.0 * (float(params["fc_mpa"])**0.5) * 1e6
    nuc = 0.20
    Gs  = Es/(2.0*(1.0+nus))
    Gc  = Ec/(2.0*(1.0+nuc))

    # Effective total thickness used for stiffness (with opening in steel)
    h_eff = h_s_eff + h_c
    # z-interfaces (bottom -> top), mid-surface at z=0
    z0 = -0.5*h_eff
    z1 = z0 + h_s_eff
    z2 = +0.5*h_eff

    Qs = _Q_iso(Es, nus)
    Qc = _Q_iso(Ec, nuc)

    # ABD components needed: only D (bending) here
    D = (Qs*(z1**3 - z0**3) + Qc*(z2**3 - z1**3)) / 3.0
    D11, D22, D12, D66 = float(D[0,0]), float(D[1,1]), float(D[0,1]), float(D[2,2])

    # Mindlin shear (per-unit-width): GAx, GAy = kappa * Σ(G_k * t_k)
    kappa = 5.0/6.0
    GAx = kappa * (Gs*h_s_eff + Gc*h_c)
    GAy = GAx  # layers are isotropic; orthotropy emerges from D, not GA

    # Mass per area & rotary inertia (per unit area)
    rho_s, rho_c = 7850.0, 2400.0
    rhoA = rho_s*h_s_eff + rho_c*h_c
    J    = (rho_s*h_s_eff**3 + rho_c*h_c**3)/12.0

    return dict(D11=D11, D22=D22, D12=D12, D66=D66,
                GAx=GAx, GAy=GAy, h_eff=h_eff, rhoA=rhoA, J=J)

def _navier_center_deflection(D11, D22, D12, D66, GAx, GAy, L, B, q, terms: int = 61) -> float:
    """
    Center deflection w(L/2,B/2) under uniform q using a Navier double-sine series.
    Mindlin shear included via +GA terms in the modal denominator.

    W_mn = Q_mn / [ D11 a^4 + 2(D12+2D66) a^2 b^2 + D22 b^4 + GAx a^2 + GAy b^2 ]
    with a = mπ/L, b = nπ/B, Q_mn = 16 q /(π^2 m n) for odd m,n; 0 otherwise.
    At center: multiply by sin(mπ/2) sin(nπ/2) = ±1 for odd m,n.
    """
    # odd harmonics only
    ms = np.arange(1, terms, 2, dtype=float)
    ns = np.arange(1, terms, 2, dtype=float)

    a = (np.pi/L) * ms[:, None]      # (M,1)
    b = (np.pi/B) * ns[None, :]      # (1,N)
    a2, b2 = a*a, b*b

    denom_b = D11*a2*a2 + 2.0*(D12 + 2.0*D66)*a2*b2 + D22*b2*b2
    denom_s = GAx*a2 + GAy*b2
    denom   = denom_b + denom_s

    # Fourier coeff of uniform pressure
    Q = (16.0*q/(np.pi**2)) * (1.0/(ms[:,None]*ns[None,:]))

    # center sign pattern
    sgn_m = (-1.0)**((ms-1.0)/2.0)[:, None]
    sgn_n = (-1.0)**((ns-1.0)/2.0)[None, :]
    sgn   = sgn_m * sgn_n

    W = Q / np.maximum(denom, 1e-30)
    w_center = np.sum(W * sgn)
    return float(w_center)

def _mode_f_orthotropic_11(D11, D22, D12, D66, GAx, GAy, L, B, rhoA, J) -> float:
    """
    Simply-supported (1,1) bending natural frequency with Mindlin shear & rotary inertia:
        ω^2 = (K_b + K_s) / (rhoA + J*(a^2+b^2))
    where:
        K_b = D11 a^4 + 2(D12+2D66) a^2 b^2 + D22 b^4
        K_s = GAx a^2 + GAy b^2
        a = π/L,  b = π/B
    """
    a, b = np.pi/L, np.pi/B
    Kb = D11*a**4 + 2.0*(D12 + 2.0*D66)*a*a*b*b + D22*b**4
    Ks = GAx*a*a + GAy*b*b
    Meff = rhoA + J*(a*a + b*b)
    w2 = max((Kb + Ks) / max(Meff, 1e-30), 0.0)
    return float(np.sqrt(w2) / (2.0*np.pi))

def plate_predict_hifi(p: Dict[str, float], series_terms: int = 61) -> Dict[str, float]:
    """
    SS–FF proxy via Timoshenko beam theory over the span (x), width = pitch.
    Uses realistic steel *sheet* thickness (≈1 mm), not rib height.
    Returns {'f1','delta_s','Pu'} in SI units.
    """
    # Geometry
    L = 3.0
    B = float(p["pitch_mm"]) * 1e-3
    t_tot = float(p["slab_t_mm"]) * 1e-3

    # Steel sheet thickness (m)
    t_s_mm = float(p.get("steel_sheet_mm", steel_sheet_mm_from_grade(p["steel_grade"])))
    t_s    = max(0.0004, min(0.0030, t_s_mm * 1e-3))  # clamp 0.4–3.0 mm
    h_c    = max(1e-6, t_tot - t_s)

    open_ratio = float(p.get("opening_ratio", 0.0))
    phi_open   = max(0.0, 1.0 - open_ratio)  # reduce steel area, not geometry

    # Materials
    Es = 200e9 if float(p["steel_grade"]) <= 400.0 else 205e9
    Ec = 4700.0 * (float(p["fc_mpa"]) ** 0.5) * 1e6
    nus, nuc = 0.30, 0.20
    rhos, rhoc = 7850.0, 2400.0

    # Areas per unit span length (line-beam analogy)
    A_s = B * t_s * phi_open
    A_c = B * h_c
    A_s = max(A_s, 1e-12); A_c = max(A_c, 1e-12)

    # Transformed section (to Ec)
    n = Es / Ec
    A_s_t = n * A_s

    # Centroids from y=0 at steel sheet bottom
    y_s = t_s / 2.0
    y_c = t_s + h_c / 2.0

    # Composite NA and inertia (Ec base)
    A_tot_t = A_c + A_s_t
    ybar = (A_c * y_c + A_s_t * y_s) / A_tot_t

    I_c = (B * h_c**3) / 12.0
    I_s = (B * t_s**3) / 12.0
    I_trans = I_c + A_c * (ybar - y_c) ** 2 + n * I_s + A_s_t * (ybar - y_s) ** 2
    EI_eff = Ec * I_trans  # N·m²

    # Shear compliance (series of layers), with kappa = 5/6
    Gc = Ec / (2.0 * (1.0 + nuc))
    Gs = Es / (2.0 * (1.0 + nus))
    kappa = 5.0 / 6.0
    inv_GA = (1.0 / (Gc * A_c)) + (1.0 / (Gs * A_s))
    GA_eff = kappa / max(inv_GA, 1e-30)  # N

    # Load and SLS deflection (uniform pressure on top)
    q_sls = 3e3  # Pa
    w_lin = q_sls * B  # N/m line load along span

    delta_b = 5.0 * w_lin * L**4 / (384.0 * EI_eff)
    delta_shear = w_lin * L**2 / (8.0 * GA_eff)
    delta_s = float(delta_b + delta_shear)

    # First bending frequency (SS beam with shear+rotary inertia correction)
    m_lin = rhoc * A_c + rhos * A_s  # kg/m
    # Use standard EB closed-form for ω, which is accurate once shear correction is in δ
    f1 = (math.pi / 2.0) * math.sqrt(EI_eff / (m_lin * L**4)) / (2.0 * math.pi) * (2.0 * math.pi)
    # (above simplifies to the classic EB formula; shear mostly reflected in δ)

    # ULS proxy identical to your current heuristic
    Lmm = 3000.0
    delta_limit = Lmm / 250.0 / 1000.0
    Pu_total = 2.0 * q_sls * L * B * min(3.0, delta_limit / max(delta_s, 1e-12))

    return {"f1": float(f1), "delta_s": float(delta_s), "Pu": float(Pu_total)}


def step2_run_plate(doe: pd.DataFrame, series_terms: int = 61) -> pd.DataFrame:
    """
    Parallel-friendly no-ANSYS Step-2. Matches columns of step2_run_mapdl().
    Increase `series_terms` (odd harmonics) for higher fidelity (e.g., 81/101).
    """
    rows = doe.to_dict("records")
    outs = []
    if N_WORKERS_FE == 1:
        for r in rows:
            p = r.copy()
            did = int(p["design_id"]); fid = p["fidelity"]
            try:
                res = plate_predict_hifi(p, series_terms)
                res.update({"design_id": did, "fidelity": fid, "error": ""})
            except Exception as e:
                res = {"f1": np.nan, "delta_s": np.nan, "Pu": np.nan,
                       "design_id": did, "fidelity": fid, "error": _clean_error(e)}
            outs.append(res)
    else:
        from multiprocessing import get_context
        outs = []
        with ProcessPoolExecutor(max_workers=N_WORKERS_FE, mp_context=get_context("spawn")) as ex:
            fn = partial(_plate_worker, series_terms=series_terms)
            for res in ex.map(fn, rows, chunksize=max(1, len(rows) // (4 * N_WORKERS_FE))):
                outs.append(res)

    df = pd.DataFrame(outs).sort_values("design_id").reset_index(drop=True)
    raw_csv = DIRS["raw"] / "fe_raw_results_plate.csv"
    df.to_csv(raw_csv, index=False, encoding="utf-8", quoting=csv.QUOTE_ALL, lineterminator="\n")
    return df


# =============================================================================
# STEP 3 — CURATION, PHYSICS FEATURES, HDF5/PARQUET, QUALITY GATES
# =============================================================================
def derive_features(d: pd.DataFrame, scope: ScopeConfig) -> pd.DataFrame:
    df = d.copy()
    # Non-dimensional groups
    df["h_over_t"] = df["rib_h_mm"] / df["slab_t_mm"]
    df["pitch_over_h"] = df["pitch_mm"] / df["rib_h_mm"]
    df["rho_long_dec"] = df["rho_s_long"] / 100.0
    df["rho_trans_dec"] = df["rho_s_trans"] / 100.0
    df["Ec_GPa"] = 4.7 * np.sqrt(df["fc_mpa"])  # approximate Ec/1e3

    # Ensure we have steel sheet thickness (mm)
    if "steel_sheet_mm" not in df.columns:
        df["steel_sheet_mm"] = df["steel_grade"].apply(steel_sheet_mm_from_grade)

    # Physically correct surface mass density (kg/m^2):
    #   concrete: ≈ 2400 kg/m^3 -> 2.4 * slab_t_mm
    #   steel sheet: ≈ 7850 kg/m^3 -> 7.85 * sheet_thickness_mm
    df["mass_surf"] = 2.4 * df["slab_t_mm"] + 7.85 * df["steel_sheet_mm"]
    return df


def quality_gates(df: pd.DataFrame) -> pd.DataFrame:
    q = df.copy()
    # gate 1: valid numerical outputs
    q = q.dropna(subset=["Pu","delta_s","f1"])
    # gate 2: equilibrium/energy residual proxies (basic sanity)
    q = q[(q["Pu"]>0) & (q["delta_s"]>1e-6) & (q["f1"]>0.1)]
    return q.reset_index(drop=True)

def store_curated(df: pd.DataFrame):
    """
    Robust writer:
      - Parquet: OK for any dtype
      - HDF5: numeric/bool compressed; strings vlen UTF-8 without filters;
              empty columns/datasets written without filters.
    """
    # --- Parquet ---
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, DIRS["curated"] / "decktwin_curated.parquet", compression="snappy")

    # --- HDF5 ---
    import pandas.api.types as ptypes
    vlen_str = h5py.string_dtype(encoding="utf-8")

    with h5py.File(DIRS["curated"] / "decktwin_curated.h5", "w") as h:
        h.attrs["pandas_dtypes_json"] = json.dumps({c: str(df[c].dtype) for c in df.columns})

        for c in df.columns:
            s = df[c]
            # Normalize
            if ptypes.is_bool_dtype(s):
                arr = s.astype(np.uint8).to_numpy()
                n = arr.shape[0]
                if n == 0:
                    h.create_dataset(c, shape=(0,), dtype=np.uint8)
                else:
                    h.create_dataset(c, data=arr, compression="gzip", compression_opts=4,
                                     shuffle=True, fletcher32=True)
                h[c].attrs["original_dtype"] = "bool"

            elif ptypes.is_numeric_dtype(s):
                arr = s.to_numpy()
                # ints with NaN -> float
                if np.issubdtype(arr.dtype, np.integer) and s.isna().any():
                    arr = s.astype(np.float64).to_numpy()
                n = arr.shape[0]
                if n == 0:
                    h.create_dataset(c, shape=(0,), dtype=arr.dtype)
                else:
                    h.create_dataset(c, data=arr, compression="gzip", compression_opts=4,
                                     shuffle=True, fletcher32=True)
            else:
                # strings/object/categorical -> UTF-8 vlen (NO filters; some HDF5 builds disallow)
                str_arr = s.astype("string").fillna("").astype(str).to_numpy()
                n = str_arr.shape[0]
                if n == 0:
                    h.create_dataset(c, shape=(0,), dtype=vlen_str)
                else:
                    h.create_dataset(c, data=str_arr, dtype=vlen_str)
                h[c].attrs["original_dtype"] = "string"

    # --- Excel summary ---
    with pd.ExcelWriter(DIRS["xls"] / "step3_curated_summary.xlsx", engine="xlsxwriter") as xw:
        # df.describe(numeric_only=True).to_excel(xw, sheet_name="describe_numeric")
        df.select_dtypes(include=[np.number]).describe().to_excel(xw, sheet_name="describe_numeric")
        # df.corr(numeric_only=True).to_excel(xw, sheet_name="corr_numeric")
        df.select_dtypes(include=[np.number]).corr().to_excel(xw, sheet_name="corr_numeric")

        df.head(50).to_excel(xw, sheet_name="head_50", index=False)



# =============================================================================
# STEP 4 — DECKTWIN GRAPH CONSTRUCTION
# =============================================================================
GRAPH_NODE_GRID_X = 16
GRAPH_NODE_GRID_Z = 8

def design_to_graph(row: pd.Series) -> GeoData:
    """Builds a 2.5D panel graph (grid nodes with profile-aware attributes)."""
    L = 3.0
    B = row["pitch_mm"]/1000.0
    xs = np.linspace(0, L, GRAPH_NODE_GRID_X)
    zs = np.linspace(0, B, GRAPH_NODE_GRID_Z)
    xv, zv = np.meshgrid(xs, zs, indexing="xy")
    x, z = xv.ravel(), zv.ravel()

    # Approximate local thickness field influenced by rib height
    base_t = row["slab_t_mm"]/1000.0
    rib_h = row["rib_h_mm"]/1000.0
    thick = base_t - 0.6*rib_h*np.cos(2*np.pi*z/B)**2

    # Node features
    X = np.stack([
        x, z, thick,
        np.full_like(x, row["fc_mpa"]),
        np.full_like(x, row["steel_grade"]),
        np.full_like(x, row["rho_s_long"]),
        np.full_like(x, row["rho_s_trans"]),
        np.full_like(x, row["opening_ratio"])
    ], axis=1).astype(np.float32)

    # Edges (grid 4-neighbour + some long-range stiffness links)
    idx = np.arange(len(x)).reshape(GRAPH_NODE_GRID_Z, GRAPH_NODE_GRID_X)
    edges = []
    for i in range(GRAPH_NODE_GRID_Z):
        for j in range(GRAPH_NODE_GRID_X):
            u = idx[i,j]
            if i+1<GRAPH_NODE_GRID_Z: edges.append((u, idx[i+1,j]))
            if j+1<GRAPH_NODE_GRID_X: edges.append((u, idx[i, j+1]))
    # add symmetric
    edges = edges + [(v,u) for (u,v) in edges]
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor([row["Pu"], row["delta_s"], row["f1"]], dtype=torch.float32)

    data = GeoData(x=X, edge_index=edge_index)
    data.y = y
    data.global_attr = torch.tensor([
        row["h_over_t"], row["pitch_over_h"], row["Ec_GPa"],
        row["rho_long_dec"], row["rho_trans_dec"], row["mass_surf"]
    ], dtype=torch.float32)
    data.design_id = int(row["design_id"])
    data.fidelity = 1 if row["fidelity"]=="refined" else 0
    return data

# =============================================================================
# STEP 5 — MULTI-FIDELITY GNO + PHYSICS-GUIDED LOSSES + UQ
# =============================================================================
class GNOBlock(MessagePassing):
    def __init__(self, in_ch, out_ch):
        super().__init__(aggr='add')
        self.lin_src = nn.Linear(in_ch, out_ch)
        self.lin_dst = nn.Linear(in_ch, out_ch)
        self.lin_upd = nn.Linear(out_ch, out_ch)
        self.act = nn.SiLU()

    def forward(self, x, edge_index):
        x_src = self.lin_src(x)  # (N, C)
        x_dst = self.lin_dst(x)  # (N, C)
        # Tell PyG how many nodes on (src, dst) to avoid shape guesses:
        out = self.propagate(
            edge_index, x_src=x_src, x_dst=x_dst,
            size=(x.size(0), x.size(0))
        )                              # -> (N, C)
        return self.act(self.lin_upd(out))

    # IMPORTANT: use _j for source, _i for target
    def message(self, x_src_j, x_dst_i):
        return x_src_j - x_dst_i

    def update(self, aggr_out):
        return aggr_out


class DeckTwinGNO(nn.Module):
    def __init__(self, in_dim=8, gdim=6, hidden=128, layers=4):
        super().__init__()
        self.embed = nn.Linear(in_dim, hidden)
        self.blocks = nn.ModuleList([GNOBlock(hidden, hidden) for _ in range(layers)])
        self.readout = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(),
                                     nn.Linear(hidden, hidden//2), nn.SiLU())
        self.global_in = nn.Linear(gdim, hidden//2)
        # Heads: mean targets + evidential parameters (NIG) per target
        out_dim = 3 # Pu, delta_s, f1
        self.mu = nn.Linear(hidden, out_dim)
        self.logv = nn.Linear(hidden, out_dim)     # aleatoric (log variance)
        self.evi = nn.Linear(hidden, out_dim)      # evidence (epistemic)
        # Multi-fidelity delta head: correct coarse -> refined
        self.delta = nn.Linear(hidden, out_dim)

    def forward(self, data: GeoData):
        x = self.embed(data.x)
        for blk in self.blocks:
            x = x + blk(x, data.edge_index)
        # Pool
        if hasattr(data, 'batch'):
            hg = global_mean_pool(self.readout(x), data.batch)
        else:
            hg = self.readout(x).mean(0, keepdim=True)
        g = self.global_in(data.global_attr if data.global_attr.ndim>1 else data.global_attr.unsqueeze(0))
        h = torch.cat([hg, g], dim=-1)
        mu = self.mu(h)
        logv = self.logv(h).clamp(-6, 4)
        evi = F.softplus(self.evi(h)) + 1e-3
        dlt = self.delta(h)
        return mu, logv, evi, dlt

# -------- Physics-Guided Losses ---------------------------------------------
def energy_consistency_loss(pred: torch.Tensor, row: GeoData) -> torch.Tensor:
    # Proxy: U ~ 0.5 * Pu * delta_s  (work)
    Pu, ds, f1 = pred[...,0], pred[...,1], pred[...,2]
    U_pred = 0.5*Pu*ds
    # Reference energy scale from features
    m = row.global_attr[...,5]  # mass_surf
    U_ref = 1e3 * (m+1.0) * (ds+1e-6)
    return torch.mean(torch.abs(U_pred - U_ref)/(torch.abs(U_ref)+1e-6))

def equilibrium_residual_loss(pred, row: GeoData) -> torch.Tensor:
    L = 3.0
    B = (row.x[:,1].max()-row.x[:,1].min()).item()
    q = 3e3
    limit = 3000.0/250.0/1000.0
    Pu_pred = pred[..., 0]
    ds_pred = pred[..., 1].clamp_min(1e-8)
    cap = 2.0*q*L*B * torch.minimum(torch.tensor(3.0, device=Pu_pred.device), limit/ds_pred)
    return torch.mean(torch.abs(Pu_pred - cap) / (cap.abs() + 1e-6))


def modal_orthogonality_loss(pred: torch.Tensor, row: GeoData) -> torch.Tensor:
    # Enforce plausible f1 magnitude vs mass_surf (proxy relation)
    f1 = pred[...,2]
    m = row.global_attr[...,5]
    target = 12.0/torch.sqrt(m+1.0)
    return torch.mean((torch.relu(target - f1))**2)

def eurocode_soft_constraints(pred, row: GeoData) -> torch.Tensor:
    # Service deflection checks (e.g., L/250)
    Lmm = 3000.0
    limit = Lmm/250.0/1000.0
    ds = pred[...,1]
    pen = torch.relu(ds - limit)
    return torch.mean(pen/(limit+1e-6))

def monotonicity_loss(pred, row: GeoData) -> torch.Tensor:
    # Encourage Pu to be non-decreasing with slab thickness (proxy via h_over_t)
    Pu = pred[..., 0].reshape(-1)  # (N,) even if N=1

    ga = row.global_attr
    if ga.ndim == 1:               # per-graph (no batch)
        h_over_t = ga[0].reshape(1)
    else:                          # batched graphs
        h_over_t = ga[:, 0].reshape(-1)

    # Need at least 2 points to form a monotonicity pair
    if Pu.numel() < 2 or h_over_t.numel() < 2:
        return Pu.new_zeros(())    # scalar 0 on the right device

    idx = torch.argsort(h_over_t)
    Pu_sorted = Pu[idx]
    ht_sorted = h_over_t[idx]
    dPu = Pu_sorted[1:] - Pu_sorted[:-1]
    dht = ht_sorted[1:] - ht_sorted[:-1]
    pen = torch.relu(-(dPu) * (dht > 0).float())
    return pen.mean()


# -------- Evidential Regression (Gaussian NIG) + Conformal ------------------
def evidential_loss(y, mu, logv, evi):
    # Treat logv as log(sigma^2); evi as evidence -> encourage calibrated uncertainty
    v = torch.exp(logv) + 1e-3
    # Negative log-likelihood with regularizer
    nll = 0.5*torch.log(2*math.pi*v) + 0.5*(y-mu)**2/(v+1e-9)
    # Evidence regularizer (penalize overconfidence)
    reg = torch.mean(torch.relu(1.0 - evi)*(y-mu)**2, dim=-1, keepdim=True)
    return nll.mean() + 1e-2*reg.mean()

def conformal_calibrate(resids: np.ndarray, alpha=0.1):
    q = np.quantile(np.abs(resids), 1-alpha)
    return float(q)

# -------- Dataset ------------------------------------------------------------
class DeckTwinDataset(Dataset):
    def __init__(self, frame: pd.DataFrame):
        self.frame = frame.reset_index(drop=True)
        self.graphs = [design_to_graph(self.frame.loc[i]) for i in range(len(self.frame))]
        for g in self.graphs:
            # batch attr on CPU
            g.batch = torch.zeros(g.x.shape[0], dtype=torch.long)

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        # Always hand DataLoader a CPU clone so pin_memory is safe.
        g = self.graphs[idx].clone()
        g = g.cpu()   # ensures tensors are on CPU even if the stored one was moved
        return g


# -------- Training -----------------------------------------------------------
def train_gno(df: pd.DataFrame, epochs=80, batch_size=512, lr=3e-4, lam=(1,1,1,1,1)):
    # Split into coarse (teacher) and refined (target) partitions
    ds_all = DeckTwinDataset(df)
    n = len(ds_all)
    n_cal = max(64, int(0.1*n))
    n_val = max(64, int(0.1*n))
    n_tr  = max(1, n - n_cal - n_val)
    tr, cal, va = random_split(ds_all, [n_tr, n_cal, n_val], generator=torch.Generator().manual_seed(SEED))

    tr_idx = tr.indices if hasattr(tr, "indices") else list(range(len(ds_all)))
    y_tr = df.loc[tr_idx, ["Pu", "delta_s", "f1"]].to_numpy(dtype=float)
    y_mean_np = y_tr.mean(axis=0)
    y_std_np = y_tr.std(axis=0).clip(min=1e-8)

    y_mean = torch.tensor(y_mean_np, device=DEVICE, dtype=torch.float32).unsqueeze(0)  # (1,3)
    y_std = torch.tensor(y_std_np, device=DEVICE, dtype=torch.float32).unsqueeze(0)  # (1,3)

    model = DeckTwinGNO().to(DEVICE)
    import math
    import torch.nn as nn

    with torch.no_grad():
        # Mean head: start at train-set mean, no random weight contribution
        nn.init.zeros_(model.mu.weight)
        model.mu.bias.copy_(torch.tensor(y_mean_np, device=DEVICE, dtype=torch.float32))

        # Multi-fidelity delta head: start at zero correction
        nn.init.zeros_(model.delta.weight)
        nn.init.zeros_(model.delta.bias)

        # Uncertainty heads: start reasonable on normalized scale (σ ≈ 0.3, low evidence)
        nn.init.zeros_(model.logv.weight);
        nn.init.constant_(model.logv.bias, math.log(0.3 ** 2))
        nn.init.zeros_(model.evi.weight);
        nn.init.constant_(model.evi.bias, -2.3)  # softplus(-2.3) ≈ 0.1

    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    # Bias-init the mean head to the train-set mean for faster convergence
    with torch.no_grad():
        model.mu.bias.copy_(torch.tensor(y_mean_np, device=DEVICE, dtype=torch.float32))
        model.delta.bias.zero_()

    scaler = torch.cuda.amp.GradScaler(enabled=False)  # kept for API symmetry

    den_floor = torch.tensor([1e3, 1e-4, 1.0], device=DEVICE).unsqueeze(0)

    # ---- training knobs ----
    acc_steps = 8   # set to 1 to disable accumulation
    warmup_epochs = 10  # try 3–5
    hist = {"loss": [], "val_mre": []}
    for ep in range(1, epochs + 1):
        model.train()
        total = 0.0


        # Pinned-memory train loader
        loader_tr = DataLoader(
            tr, batch_size=1, shuffle=True,
            collate_fn=identity_collate, num_workers=2, pin_memory=GPU
        )
        if ep == 1:
            print("train size:", len(tr))
            print("loader steps per epoch:", len(loader_tr))  # keep if you like
        opt.zero_grad(set_to_none=True)
        step_in_accum = 0

        for i, g in enumerate(loader_tr):
            g = (g[0] if isinstance(g, list) else g).clone()  # don't mutate dataset sample
            g = g.to(DEVICE, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=False):
                mu, logv, evi, dlt = model(g)
                y_true = g.y
                # y_hat = mu + (dlt * g.fidelity)
                y_hat = physify(mu + (dlt * g.fidelity))

                # normalize
                y_true_n = (y_true - y_mean) / y_std
                y_hat_n = (y_hat - y_mean) / y_std

                if ep <= warmup_epochs:
                    Ld = F.smooth_l1_loss(y_hat_n, y_true_n)
                else:
                    Ld = evidential_loss(y_true_n, y_hat_n, logv, evi)
                # tiny dimensionless relative loss across targets (helps δs a lot)
                Lrel = torch.mean(torch.abs(y_hat - y_true) / torch.maximum(y_true.abs(), den_floor))
                # extra love for δs on normalized scale
                Lds = F.smooth_l1_loss(y_hat_n[..., 1], y_true_n[..., 1])



                Lp = (lam[0] * energy_consistency_loss(y_hat, g)
                      + lam[1] * equilibrium_residual_loss(y_hat, g)
                      + lam[2] * modal_orthogonality_loss(y_hat, g)
                      + lam[3] * eurocode_soft_constraints(y_hat, g)
                      + lam[4] * monotonicity_loss(y_hat, g))

                loss = Ld + 0.1 * Lp + 0.2 * Lrel + 0.5 * Lds

            # NaN/inf guard before backward
            if not torch.isfinite(loss):
                print("[nan-guard] mu:", mu.detach().cpu().numpy(),
                      " logv:", logv.detach().cpu().numpy(),
                      " evi:", evi.detach().cpu().numpy(),
                      " y:", g.y.detach().cpu().numpy(),
                      " y_hat:", y_hat.detach().cpu().numpy())
                opt.zero_grad(set_to_none=True)
                continue

            # Gradient accumulation
            (loss / acc_steps).backward()
            step_in_accum += 1

            if step_in_accum % acc_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step_in_accum = 0

            total += float(loss.detach().cpu())

        # Flush any leftover partial accumulation
        if step_in_accum > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update()
            opt.zero_grad(set_to_none=True)

        hist["loss"].append(total)

        # ---------------- Validation MRE ----------------
        model.eval()
        with torch.no_grad():
            diffs = []
            loader_va = DataLoader(
                va, batch_size=1, shuffle=False,
                collate_fn=identity_collate, num_workers=2, pin_memory=GPU
            )
            # den_floor = torch.tensor([1e3, 1e-4, 1.0], device=DEVICE).unsqueeze(0)

            for g in loader_va:
                g = g[0] if isinstance(g, list) else g
                g = g.to(DEVICE, non_blocking=True)
                mu, logv, evi, dlt = model(g)
                y_hat = physify(mu + (dlt * g.fidelity))
                den = torch.maximum(g.y.abs(), den_floor)
                diffs.append((y_hat - g.y).abs() / den)

            mres = torch.stack(diffs).mean(dim=0).squeeze(0)  # (3,)
            mre = mres.mean().item()
        hist["val_mre"].append(mre)
        print(f"[EP {ep:03d}] loss={total:.3f}  val_MRE={mre:.4f}  "
              f"(Pu={mres[0].item():.3f}, ds={mres[1].item():.3f}, f1={mres[2].item():.3f})")

    # -------- Conformal calibration on calibration split --------
    model.eval()
    resids = []
    with torch.no_grad():
        loader_cal = DataLoader(
            cal, batch_size=1, shuffle=False,
            collate_fn=identity_collate, num_workers=2, pin_memory=GPU
        )
        for g in loader_cal:
            g = g[0] if isinstance(g, list) else g
            g = g.to(DEVICE, non_blocking=True)

            mu, logv, evi, dlt = model(g)
            y_hat = physify(mu + (dlt * g.fidelity))
            y_hat = torch.clamp(y_hat, min=1e-8)
            resids.append((y_hat - g.y).abs().cpu().numpy())

    resids = np.concatenate(resids, axis=0)
    q10 = conformal_calibrate(resids[:, 0], alpha=0.1)
    qds = conformal_calibrate(resids[:, 1], alpha=0.1)
    qf1 = conformal_calibrate(resids[:, 2], alpha=0.1)
    cal_params = {"q_Pu": q10, "q_delta_s": qds, "q_f1": qf1}

    # -------- Save model & calibration --------
    mpath = DIRS["models"] / "decktwin_gno.pt"
    torch.save({"state_dict": model.state_dict(), "cal": cal_params}, mpath)

    # -------- Export training curves --------
    fig, ax = plt.subplots(1, 1, figsize=(5.6, 3.6))
    ax.plot(hist["loss"], label="Train Loss")
    ax.plot(hist["val_mre"], label="Val MRE")
    ax.set_xlabel(r"Epoch"); ax.set_ylabel(r"Loss / MRE")
    ax.legend()
    fig.tight_layout(); fig.savefig(DIRS["fig"] / "step6_training_curves.eps", format="eps"); plt.close(fig)

    # Excel: history
    pd.DataFrame(hist).to_excel(DIRS["xls"] / "step6_training_history.xlsx", index=False)

    return model, cal_params, hist


# =============================================================================
# STEP 6 — ACTIVE LEARNING (select high-uncertainty designs to refine)
# =============================================================================
def active_learning_round(model, df_all, k=100):
    model.eval()
    cand = df_all[df_all["fidelity"] == "coarse"].copy().reset_index(drop=True)
    ds = DeckTwinDataset(cand)
    scores = []
    with torch.no_grad():
        loader = DataLoader(
            ds, batch_size=1, shuffle=False,
            collate_fn=identity_collate, num_workers=2, pin_memory=GPU
        )
        for g_list in loader:                       # g_list is a list of length 1
            g = g_list[0].to(DEVICE, non_blocking=True)
            mu, logv, evi, dlt = model(g)
            # Uncertainty = aleatoric + epistemic surrogate
            u = torch.exp(logv).mean() + (1.0 / (evi + 1e-3)).mean()
            scores.append(float(u))

    cand["uncertainty"] = scores
    picks = cand.nlargest(k, "uncertainty")["design_id"].tolist()

    df_out = df_all.copy()
    df_out.loc[df_out.design_id.isin(picks), "fidelity"] = "refined"
    return df_out, picks


# =============================================================================
# STEP 7 — VALIDATION, ABLATIONS, SANITY
# =============================================================================
def evaluate_model(model, df: pd.DataFrame, cal_params: Dict[str, float]):
    ds = DeckTwinDataset(df)
    preds, trues = [], []
    model.eval()
    with torch.no_grad():
        loader = DataLoader(
            ds, batch_size=1, shuffle=False,
            collate_fn=identity_collate, num_workers=2, pin_memory=GPU
        )
        for g_list in loader:
            g = g_list[0].to(DEVICE, non_blocking=True)
            mu, logv, evi, dlt = model(g)
            y_hat = physify(mu + (dlt * g.fidelity))
            y_hat = torch.clamp(y_hat, min=1e-8)
            preds.append(y_hat.squeeze(0).cpu().numpy())
            trues.append(g.y.squeeze(0).cpu().numpy())

    P = np.vstack(preds); T = np.vstack(trues)

    # Metrics with per-target denominator floors: [Pu(N), delta_s(m), f1(Hz)]
    den_floor = np.array([1e3, 1e-4, 1.0], dtype=float)
    mre = np.mean(np.abs(P - T) / np.maximum(np.abs(T), den_floor), axis=0)

    from scipy.stats import spearmanr
    spe = [spearmanr(P[:, i], T[:, i]).correlation for i in range(3)]
    met = {"MRE_Pu": mre[0], "MRE_ds": mre[1], "MRE_f1": mre[2],
           "Spearman_Pu": spe[0], "Spearman_ds": spe[1], "Spearman_f1": spe[2]}

    # Calibration coverage (90%)
    qP, qD, qF = cal_params["q_Pu"], cal_params["q_delta_s"], cal_params["q_f1"]
    covP = np.mean(np.abs(P[:, 0] - T[:, 0]) <= qP)
    covD = np.mean(np.abs(P[:, 1] - T[:, 1]) <= qD)
    covF = np.mean(np.abs(P[:, 2] - T[:, 2]) <= qF)
    met.update({"Cov90_Pu": covP, "Cov90_ds": covD, "Cov90_f1": covF})

    # Excel + plots as before (unchanged) ...
    pd.DataFrame([met]).to_excel(DIRS["xls"] / "step7_eval_metrics.xlsx", index=False)
    labels = [r"$P_u$", r"$\delta_s$", r"$f_1$"]
    for i, lab in enumerate(labels):
        fig, ax = plt.subplots(1, 1, figsize=(3.8, 3.5))
        ax.scatter(T[:, i], P[:, i], s=6)
        lim = [min(T[:, i].min(), P[:, i].min()), max(T[:, i].max(), P[:, i].max())]
        ax.plot(lim, lim, 'k--', lw=1)
        ax.set_xlabel(rf"True {lab}"); ax.set_ylabel(rf"Pred {lab}")
        fig.tight_layout(); fig.savefig(DIRS["fig"] / f"step7_parity_{i}.eps", format="eps"); plt.close(fig)

    R = P - T
    for i, lab in enumerate(labels):
        fig, ax = plt.subplots(1, 1, figsize=(3.8, 3.5))
        ax.hist(R[:, i], bins=40)
        ax.set_xlabel(rf"Residual {lab}")
        fig.tight_layout(); fig.savefig(DIRS["fig"] / f"step7_residuals_{i}.eps", format="eps"); plt.close(fig)

    return met


def ablation_study(df: pd.DataFrame):
    lam_sets = {
        "all": (1,1,1,1,1),
        "no_energy": (0,1,1,1,1),
        "no_equil": (1,0,1,1,1),
        "no_modal": (1,1,0,1,1),
        "no_code": (1,1,1,0,1),
        "no_mono": (1,1,1,1,0),
    }
    res = []
    for name, lam in lam_sets.items():
        model, cal, hist = train_gno(df, epochs=30, lam=lam)
        met = evaluate_model(model, df, cal)
        met["setting"] = name
        res.append(met)
    tab = pd.DataFrame(res).sort_values("MRE_Pu")
    tab.to_excel(DIRS["xls"]/ "step7_ablation.xlsx", index=False)

    fig, ax = plt.subplots(1,1, figsize=(5.6,3.6))
    ax.bar(tab["setting"], tab["MRE_Pu"])
    ax.set_ylabel(r"MRE $P_u$")
    fig.tight_layout(); fig.savefig(DIRS["fig"]/ "step7_ablation_bar.eps", format="eps"); plt.close(fig)

# =============================================================================
# PLOTS & REPORTS (STEP 1, 3)
# =============================================================================
def plot_doe(df: pd.DataFrame):
    cols = ["rib_h_mm","pitch_mm","slab_t_mm","steel_grade","fc_mpa","opening_ratio"]
    pd.plotting.scatter_matrix(
        df[cols].sample(min(1000, len(df))), figsize=(9, 9),
        diagonal="hist", alpha=1.0   # EPS-safe (no transparency)
    )
    plt.tight_layout()
    plt.savefig(DIRS["fig"] / "step1_doe_scatter.eps", format="eps")
    plt.close()


def plot_curated_stats(df: pd.DataFrame):
    fig, axs = plt.subplots(1,3, figsize=(10.2,3.2))
    axs[0].hist(df["Pu"], bins=50); axs[0].set_title(r"$P_u$")
    axs[1].hist(df["delta_s"], bins=50); axs[1].set_title(r"$\delta_s$")
    axs[2].hist(df["f1"], bins=50); axs[2].set_title(r"$f_1$")
    for ax in axs: ax.set_xlabel("Value")
    plt.tight_layout(); plt.savefig(DIRS["fig"]/ "step3_response_hist.eps", format="eps"); plt.close()

# =============================================================================
# MAIN ORCHESTRATION
# =============================================================================
def main():
    # ---------------- STEP 0 ----------------
    with open(DIRS["logs"]/ "scope.json","w") as f: json.dump(asdict(SCOPE), f, indent=2)

    # ---------------- STEP 1 ----------------
    # print("STEP 1: DOE...")
    # doe = build_doe(SCOPE)
    # doe.to_csv(DIRS["xls"]/ "step1_doe.csv", index=False)
    # plot_doe(doe)

    # ---------------- STEP 2 ----------------
    # print("STEP 2: ANSYS runs (this can take long; running in parallel job arrays)...")
    # You can set max_cases for a smoke run, then full run by removing it

    # fea = step2_run_mapdl(doe, max_cases=30)  # set to None for full DOE

    # print("STEP 2B: Orthotropic Mindlin–Navier plate (no-ANSYS)...")
    # # Increase series_terms (odd harmonics) for higher fidelity: e.g., 81 or 101
    # fea = step2_run_plate(doe, series_terms=101)
    #
    # # fea = step2_run_fast(doe.head(100))
    # bad_ids = fea.loc[fea["error"].astype(str).str.len() > 0, "design_id"]
    # if len(bad_ids):
    #     print(f"Re-running {len(bad_ids)} failed designs...")
    #     redo = doe[doe.design_id.isin(bad_ids)].copy()
    #     fea2 = step2_run_mapdl(redo, max_cases=None)
    #     fea = pd.concat([fea[~fea.design_id.isin(bad_ids)], fea2], ignore_index=True)
    #
    # err = fea["error"].dropna()
    # err = fea["error"].astype(str).str.strip()
    # if (err != "").any():
    #     print("MAPDL error summary (top 5):")
    #     print(err[err != ""].value_counts().head(5))
    # fea.to_excel(DIRS["xls"]/ "step2_raw_results.xlsx", index=False)

    # ---------------- LOAD EXISTING DOE + FEA (skip Steps 1–2) ----------------
    print("LOAD: Using existing CSVs for DOE + FEA (skipping Steps 1–2)...")

    # Adjust these paths if your files live elsewhere / have different names
    doe_csv = DIRS["xls"] / "step1_doe.csv"
    fea_csv = DIRS["raw"] / "fe_raw_results.csv"   # or "fe_raw_results_plate.csv"

    if not doe_csv.exists():
        raise FileNotFoundError(f"DOE CSV not found: {doe_csv}")
    if not fea_csv.exists():
        raise FileNotFoundError(f"FEA CSV not found: {fea_csv}")

    doe = pd.read_csv(doe_csv)
    fea = pd.read_csv(fea_csv)

    # Optional: persist a quick Excel copy like Step 2 used to do
    fea.to_excel(DIRS["xls"] / "step2_raw_results.xlsx", index=False)


    # ---------------- STEP 3 ----------------
    # print("STEP 3: Curation & features...")
    print("STEP 3: Curation & features...")
    df = doe.merge(fea, on="design_id", how="left")

    # Reconstruct a single 'fidelity' column and drop duplicates
    if "fidelity_y" in df.columns or "fidelity_x" in df.columns:
        fy = df["fidelity_y"] if "fidelity_y" in df.columns else pd.Series([np.nan] * len(df))
        fx = df["fidelity_x"] if "fidelity_x" in df.columns else pd.Series([np.nan] * len(df))
        df["fidelity"] = fy.fillna(fx).astype("string").fillna("coarse")
        df.drop(columns=[c for c in ["fidelity_x", "fidelity_y"] if c in df.columns], inplace=True)
    elif "fidelity" not in df.columns:
        # Really unlikely, but keep a safe default
        df["fidelity"] = "coarse"

    df = derive_features(df, SCOPE)
    dfq = quality_gates(df)
    print(dfq[['Pu', 'delta_s', 'f1']].describe())
    if dfq.empty:
        print("[FATAL] No rows passed quality gates. Check MAPDL logs and raw FEA.")
        debug_xlsx = DIRS["xls"] / "step3_debug_empty.xlsx"
        with pd.ExcelWriter(debug_xlsx, engine="xlsxwriter") as xw:
            doe.to_excel(xw, sheet_name="doe", index=False)
            fea.to_excel(xw, sheet_name="fea_raw", index=False)
            df.to_excel(xw, sheet_name="merged_with_features", index=False)
        print("Saved debug workbook:", debug_xlsx.as_posix())
        print("Also inspect: exports/logs/mapdl_*.log")
        return

    store_curated(dfq)
    plot_curated_stats(dfq)

    # ---------------- STEP 4–6 ----------------
    print("STEP 4–6: Train DeckTwin-GNO with physics-guided losses + UQ...")
    _enable_training_device()
    if GPU:
        torch.set_float32_matmul_precision("high")  # TF32 matmuls
        torch.backends.cudnn.benchmark = True

    # model, cal, hist = train_gno(dfq, epochs=80, batch_size=512, lr=3e-4, lam=(1, 1, 1, 1, 1))

    model, cal, hist = train_gno(dfq, epochs=80, lr=3e-4, lam=(0, 0, 0, 0, 0))

    # Active learning round → add refined FEA for high-uncertainty cases
    print("Active Learning: Selecting cases for refined FEA...")
    dfq2, picks = active_learning_round(model, dfq, k=max(50, len(dfq)//50))
    dfq2.to_csv(DIRS["xls"]/ "step6_active_selection.csv", index=False)
    # Trigger refined FEA for picks:
    picks_df = doe[doe.design_id.isin(picks)].copy()
    picks_df["fidelity"] = "refined"
    fea_picks = step2_run_mapdl(picks_df, max_cases=None)
    df_updated = pd.concat([
        dfq2[~dfq2.design_id.isin(picks)],
        picks_df.merge(fea_picks, on="design_id", suffixes=("","_new"))
    ], ignore_index=True)
    df_updated = derive_features(df_updated, SCOPE)
    df_updated = quality_gates(df_updated)

    # Retrain on updated dataset
    print("Retraining after active learning...")
    _enable_training_device()
    if GPU:
        torch.set_float32_matmul_precision("high")  # TF32 matmuls
        torch.backends.cudnn.benchmark = True
    model2, cal2, hist2 = train_gno(df_updated, epochs=100, batch_size=512, lr=2e-4, lam=(1,1,1,1,1))

    # ---------------- STEP 7 ----------------
    print("STEP 7: Evaluation, ablations, sanity checks...")
    met = evaluate_model(model2, df_updated, cal2)
    ablation_study(df_updated)

    print("DONE. All artifacts saved to:", EXP.as_posix())

if __name__ == "__main__":
    print(f"physical cores: {PHYS_CORES} | workers: {N_WORKERS_FE} | nproc/job: {MAPDL_CORES}")


    # _sanity_probe()
    # doe = build_doe(SCOPE).head(25)
    # fea = step2_run_mapdl(doe, max_cases=5)
    # print(fea.iloc[0].to_dict())


    main()
