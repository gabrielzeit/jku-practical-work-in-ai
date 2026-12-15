"""XFoil simulator wrapper with parallel execution, timeout, and failure logging."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from airfoil_ml.sim.base import BaseSimulator, SimulationCase, SimulationResult


def _parse_polar_file(polar_path: Path) -> tuple[float, float, float] | None:
    """Parse CL, CD, CM from an XFoil polar file. Returns None if no data row exists."""
    if not polar_path.exists():
        return None
    for line in polar_path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("---") or stripped[0].isalpha():
            continue
        parts = stripped.split()
        if len(parts) >= 5:
            try:
                cl = float(parts[1])
                cd = float(parts[2])
                cm = float(parts[4])
                return cl, cd, cm
            except ValueError:
                continue
    return None


def _parse_cp_file(cp_path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """Parse (x, Cp) arrays from an XFoil CPWR file."""
    if not cp_path.exists():
        return None
    xs: list[float] = []
    cps: list[float] = []
    for line in cp_path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split()
        if len(parts) >= 2:
            try:
                xs.append(float(parts[0]))
                cps.append(float(parts[1]))
            except ValueError:
                continue
    if len(xs) < 10:
        return None
    return np.asarray(xs, dtype=np.float64), np.asarray(cps, dtype=np.float64)


def _interpolate_cp_to_coords(
    coords: np.ndarray, cp_x: np.ndarray, cp_val: np.ndarray
) -> np.ndarray:
    """Interpolate XFoil surface Cp onto target Selig-ordered airfoil coordinates."""
    le_src = int(np.argmin(cp_x))
    le_dst = int(np.argmin(coords[:, 0]))

    # Upper surface: TE -> LE (x decreasing, reverse for np.interp)
    xu_src = cp_x[: le_src + 1][::-1]
    cpu_src = cp_val[: le_src + 1][::-1]
    xu_dst = coords[: le_dst + 1, 0]
    cpu_dst = np.interp(xu_dst, xu_src, cpu_src)

    # Lower surface: LE -> TE (x increasing)
    xl_src = cp_x[le_src:]
    cpl_src = cp_val[le_src:]
    xl_dst = coords[le_dst + 1 :, 0]
    cpl_dst = np.interp(xl_dst, xl_src, cpl_src)

    return np.concatenate([cpu_dst, cpl_dst]).astype(np.float32)


class XFoilSimulator(BaseSimulator):
    """Parallel XFoil wrapper with per-run timeout and structured failure logging."""

    def __init__(
        self,
        xfoil_bin: str = "xfoil",
        timeout_sec: float = 15.0,
        failure_log_path: str | Path | None = None,
    ) -> None:
        self.xfoil_bin = xfoil_bin
        self.timeout_sec = timeout_sec
        self.failure_log_path = Path(failure_log_path) if failure_log_path else None
        self._log_lock = threading.Lock()

    def _build_command(self) -> list[str]:
        """Build the subprocess command, using xvfb-run when headless on Linux."""
        if not os.environ.get("DISPLAY") and shutil.which("xvfb-run"):
            return ["xvfb-run", "-a", self.xfoil_bin]
        return [self.xfoil_bin]

    def _log_failure(self, result: SimulationResult) -> None:
        """Append a failed simulation record as JSONL."""
        if self.failure_log_path is None:
            return
        record = {
            "airfoil_id": result.airfoil_id,
            "alpha": result.alpha,
            "reynolds": result.reynolds,
            "mach": result.mach,
            "runtime_sec": result.runtime_sec,
            "error": result.error,
        }
        with self._log_lock:
            self.failure_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.failure_log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")

    def run_case(self, case: SimulationCase) -> SimulationResult:
        """Execute XFoil for a single (airfoil, alpha, Re, Mach) case."""
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="xfoil_") as tmpdir:
            tmp = Path(tmpdir)
            foil_path = tmp / "airfoil.dat"
            polar_path = tmp / "polar.txt"
            cp_path = tmp / "cp.txt"

            with foil_path.open("w", encoding="utf-8") as f:
                f.write(f"{case.airfoil_id}\n")
                for x, y in case.coords:
                    f.write(f" {x:11.7f} {y:11.7f}\n")

            script = "\n".join(
                [
                    f"LOAD {foil_path}",
                    "PANE",
                    "OPER",
                    f"VISC {case.reynolds:.6g}",
                    f"MACH {case.mach:.4f}",
                    "VPAR",
                    f"N {case.ncrit:.2f}",
                    "",
                    f"ITER {case.max_iter}",
                    "PACC",
                    str(polar_path),
                    "",
                    f"ALFA {case.alpha:.4f}",
                    f"CPWR {cp_path}",
                    "",
                    "QUIT",
                    "",
                ]
            )

            cmd = self._build_command()
            popen_kwargs: dict = {
                "stdin": subprocess.PIPE,
                "stdout": subprocess.PIPE,
                "stderr": subprocess.PIPE,
                "text": True,
            }
            if os.name == "posix":
                popen_kwargs["start_new_session"] = True

            proc = subprocess.Popen(cmd, **popen_kwargs)
            try:
                stdout, stderr = proc.communicate(input=script, timeout=self.timeout_sec)
            except subprocess.TimeoutExpired:
                if os.name == "posix":
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                else:
                    proc.kill()
                proc.communicate()
                res = SimulationResult(
                    airfoil_id=case.airfoil_id,
                    alpha=case.alpha,
                    reynolds=case.reynolds,
                    mach=case.mach,
                    converged=False,
                    cl=None,
                    cd=None,
                    cm=None,
                    cp=None,
                    runtime_sec=time.perf_counter() - t0,
                    error=f"Timeout after {self.timeout_sec}s",
                )
                self._log_failure(res)
                return res

            elapsed = time.perf_counter() - t0
            polar = _parse_polar_file(polar_path)
            cp_parsed = _parse_cp_file(cp_path)

            if polar is None or cp_parsed is None or "VISCAL:  Convergence failed" in stdout:
                err_msg = "Non-convergence or missing output"
                if proc.returncode != 0 and stderr.strip():
                    err_msg = f"Exit {proc.returncode}: {stderr.strip().splitlines()[-1]}"
                res = SimulationResult(
                    airfoil_id=case.airfoil_id,
                    alpha=case.alpha,
                    reynolds=case.reynolds,
                    mach=case.mach,
                    converged=False,
                    cl=None,
                    cd=None,
                    cm=None,
                    cp=None,
                    runtime_sec=elapsed,
                    error=err_msg,
                )
                self._log_failure(res)
                return res

            cl, cd, cm = polar
            cp_x, cp_val = cp_parsed
            cp_interp = _interpolate_cp_to_coords(case.coords, cp_x, cp_val)
            finite_ok = (
                np.isfinite(cl)
                and np.isfinite(cd)
                and np.isfinite(cm)
                and np.all(np.isfinite(cp_interp))
            )
            if not finite_ok:
                res = SimulationResult(
                    airfoil_id=case.airfoil_id,
                    alpha=case.alpha,
                    reynolds=case.reynolds,
                    mach=case.mach,
                    converged=False,
                    cl=None,
                    cd=None,
                    cm=None,
                    cp=None,
                    runtime_sec=elapsed,
                    error="Non-finite values in XFoil output",
                )
                self._log_failure(res)
                return res

            return SimulationResult(
                airfoil_id=case.airfoil_id,
                alpha=case.alpha,
                reynolds=case.reynolds,
                mach=case.mach,
                converged=True,
                cl=cl,
                cd=cd,
                cm=cm,
                cp=cp_interp,
                runtime_sec=elapsed,
            )

    def run_batch(
        self, cases: Sequence[SimulationCase], max_workers: int = 1
    ) -> list[SimulationResult]:
        """Run a batch of XFoil cases in parallel using a thread pool."""
        if max_workers <= 1 or len(cases) <= 1:
            return [self.run_case(c) for c in cases]
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            return list(pool.map(self.run_case, cases))
