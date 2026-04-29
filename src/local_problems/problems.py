from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

import numpy as np


ArrayLike = np.ndarray | list[float] | tuple[float, ...]
BoundsMode = Literal["raise", "clip"]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LRGDR7_DIR = PROJECT_ROOT / "data" / "lrgdr7"


@contextmanager
def _pushd(path: Path):
    old_cwd = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old_cwd)


@dataclass
class BoundedProblem:
    """Small BO-friendly wrapper around an objective with box constraints."""

    name: str
    xmin: np.ndarray
    xmax: np.ndarray
    objective: Callable[[np.ndarray], float]
    bounds_mode: BoundsMode = "raise"

    def __post_init__(self) -> None:
        self.xmin = np.asarray(self.xmin, dtype=float)
        self.xmax = np.asarray(self.xmax, dtype=float)
        if self.xmin.shape != self.xmax.shape:
            raise ValueError("xmin and xmax must have the same shape")
        if np.any(self.xmin >= self.xmax):
            raise ValueError("Every lower bound must be strictly below its upper bound")

    @property
    def dim(self) -> int:
        return int(self.xmin.size)

    @property
    def bounds(self) -> np.ndarray:
        return np.vstack([self.xmin, self.xmax])

    def check_bounds(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if x.shape[-1] != self.dim:
            raise ValueError(f"{self.name} expects dimension {self.dim}, got {x.shape[-1]}")

        below = x < self.xmin
        above = x > self.xmax
        if not (np.any(below) or np.any(above)):
            return x

        if self.bounds_mode == "clip":
            return np.clip(x, self.xmin, self.xmax)

        bad = np.argwhere(below | above)
        first = tuple(int(i) for i in bad[0])
        value = x[first]
        coord = first[-1]
        raise ValueError(
            f"{self.name} input is outside bounds at coordinate {coord}: "
            f"{value} not in [{self.xmin[coord]}, {self.xmax[coord]}]"
        )

    def evaluate(self, x: ArrayLike) -> float | np.ndarray:
        x_arr = self.check_bounds(np.asarray(x, dtype=float))
        if x_arr.ndim == 1:
            return float(self.objective(x_arr))
        return np.array([self.objective(row) for row in x_arr], dtype=float)

    def __call__(self, x: ArrayLike) -> float | np.ndarray:
        return self.evaluate(x)

    def as_maximization(self, x: ArrayLike) -> float | np.ndarray:
        return -self.evaluate(x)


class CosmologicalConstantsProblem(BoundedProblem):
    """LRG DR7 cosmological constants problem.

    The underlying legacy code writes temporary ini files and runs binaries from
    data/lrgdr7, so calls are serialized and executed from that directory.
    """

    _lock = threading.Lock()

    def __init__(self, *, bounds_mode: BoundsMode = "raise"):
        func = _load_cosmology_function()
        self.raw_function = func
        super().__init__(
            name="cosmological_constants",
            xmin=np.array(func.xmin, dtype=float),
            xmax=np.array(func.xmax, dtype=float),
            objective=self._objective,
            bounds_mode=bounds_mode,
        )

    def _objective(self, x: np.ndarray) -> float:
        with self._lock:
            _ensure_cosmology_binaries()
            with _pushd(LRGDR7_DIR):
                return float(self.raw_function(x))


class RoverProblem(BoundedProblem):
    """200D open-loop rover controller objective."""

    def __init__(self, *, bounds_mode: BoundsMode = "raise"):
        super().__init__(
            name="rover",
            xmin=-3.0 * np.ones(200),
            xmax=3.0 * np.ones(200),
            objective=self._objective,
            bounds_mode=bounds_mode,
        )

    def _objective(self, x: np.ndarray) -> float:
        import torch

        u = torch.as_tensor(x, dtype=torch.float32)
        return float(_rover_objective_torch(u).item() / 1000.0)


class MapFittingProblem(BoundedProblem):
    """Josephson map-fitting objective from data/map fitting.ipynb."""

    TRUE_PARAMS = np.array(
        [530e-9, 620e-9, 780e-9, 1e-13, 5e-6, 3.5e10, 340.0, 400.0, 420.0],
        dtype=float,
    )

    def __init__(
        self,
        *,
        bounds_mode: BoundsMode = "raise",
        ni: int = 100,
        nc: int = 100,
        ppc: int = 100,
        use_gpu: bool = True,
    ):
        super().__init__(
            name="map_fitting",
            xmin=np.array([200e-9, 200e-9, 200e-9, 0.8e-13, 1e-6, 3e10, 100.0, 100.0, 100.0]),
            xmax=np.array([800e-9, 800e-9, 800e-9, 1.5e-13, 10e-6, 4e10, 800.0, 800.0, 800.0]),
            objective=self._objective,
            bounds_mode=bounds_mode,
        )
        self.ni = ni
        self.nc = nc
        self.ppc = ppc
        self.use_gpu = use_gpu
        self._simulator: _MapSimulator | None = None
        self._reference = None

    def _get_simulator(self) -> "_MapSimulator":
        if self._simulator is None:
            self._simulator = _MapSimulator(self.ni, self.nc, self.ppc, self.use_gpu)
        return self._simulator

    def _objective(self, x: np.ndarray) -> float:
        sim = self._get_simulator()
        if self._reference is None:
            self._reference = sim.newmap(self.TRUE_PARAMS)
        trial = sim.newmap(x)
        error = sim.norm(self._reference - trial)
        if not np.isfinite(error):
            return 1e30
        return error


def get_problem(
    name: Literal["cosmology", "cosmological_constants", "map", "map_fitting", "rover"],
    **kwargs,
) -> BoundedProblem:
    normalized = name.lower().replace("-", "_")
    if normalized in {"cosmology", "cosmological_constants"}:
        return CosmologicalConstantsProblem(**kwargs)
    if normalized in {"map", "map_fitting"}:
        return MapFittingProblem(**kwargs)
    if normalized == "rover":
        return RoverProblem(**kwargs)
    raise ValueError(f"Unknown problem: {name}")


def _load_cosmology_function():
    module_path = LRGDR7_DIR / "lrgdr7_func.py"
    spec = importlib.util.spec_from_file_location("lrgdr7_func", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.CosmologicalConstantsFunc()


def _cosmology_binary_suffixes() -> list[str]:
    system = platform.system().lower()
    machine = platform.machine().lower()
    if system == "darwin" and machine in {"x86_64", "amd64"}:
        return ["macos-x86_64"]
    if system == "darwin" and machine in {"arm64", "aarch64"}:
        return ["macos-arm64", "macos-x86_64"]
    if system == "linux" and machine in {"x86_64", "amd64"}:
        return ["linux-x86_64"]
    if system == "linux" and machine in {"arm64", "aarch64"}:
        return ["linux-arm64"]
    return [f"{system}-{machine}"]


def _ensure_cosmology_binaries() -> None:
    suffixes = _cosmology_binary_suffixes()
    for binary_name in ("camb", "getlrgdr7like"):
        target = LRGDR7_DIR / binary_name
        platform_binary = next(
            (
                LRGDR7_DIR / f"{binary_name}.{suffix}"
                for suffix in suffixes
                if (LRGDR7_DIR / f"{binary_name}.{suffix}").exists()
            ),
            None,
        )
        if platform_binary is None:
            raise RuntimeError(
                f"Missing cosmology binary for this platform. Looked for: "
                f"{', '.join(binary_name + '.' + suffix for suffix in suffixes)}. "
                "Build it from the Fortran sources or add the prebuilt executable "
                "with one of those names."
            )
        if not target.exists() or target.read_bytes() != platform_binary.read_bytes():
            shutil.copy2(platform_binary, target)
            target.chmod(target.stat().st_mode | 0o111)


def _rover_dynamics(u):
    import torch

    mass = 5.0
    step = 0.1
    horizon = 100
    eta = 1.0
    x0 = torch.tensor([5.0, 20.0, 0.0, 0.0], dtype=torch.float32)
    a = torch.tensor(
        [
            [1.0, 0.0, step, 0.0],
            [0.0, 1.0, 0.0, step],
            [0.0, 0.0, 1.0 - eta * step / mass, 0.0],
            [0.0, 0.0, 0.0, 1.0 - eta * step / mass],
        ],
        dtype=torch.float32,
    )
    b = torch.tensor([[0.0, 0.0], [0.0, 0.0], [step / mass, 0.0], [0.0, step / mass]], dtype=torch.float32)
    x = torch.zeros((horizon, 4), dtype=torch.float32)
    u = torch.reshape(u, (horizon, 2)).to(torch.float32)
    x[0] = x0
    for t in range(horizon - 1):
        x[t + 1] = a @ x[t] + b @ u[t]
    return x


def _rover_objective_torch(u):
    import torch

    x = _rover_dynamics(u)
    waypoints = torch.tensor(
        [[8.0, 15.0, 3.0, -4.0], [16.0, 7.0, 6.0, -4.0], [16.0, 12.0, -6.0, -4.0], [0.0, 0.0, 0.0, 0.0]],
        dtype=torch.float32,
    )
    waypoint_times = torch.tensor([10, 40, 70, 100]) - 1
    return torch.sum((x[waypoint_times] - waypoints) ** 2) + 1e-4 * torch.sum(u**2)


class _MapSimulator:
    def __init__(self, ni: int, nc: int, ppc: int, use_gpu: bool):
        import torch

        self.torch = torch
        self.ni = ni
        self.nc = nc
        self.ppc = ppc
        self.n = nc * ppc
        self.e = 1.6e-19
        self.hbar = 1.05e-34
        self.c_lead = 6e-12
        self.r_lead = 50.0
        self.i_max = 1e-6
        self.device = torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")
        self.current = self._make_current()

    def norm(self, value) -> float:
        return float(self.torch.linalg.norm(value).item())

    def _make_current(self):
        torch = self.torch
        current = torch.zeros((self.ni, self.ni, 6), device=self.device)
        il = torch.linspace(-self.i_max, self.i_max, self.ni, device=self.device)
        ir = torch.linspace(-self.i_max, self.i_max, self.ni, device=self.device)
        for i in range(self.ni):
            for j in range(self.ni):
                current[i, j, 4] = il[i]
                current[i, j, 5] = ir[j]
        return current

    def newmap(self, params: np.ndarray):
        torch = self.torch
        ic_l, ic_r, ic_t, cj, iac, omega, r_l, r_r, r_t = [float(v) for v in params]
        total_period = 2.0 * np.pi / omega
        dt = total_period / self.ppc
        phi_old = torch.zeros((self.ni, self.ni, 6), device=self.device)
        phi_new = torch.zeros_like(phi_old)
        phi_avg = torch.zeros_like(phi_old)
        times = np.arange(0, self.n * dt, dt)

        for k in range(1, self.n - 3 * self.ppc):
            phi_new[:] = self._rk4_step(phi_old, self.current, times[k - 1], dt, ic_l, ic_r, ic_t, cj, iac, omega, r_l, r_r, r_t)
            phi_old[:] = phi_new

        for k in range(self.n - 3 * self.ppc, self.n):
            phi_new[:] = self._rk4_step(phi_old, self.current, times[k - 1], dt, ic_l, ic_r, ic_t, cj, iac, omega, r_l, r_r, r_t)
            phi_old[:] = phi_new
            phi_avg[:] = phi_avg + phi_new

        return phi_avg[:, :, 2] / (3 * self.ppc * omega)

    def _rk4_step(self, phi, current, t, dt, ic_l, ic_r, ic_t, cj, iac, omega, r_l, r_r, r_t):
        k1 = self._a(phi, current, t, ic_l, ic_r, ic_t, cj, iac, omega, r_l, r_r, r_t)
        k2 = self._a(phi + k1 * dt / 2, current, t + dt / 2, ic_l, ic_r, ic_t, cj, iac, omega, r_l, r_r, r_t)
        k3 = self._a(phi + k2 * dt / 2, current, t + dt / 2, ic_l, ic_r, ic_t, cj, iac, omega, r_l, r_r, r_t)
        k4 = self._a(phi + k3 * dt, current, t + dt, ic_l, ic_r, ic_t, cj, iac, omega, r_l, r_r, r_t)
        return phi + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6

    def _a(self, psi, current, t, ic_l, ic_r, ic_t, cj, iac, omega, r_l, r_r, r_t):
        torch = self.torch
        u, inv_c_tensor = self._define_u(cj, r_l, r_r, r_t)
        temp1 = (inv_c_tensor @ self._cpr(psi, ic_l, ic_r, ic_t).unsqueeze(-1)).squeeze()
        temp2 = torch.cat([torch.zeros(self.ni, self.ni, 2, device=self.device), temp1], dim=-1)
        temp3 = torch.cat([temp2, torch.zeros(self.ni, self.ni, 2, device=self.device)], dim=-1)
        itemp = torch.zeros((self.ni, self.ni, 6), device=self.device)
        itemp[:, :, 4] = iac * np.cos(omega * t + 1)
        itemp[:, :, 5] = iac * np.cos(omega * t)
        return (u @ psi.unsqueeze(-1)).squeeze() - (2 * self.e / self.hbar) * temp3 + (1 / self.c_lead) * (current + itemp)

    def _cpr(self, psi, ic_l, ic_r, ic_t):
        torch = self.torch
        a = torch.zeros((self.ni, self.ni, 2), device=self.device)
        b = torch.zeros_like(a)
        c = torch.zeros_like(a)
        d = torch.zeros_like(a)
        a[:, :, 0] = psi[:, :, 0] - psi[:, :, 1]
        b[:, :, 1] = psi[:, :, 1] - psi[:, :, 0]
        c[:, :, 0] = psi[:, :, 0]
        d[:, :, 1] = psi[:, :, 1]
        return ic_l * torch.sin(c) + ic_t * torch.sin(a) + ic_r * torch.sin(d) + ic_t * torch.sin(b)

    def _define_u(self, cj, r_l, r_r, r_t):
        torch = self.torch
        g_l = 1.0 / r_l
        g_r = 1.0 / r_r
        g_t = 1.0 / r_t
        g_lead = 1.0 / self.r_lead
        c = torch.tensor([[2 * cj, -cj], [-cj, 2 * cj]], device=self.device)
        g = torch.tensor([[g_t + g_l, -g_t], [-g_t, g_t + g_r]], device=self.device)
        inv_c = torch.inverse(c)
        inv_cg = inv_c @ g
        inv_c_tensor = torch.zeros((1, 1, 2, 2), device=self.device)
        inv_c_tensor[:] = inv_c
        u = torch.zeros((1, 1, 6, 6), device=self.device)
        u[:] = torch.tensor(
            [
                [0, 0, 1, 0, 0, 0],
                [0, 0, 0, 1, 0, 0],
                [-0, -0, -g_lead * inv_c[0][0] - inv_cg[0][0], -g_lead * inv_c[0][1] - inv_cg[0][1], (g_lead * 2 * self.e / self.hbar) * inv_c[0][0], (g_lead * 2 * self.e / self.hbar) * inv_c[0][1]],
                [-0, -0, -g_lead * inv_c[1][0] - inv_cg[1][0], -g_lead * inv_c[1][1] - inv_cg[1][1], (g_lead * 2 * self.e / self.hbar) * inv_c[1][0], (g_lead * 2 * self.e / self.hbar) * inv_c[1][1]],
                [0, 0, (self.hbar * g_lead) / (2 * self.e * self.c_lead), 0, -g_lead / self.c_lead, 0],
                [0, 0, 0, (self.hbar * g_lead) / (2 * self.e * self.c_lead), 0, -g_lead / self.c_lead],
            ],
            device=self.device,
        )
        return u, inv_c_tensor
