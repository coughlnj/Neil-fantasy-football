"""Where the heavy array work runs: NumPy on the processor, or CuPy on an NVIDIA
graphics card.

`ffsim --gpu <command>` (or the environment variable FFSIM_DEVICE=gpu) grades lineups
on the card. CuPy has to be installed for the card's CUDA version, for example
`pip install cupy-cuda12x`. `ffsim gpu-check` checks that the card gives the same
answers as the processor.

On the processor, grading uses every core (FFSIM_THREADS sets how many).
"""
from __future__ import annotations

import os

import numpy as np

_device = os.environ.get("FFSIM_DEVICE", "cpu").strip().lower() or "cpu"


def use(device: str) -> None:
    """Run the heavy array work on "cpu" or "gpu" from now on."""
    global _device
    device = device.strip().lower()
    if device not in ("cpu", "gpu"):
        raise ValueError(f"unknown device {device!r}: use 'cpu' or 'gpu'")
    if device == "gpu":
        _cupy()
    _device = device


def device() -> str:
    return _device


def xp():
    """The array module to compute with: numpy, or cupy on the graphics card."""
    return _cupy() if _device == "gpu" else np


def threads() -> int:
    """How many processor threads grading may use."""
    try:
        wanted = int(os.environ.get("FFSIM_THREADS", "0"))
    except ValueError:
        wanted = 0
    return max(1, wanted or (os.cpu_count() or 1))


def to_host(array) -> np.ndarray:
    """A NumPy copy of an array that may live on the graphics card."""
    if isinstance(array, np.ndarray):
        return array
    get = getattr(array, "get", None)
    return get() if callable(get) else np.asarray(array)


def _cupy():
    try:
        import cupy
    except ImportError as err:
        raise SystemExit("Running on the graphics card needs CuPy built for its CUDA version, for example "
                         "'pip install cupy-cuda12x' (see https://docs.cupy.dev/en/stable/install.html).") from err
    try:
        count = cupy.cuda.runtime.getDeviceCount()
    except Exception as err:      # no driver, or the driver is too old for this CuPy
        raise SystemExit(f"CuPy is installed but cannot reach an NVIDIA graphics card: {err}") from err
    if count == 0:
        raise SystemExit("CuPy is installed but found no NVIDIA graphics card.")
    return cupy


def check(slates: int = 2000, log=print) -> bool:
    """Grade a made-up slate the size of a large-field contest on the processor and on the
    graphics card, and compare the answers and the time taken. Returns True when they agree."""
    import time

    from .contest import Contest, generated_payouts
    from .roi import evaluate

    cupy = _cupy()
    props = cupy.cuda.runtime.getDeviceProperties(0)
    name = props["name"].decode() if isinstance(props["name"], bytes) else props["name"]
    free, total = cupy.cuda.runtime.memGetInfo()
    log(f"Graphics card: {name}, {total / 2**30:.1f} GB ({free / 2**30:.1f} GB free); CuPy {cupy.__version__}, "
        f"CUDA runtime {cupy.cuda.runtime.runtimeGetVersion()}")

    rng = np.random.default_rng(0)
    n_players, n_field = 300, 118_849
    scores = rng.gamma(2.0, 6.0, size=(n_players, slates)).astype(np.float32)
    fields = [np.sort(np.argsort(rng.random((n_field, n_players)), axis=1)[:, :9], axis=1) for _ in range(2)]
    candidates = np.vstack([fields[0][:2500], np.sort(np.argsort(rng.random((2500, n_players)), axis=1)[:, :9], axis=1)])
    contest = Contest("check", 5.0, n_field + 1, generated_payouts(5.0, n_field + 1))

    before = device()
    try:
        use("cpu")
        start = time.time()
        cpu, cpu_pay = evaluate(candidates, fields, scores, contest, keep_payouts=True)
        cpu_time = time.time() - start
        use("gpu")
        evaluate(candidates[:50], fields, scores[:, :50], contest)          # first use compiles the card's code
        start = time.time()
        gpu, gpu_pay = evaluate(candidates, fields, scores, contest, keep_payouts=True)
        gpu_time = time.time() - start
    finally:
        use(before)

    gap = float(np.max(np.abs(cpu.to_numpy(float) - gpu.to_numpy(float))))
    pay_gap = float(np.max(np.abs(cpu_pay - gpu_pay)))
    same = gap < 1e-6 and pay_gap < 1e-3
    log(f"Graded {len(candidates):,} lineups against 2 fields of {n_field:,} over {slates:,} slates: "
        f"processor ({threads()} threads) {cpu_time:.1f}s, graphics card {gpu_time:.1f}s.")
    log(("Same answers on both" if same else "The answers DIFFER") +
        f" (largest difference in any figure {gap:.2g}, in any prize {pay_gap:.2g}).")
    return same
