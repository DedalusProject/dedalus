"""Benchmarking tools."""

import time
import numpy as np
import array_api_compat
try:
    from cupyx.profiler import benchmark as benchmark_cupy
except ImportError:
    benchmark_cupy = None


class BenchmarkResult:
    """Mock of cupy benchmark result class."""

    def __init__(self, name, cpu_times):
        self.name = name
        self.cpu_times = np.asarray(cpu_times)
        self.gpu_times = np.empty((0, len(cpu_times)))

    def __str__(self):
        t = self.cpu_times * 1e6
        return (
            f"{self.name:20s}: "
            f"CPU: {t.mean():9.3f} us "
            f"+/- {t.std():6.3f} "
            f"(min: {t.min():9.3f} / "
            f"max: {t.max():9.3f}) us"
        )

    __repr__ = __str__


def benchmark_host(func, args=(), kwargs=None, n_repeat=10000, *, name=None, n_warmup=10, max_duration=float("inf")):
    """
    Benchmark a CPU function using wall-clock timings. CPU-only replacement for cupyx.profiler.benchmark.

    Parameters
    ----------
    func : callable
        Function to benchmark.
    args : tuple, optional
        Positional arguments passed to func.
    kwargs : dict, optional
        Keyword arguments passed to func.
    n_repeat : int, optional
        Maximum number of timed repetitions.
    name : str, optional
        Benchmark name. Defaults to func.__name__.
    n_warmup : int, optional
        Number of untimed warmup repetitions.
    max_duration : float, optional
        Maximum benchmarking duration in seconds, excluding warmup.

    Returns
    -------
    BenchmarkResult
        Benchmark results containing CPU execution times in seconds and an empty GPU timing array.
    """
    if kwargs is None:
        kwargs = {}
    if name is None:
        name = func.__name__
    # Warmup
    for _ in range(n_warmup):
        func(*args, **kwargs)
    # Timing
    times = []
    start = time.perf_counter()
    for _ in range(n_repeat):
        t0 = time.perf_counter()
        func(*args, **kwargs)
        t1 = time.perf_counter()
        times.append(t1 - t0)
        if t1 - start >= max_duration:
            break
    return BenchmarkResult(name, times)


def benchmark(array_namespace, func, args=(), kwargs=None, n_repeat=10000, *, name=None, n_warmup=10, max_duration=float("inf")):
    """
    Benchmark a function using wall-clock timings.

    Parameters
    ----------
    array_namespace : module
        Array namespace (e.g., numpy, cupy).
    func : callable
        Function to benchmark.
    args : tuple, optional
        Positional arguments passed to func.
    kwargs : dict, optional
        Keyword arguments passed to func.
    n_repeat : int, optional
        Maximum number of timed repetitions.
    name : str, optional
        Benchmark name. Defaults to func.__name__.
    n_warmup : int, optional
        Number of untimed warmup repetitions.
    max_duration : float, optional
        Maximum benchmarking duration in seconds, excluding warmup.

    Returns
    -------
    BenchmarkResult
        Benchmark results containing CPU execution times in seconds and an empty GPU timing array if using benchmark_host.
    """
    if kwargs is None:
        kwargs = {}
    if array_api_compat.is_numpy_namespace(array_namespace):
        result = benchmark_host(func, args=args, kwargs=kwargs, n_repeat=n_repeat, name=name, n_warmup=n_warmup, max_duration=max_duration)
        times = result.cpu_times
    elif array_api_compat.is_cupy_namespace(array_namespace):
        result = benchmark_cupy(func, args=args, kwargs=kwargs, n_repeat=n_repeat, name=name, n_warmup=n_warmup, max_duration=max_duration)
        times = result.gpu_times
    else:
        raise ValueError(f"Unsupported array namespace: {array_namespace.__name__}")
    return result, times
