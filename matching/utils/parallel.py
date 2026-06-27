# utils/parallel.py

from copy import copy

from joblib import Parallel, delayed
from tqdm.auto import tqdm


def _sequential_map(func, iterable, **parallel_kwargs):
    """Embarassingly parallel map."""
    results = map(func, iterable, **parallel_kwargs)
    if parallel_kwargs.get("progress", True):
        total = len(iterable) if hasattr(iterable, "__len__") else None
        results = tqdm(results, total=total)
    return list(results)


def _parallel_map(func, iterable, **parallel_kwargs):
    parallel_kwargs = {
        **dict(n_jobs=-1, verbose=(10 if parallel_kwargs.pop("progress", True) else 0)),
        **parallel_kwargs,
    }
    print(parallel_kwargs)
    return Parallel(**parallel_kwargs)(delayed(func)(arg) for arg in iterable)


def map(func, iterable, **parallel_kwargs):
    """Embarassingly parallel map."""
    parallel_kwargs = copy(parallel_kwargs)
    if parallel_kwargs.pop("parallel", True):
        return _parallel_map(func, iterable, **parallel_kwargs)
    else:
        return _sequential_map(func, iterable, **parallel_kwargs)


def _sequential_doublestarmap(func, iterable, **parallel_kwargs):
    results = (func(**kwargs) for kwargs in iterable)
    if parallel_kwargs.get("progress", True):
        total = len(iterable) if hasattr(iterable, "__len__") else None
        results = tqdm(results, total=total)
    return list(results)


def _parallel_doublestarmap(func, iterable, **parallel_kwargs):
    parallel_kwargs = {
        **dict(n_jobs=-1, verbose=(10 if parallel_kwargs.pop("progress", True) else 0)),
        **parallel_kwargs,
    }
    return Parallel(**parallel_kwargs)(delayed(func)(**kwargs) for kwargs in iterable)


def doublestarmap(func, iterable, **parallel_kwargs):
    """Embarassingly parallel map. Keyword args are passed to every call to func."""
    parallel_kwargs = copy(parallel_kwargs)
    if parallel_kwargs.pop("parallel", True):
        return _parallel_doublestarmap(func, iterable, **parallel_kwargs)
    else:
        return _sequential_doublestarmap(func, iterable, **parallel_kwargs)
