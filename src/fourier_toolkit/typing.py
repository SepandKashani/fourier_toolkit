# This module defines types used throughout the codebase.

import collections.abc as cabc
import importlib
import typing as typ

import jaxtyping as jt
import numpy as np

__all__ = [
    "ArrayC",
    "ArrayNameSpace",
    "ArrayR",
    "ArrayRC",
    "BroadcastableC",
    "BroadcastableI",
    "BroadcastableR",
    "DType",
    "TupleC",
    "TupleI",
    "TupleR",
]


# Array NameSpace ==============================================================
@typ.runtime_checkable
class ArrayNameSpace(typ.Protocol):
    """
    Object that has all the array API functions in it.
    """

    # For typing purposes, we limit ourselves to a subset of the array API.

    def __array_namespace_info__(self) -> typ.Any: ...


# Data Types ===================================================================
DType = jt.Shaped

# Array Types ==================================================================
Array = np.ndarray
try:
    cp = importlib.import_module("cupy")
    Array = Array | cp.ndarray
except ModuleNotFoundError:
    pass
try:
    torch = importlib.import_module("torch")
    Array = Array | torch.Tensor
except ModuleNotFoundError:
    pass
try:
    jax = importlib.import_module("jax")
    Array = Array | jax.Array
except ModuleNotFoundError:
    pass


ArrayR = typ.Union[
    jt.Float32[Array, "..."],
    jt.Float64[Array, "..."],
]
"""
Array-API-compatible array of dtype float[32,64].
"""

ArrayC = typ.Union[
    jt.Complex64[Array, "..."],
    jt.Complex128[Array, "..."],
]
"""
Array-API-compatible array of dtype complex[64,128].
"""

ArrayRC = typ.Union[
    ArrayR,
    ArrayC,
]
"""
Array-API-compatible array of dtype (float[32,64], complex[64,128]).
"""

TupleI = tuple[int, ...]
TupleR = tuple[float, ...]
TupleC = tuple[complex, ...]
BroadcastableI = int | cabc.Sequence[int]
BroadcastableR = float | cabc.Sequence[float]
BroadcastableC = complex | cabc.Sequence[complex]
