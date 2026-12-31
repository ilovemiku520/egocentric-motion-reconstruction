"""Private clip annotations. Set POSE_ANNOTATIONS to an absolute path outside the repository."""
import os
from pathlib import Path

import numpy as np


def read_annotations(filename, width, min_rows=2, repeated=False):
    folder = os.environ.get("POSE_ANNOTATIONS")
    if not folder or not Path(folder).is_absolute():
        raise RuntimeError(f"Set POSE_ANNOTATIONS to the absolute path of a private directory containing {filename}")
    data = np.loadtxt(Path(folder) / filename, delimiter=",", dtype=float, ndmin=2)
    if data.shape[1] != width or len(data) < min_rows or not np.isfinite(data).all():
        raise ValueError(f"{filename} requires {width} finite numeric columns and at least {min_rows} rows")
    indices = data[:, 0]
    if np.any(indices < 0) or np.any(indices != np.floor(indices)):
        raise ValueError(f"{filename} needs nonnegative, integer frame indices")
    if np.any(np.diff(indices) < (0 if repeated else 1)):
        raise ValueError(f"{filename} contains out-of-order or conflicting frame indices")
    return data


def read_toes():
    rows = read_annotations("toes.csv", 3, min_rows=1, repeated=True)
    if np.any(rows != np.floor(rows)) or np.any(rows < 0):
        raise ValueError("toes.csv needs nonnegative integer coordinates")
    return [tuple(map(int, row)) for row in rows]
