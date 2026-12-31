"""Rebuild the pre-clearance hit list using the palms numerical mesh test."""
import csv
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "landmarks"))
import geometry


def scan(pose):
    for i, (joints, yaw, hands) in enumerate(zip(pose["J"], pose["yaw"], pose["hands"])):
        parts = geometry.get(joints, yaw, hands)
        for label, a, b, *_ in geometry.hits(parts):
            yield i, label, a, b


if __name__ == "__main__":
    with np.load(HERE.parent / "with-rays.npz", allow_pickle=False) as data:
        pose = {name: data[name] for name in ("J", "yaw", "hands")}
    with (HERE / "rays-hits.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(("frame", "class", "part1", "part2"))
        writer.writerows(scan(pose))
