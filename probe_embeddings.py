"""Measure held-out embedding alignment between two Poziomka checkpoints."""
import argparse
import json
import struct
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


from pilot import MODELS, REPAIRED_MODELS


def load_rows(directory, ids):
    path, = directory.glob("*.safetensors")
    with path.open("rb") as stream:
        size, = struct.unpack("<Q", stream.read(8))
        tensor = json.loads(stream.read(size))["model.word_embeddings.weight"]
    if tensor["dtype"] != "BF16" or tensor["shape"] != [32000, 2048]:
        raise ValueError("Expected Poziomka BF16 embeddings of shape (32000, 2048)")
    raw = np.memmap(path, mode="r", dtype="<u2", shape=tuple(tensor["shape"]),
                    offset=8 + size + tensor["data_offsets"][0])
    rows = (raw[ids].astype("<u4") << 16).view("<f4")
    return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--repaired", action="store_true", help="Use the repaired checkpoint pair")
    args = parser.parse_args()
    models = REPAIRED_MODELS if args.repaired else MODELS
    ids = np.random.default_rng(37).permutation(np.arange(256, 32000))[:10240]
    base = load_rows(args.root / models[0], ids)
    alpha = load_rows(args.root / models[1], ids)
    cross = alpha[:8192].T @ base[:8192]
    u, _, vt = np.linalg.svd(cross, full_matrices=False)
    reference = base[8192:]
    raw = alpha[8192:]
    aligned = raw @ (u @ vt)
    # Rows of cross.T are target coordinates, columns are source coordinates.
    target, plain = linear_sum_assignment(cross.T, maximize=True)
    target, signed = linear_sum_assignment(np.abs(cross.T), maximize=True)
    signs = np.where(cross[signed, target] >= 0, 1, -1)
    for label, rows in [("raw", raw), ("permutation", raw[:, plain]),
                        ("signed_permutation", raw[:, signed] * signs), ("aligned", aligned),
                        ("shifted_control", np.roll(aligned, 1, axis=0))]:
        print(f"{label} {np.sum(rows * reference, axis=1).mean():.5f}")


if __name__ == "__main__":
    main()
