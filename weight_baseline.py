"""Candidate group-preserving expert maps from router and SwiGLU weights (no interpolation)."""
import argparse
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
from scipy.spatial.distance import cdist

from pilot import MODELS, REPAIRED_MODELS, group_assignment
from probe_embeddings import load_rows


def layer_features(directory, layer, input_basis, sketch):
    """input_basis maps reference directions into this model's residual basis."""
    path, = directory.glob("*.safetensors")
    cfg = json.loads((directory / "config.json").read_text())
    prefix = f"model.layers.{layer}."
    grams = []
    with safe_open(str(path), framework="pt", device="cpu") as f:
        def get(name):
            return f.get_tensor(prefix + name).float().numpy()

        gain = get("post_attention_layernorm.weight")
        router = get("mlp.gate.weight").astype(np.float64) * gain
        router = np.column_stack((router @ input_basis, get("mlp.gate.expert_bias")))
        output_sketch = input_basis @ sketch
        input_sketch = gain[:, None] * output_sketch
        for i in range(cfg["num_experts"]):
            expert = f"mlp.experts.{i}."
            parts = []
            for projection in ("gate_proj", "up_proj", "down_proj"):
                w = get(expert + projection + ".weight")
                z = w.T @ output_sketch if projection == "down_proj" else w @ input_sketch
                parts.append((z.T @ z).ravel())
            grams.append(np.concatenate(parts))
    return router, np.stack(grams), cfg["n_group"]


def main():
    import torch
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--layers", type=int, nargs="+", default=[2], choices=range(1, 16))
    parser.add_argument("--rank", type=int, default=32, choices=range(1, 2049), metavar="R")
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--repaired", action="store_true", help="Use the repaired checkpoint pair")
    args = parser.parse_args()
    models = REPAIRED_MODELS if args.repaired else MODELS
    rng = np.random.default_rng(args.seed)
    base, alpha = (args.root / name for name in models)
    ids = rng.permutation(np.arange(256, 32000))[:8192]
    cross = load_rows(alpha, ids).T @ load_rows(base, ids)
    u, _, vt = np.linalg.svd(cross, full_matrices=False)
    rotation = u @ vt
    identity = np.eye(len(rotation), dtype=np.float32)
    sketch, _ = np.linalg.qr(rng.normal(size=(len(rotation), args.rank)).astype(np.float32))
    report = dict(models=models, seed=args.seed, rank=args.rank, direction="alpha_index_to_base_index",
                  residual_basis="embedding_procrustes_8192", layers={})
    for layer in args.layers:
        left, left_grams, groups = layer_features(alpha, layer, rotation, sketch)
        right, right_grams, other_groups = layer_features(base, layer, identity, sketch)
        if groups != other_groups:
            raise ValueError("Different group structure")
        maps = {}
        for name, a, b in (("router", left, right), ("expert_gram", left_grams, right_grams)):
            cost = cdist(a, b)
            match = group_assignment(-cost, groups)
            maps[name] = dict(mapping=match.tolist(),
                              constant_cost_rows=int(np.sum(np.ptp(cost, axis=1) == 0)))
        maps["agreement_fraction"] = float(np.mean(np.array(maps["router"]["mapping"])
                                                   == maps["expert_gram"]["mapping"]))
        report["layers"][layer] = maps
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
