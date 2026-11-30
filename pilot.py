"""Recover planted symmetries in dense and MoE components of local Poziomka checkpoints."""
import argparse
import csv
import json
import os
import socket
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

MODELS = ("Poziomka-Baza-2026-09-05", "poziomka_5_2309_4_iter35200-alpha")
REPAIRED_MODELS = (MODELS[0] + "-routing-fixed", MODELS[1] + "-router-repaired")
MIDTRAIN_MODEL = "Poziomka-Baza-Midtrain2B-2026-11-30"
COMPONENTS = ("dense", "router", "expert", "shared")


def selected_gpus(indices):
    """Resolve physical nvidia-smi indices before importing torch or starting workers."""
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"], text=True
    )
    devices = {int(index): uuid.strip() for index, uuid in csv.reader(rows.splitlines())}
    if len(indices) != len(set(indices)) or any(i not in devices for i in indices):
        raise ValueError(f"Expected unique indices among {sorted(devices)}")
    if socket.gethostname().split(".")[0].lower() == "rigga" and 0 in indices:
        raise ValueError("Physical GPU 0 on rigga is excluded pending repair")
    uuids = [devices[i] for i in indices]
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        allowed = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
        if not set(uuids).issubset(allowed):
            raise ValueError("With an inherited CUDA mask, supply allowed full UUIDs in CUDA_VISIBLE_DEVICES")
    return uuids


def assign(scores):
    return linear_sum_assignment(scores, maximize=True)[1]


def group_assignment(scores, groups):
    width = len(scores) // groups
    inner = np.empty((groups, groups, width), dtype=int)
    quality = np.empty((groups, groups))
    for a in range(groups):
        for b in range(groups):
            block = scores[a*width:(a+1)*width, b*width:(b+1)*width]
            inner[a, b] = assign(block)
            quality[a, b] = block[np.arange(width), inner[a, b]].sum()
    partners = assign(quality)
    return np.concatenate([b * width + inner[a, b] for a, b in enumerate(partners)])


def standardized(x):
    import torch.nn.functional as F
    return F.normalize(x - x.mean(dim=0), dim=0)


def routing(scores, config, *, legacy_top_two=False):
    import torch
    groups = config["n_group"]
    grouped = scores.reshape(len(scores), groups, -1)
    group_score_k = 2 if legacy_top_two else config["num_experts_per_tok"] // config["topk_group"]
    group_scores = grouped.topk(group_score_k).values.sum(dim=-1)
    group_k = config["topk_group"]
    group_order = group_scores.sort(descending=True).values
    group_margin = group_order[:, group_k - 1] - group_order[:, group_k]
    selected = group_scores.topk(group_k).indices
    mask = torch.zeros_like(group_scores, dtype=torch.bool).scatter_(1, selected, True)
    masked = grouped.masked_fill(~mask.unsqueeze(-1), -torch.inf).flatten(1)
    k = config["num_experts_per_tok"]
    indices = masked.topk(k).indices
    # When all eligible experts are selected there is no expert-level boundary.
    if k == group_k * grouped.shape[-1]:
        tied_experts = torch.zeros_like(group_margin, dtype=torch.bool)
    else:
        ordered = masked.topk(k + 1).values
        tied_experts = ordered[:, k - 1] == ordered[:, k]
    return indices, (group_margin == 0), tied_experts


def pilot_task(directory, component, device, args):
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open

    cfg = json.loads((directory / "config.json").read_text())
    path, = directory.glob("*.safetensors")
    layer = 0 if component == "dense" else args.layer
    prefix = f"model.layers.{layer}"
    rng = np.random.default_rng(args.seed)
    dtype = torch.float32
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with safe_open(str(path), framework="pt", device="cpu") as file:
        def weight(name):
            return file.get_tensor(name).to(device=device, dtype=dtype)

        # Isolated module probes. Both copies receive corresponding normalized inputs.
        size = cfg["hidden_size"]
        ids = rng.choice(cfg["vocab_size"], args.fit + args.heldout, replace=False)
        emb = file.get_slice("model.word_embeddings.weight")
        # Sorted contiguous runs avoid loading the entire embedding table onto the GPU.
        sorted_ids = np.sort(ids)
        runs = np.split(sorted_ids, np.flatnonzero(np.diff(sorted_ids) != 1) + 1)
        rows = torch.cat([emb[int(run[0]):int(run[-1])+1] for run in runs])
        x = rows[np.searchsorted(sorted_ids, ids)].to(device=device, dtype=dtype)
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + cfg["rms_norm_eps"])
        gamma = weight(prefix + ".post_attention_layernorm.weight")
        # x_rot = x @ R; folding the norm gain makes every input projection W_rot = W diag(gamma) R.
        generator = torch.Generator(device=device).manual_seed(args.seed)
        rotation = torch.linalg.qr(torch.randn(size, size, device=device, generator=generator)).Q
        x_rot = x @ rotation
        diagnostics = {}
        if component == "router":
            w = weight(prefix + ".mlp.gate.weight")
            bias = weight(prefix + ".mlp.gate.expert_bias")
            groups = cfg["n_group"]
            width = len(w) // groups
            perm = np.concatenate([g*width + rng.permutation(width) for g in rng.permutation(groups)])
            a = F.linear(x * gamma, w).sigmoid() + bias
            b = F.linear(x_rot, ((w * gamma) @ rotation)[perm]).sigmoid() + bias[perm]
            perm_device = torch.as_tensor(perm, device=device)
            legacy = directory.name == MODELS[0]
            original, tied_groups, tied_experts = routing(a, cfg, legacy_top_two=legacy)
            transformed_ids, _, _ = routing(b, cfg, legacy_top_two=legacy)
            active_a = original.sort().values
            active_b = perm_device[transformed_ids].sort().values
            diagnostics = dict(weight_abs_max=w.abs().max().item(),
                               group_boundary_tie_fraction=tied_groups.float().mean().item(),
                               expert_boundary_tie_fraction=tied_experts.float().mean().item())
            output_error = (b - a[:, perm]).abs().max().item()
            route_agreement = (active_a == active_b).all(dim=1).float().mean().item()
        else:
            mlp = {"dense": ".mlp", "expert": f".mlp.experts.{args.expert}",
                   "shared": ".mlp.shared_experts"}[component]
            gate, up, down = [weight(prefix + mlp + "." + key + ".weight")
                              for key in ("gate_proj", "up_proj", "down_proj")]
            perm = rng.permutation(len(gate))
            a = F.silu(F.linear(x * gamma, gate)) * F.linear(x * gamma, up)
            gate_rot = ((gate * gamma) @ rotation)[perm]
            up_rot = ((up * gamma) @ rotation)[perm]
            b = F.silu(F.linear(x_rot, gate_rot)) * F.linear(x_rot, up_rot)
            reference = F.linear(a, down) @ rotation
            transformed = F.linear(b, rotation.T @ down[:, perm])
            output_error = ((transformed-reference).norm() / reference.norm()).item()
            route_agreement = None

    n = args.fit
    # Rows of scores are transformed units, columns are original units.
    scores = (standardized(b[:n]).T @ standardized(a[:n])).cpu().numpy()
    recovered = group_assignment(scores, cfg["n_group"]) if component == "router" else assign(scores)
    held_a, held_b = standardized(a[n:, recovered]), standardized(b[n:])
    correlation = (held_a * held_b).sum(0).mean().item()
    control = (held_a.roll(1, dims=0) * held_b).sum(0).mean().item()
    return dict(**diagnostics, model=directory.name, component=component, layer=layer,
                expert=args.expert if component == "expert" else None,
                recovered_fraction=float(np.mean(recovered == perm)),
                heldout_correlation=correlation, shifted_token_control=control,
                max_score_error=output_error if component == "router" else None,
                relative_output_error=output_error if component != "router" else None,
                routing_set_agreement=route_agreement, elapsed_seconds=time.perf_counter()-start,
                peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated() if device.type == "cuda" else None)


def worker(uuid, jobs, args):
    if uuid:
        os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    import torch
    device = torch.device("cuda:0" if uuid else "cpu")
    torch.set_num_threads(args.cpu_threads)
    with torch.inference_mode():
        return [dict(gpu_uuid=uuid, device=torch.cuda.get_device_name() if uuid else "cpu",
                     **pilot_task(args.root / model, part, device, args)) for model, part in jobs]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    devices = parser.add_mutually_exclusive_group(required=True)
    devices.add_argument("--gpus", type=int, nargs="+", metavar="N", help="Physical nvidia-smi indices")
    devices.add_argument("--cpu", action="store_true")
    parser.add_argument("--model", choices=MODELS + REPAIRED_MODELS + (MIDTRAIN_MODEL,), help="Default: run both checkpoints")
    parser.add_argument("--repaired", action="store_true", help="Use the repaired checkpoint pair")
    parser.add_argument("--fit", type=int, default=256)
    parser.add_argument("--heldout", type=int, default=128)
    parser.add_argument("--layer", type=int, default=1, choices=range(1, 16))
    parser.add_argument("--expert", type=int, default=0, choices=range(128))
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--cpu-threads", type=int, default=2)
    args = parser.parse_args()
    if min(args.fit, args.heldout) < 3 or args.fit + args.heldout > 32000 or args.cpu_threads < 1:
        parser.error("Invalid sample size or CPU thread count")
    if args.gpus and len(args.gpus) > 8:
        parser.error("Use 1 to 8 GPUs")
    models = REPAIRED_MODELS if args.repaired else MODELS
    if args.model:
        if args.repaired and args.model not in REPAIRED_MODELS:
            parser.error("--repaired conflicts with the selected original model")
        models = (args.model,)
    jobs = [(m, part) for m in models for part in COMPONENTS]
    uuids = selected_gpus(args.gpus) if args.gpus else [None]
    uuids = uuids[:len(jobs)]
    with ProcessPoolExecutor(len(uuids), mp_context=get_context("spawn")) as pool:
        futures = [pool.submit(worker, uuid, jobs[i::len(uuids)], args) for i, uuid in enumerate(uuids)]
        results = [row for future in futures for row in future.result()]
    print(json.dumps(dict(seed=args.seed, fit=args.fit, heldout=args.heldout, results=results), indent=2, allow_nan=False))
    failed = any(row["recovered_fraction"] != 1 or row["heldout_correlation"] < 0.999
                 or (row["relative_output_error"] or 0) > 1e-4
                 or (row["max_score_error"] or 0) > 1e-4
                 or (row["routing_set_agreement"] is not None and row["routing_set_agreement"] < 0.99)
                 for row in results)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
