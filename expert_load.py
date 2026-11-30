"""Count native MoE dispatches on paired, unpadded text windows."""
import argparse
import hashlib
import json
import os
import sys
from itertools import groupby, islice
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from pilot import MODELS, REPAIRED_MODELS, selected_gpus


def summarize(counts, tokens, k):
    counts = np.asarray(counts, dtype=np.int64)
    if counts.sum() != tokens * k or counts.max() > tokens:
        raise ValueError("Expert counts violate the per-token routing budget")
    mean = counts.mean()
    return dict(counts=counts.tolist(), expected_per_expert=float(mean),
                cv=float(counts.std() / mean), peak_over_mean=float(counts.max() / mean),
                unused=int((counts == 0).sum()), busiest_expert=int(counts.argmax()))


def batches(windows, batch_size):
    for _, group in groupby(windows, key=len):
        while batch := list(islice(group, batch_size)):
            yield batch


def measure(directory, windows, device, batch_size, router_weights=False, score_text=False):
    import torch
    from transformers import AutoModelForCausalLM

    lm, loading = AutoModelForCausalLM.from_pretrained(
        directory, local_files_only=True, trust_remote_code=True, dtype=torch.bfloat16,
        attn_implementation="eager", output_loading_info=True,
    )
    if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Incomplete checkpoint load: {loading}")
    model = lm.model.eval().to(device)
    head = lm.lm_head.eval().to(device) if score_text else None
    window_losses = []
    del lm
    cfg = model.config
    layers = range(cfg.first_k_dense_replace, cfg.num_hidden_layers)
    counts = np.zeros((len(layers), cfg.num_experts), dtype=np.int64)
    mass = np.zeros_like(counts, dtype=np.float64)
    squares = np.zeros_like(mass)
    zero_mass = np.zeros(len(layers), dtype=np.int64)
    examples = {}
    handles = []

    def observer(layer):
        row = layer - layers.start

        def observe(module, inputs, output):
            indices, weights, _ = output
            idx = indices.flatten().cpu().numpy()
            w = weights.cpu().numpy().astype(np.float64)
            totals = w.sum(axis=1)
            zero = totals == 0
            if not np.isfinite(w).all() or (w < 0).any() or not np.allclose(
                totals[~zero], cfg.routed_scaling_factor, rtol=1e-5
            ):
                raise ValueError(f"Invalid routing weights in {directory.name} layer {layer}")
            zero_mass[row] += zero.sum()
            mass[row] += np.bincount(idx, weights=w.ravel(), minlength=cfg.num_experts)
            squares[row] += np.bincount(idx, weights=np.square(w).ravel(), minlength=cfg.num_experts)
            if layer not in examples:
                pos = min(127, len(windows[0]) - 1)
                examples[layer] = dict(position=pos, token_id=windows[0][pos],
                                       experts=indices[pos].tolist(), weights=w[pos].tolist())
        return observe

    if router_weights:
        for layer in layers:
            handles.append(model.layers[layer].mlp.gate.register_forward_hook(observer(layer)))
    with torch.inference_mode():
        processed = 0
        for batch in batches(windows, batch_size):
            ids = torch.tensor(batch, device=device)
            result = model(ids, output_router_logits=True, use_cache=False)
            if not torch.isfinite(result.last_hidden_state).all():
                raise ValueError(f"Nonfinite contextual states in {directory.name}")
            for row, (_, selected) in zip(counts, result.router_logits, strict=True):
                if selected.shape != (*ids.shape, cfg.num_experts_per_tok):
                    raise ValueError(f"Unexpected routing shape {selected.shape}")
                row += torch.bincount(selected.flatten(), minlength=cfg.num_experts).cpu().numpy()
            if head is not None:
                logits = head(result.last_hidden_state[:, :-1]).float()
                losses = torch.nn.functional.cross_entropy(
                    logits.flatten(0, 1), ids[:, 1:].reshape(-1), reduction="none"
                ).view(ids.shape[0], ids.shape[1] - 1)
                window_losses.extend(losses.double().sum(dim=1).tolist())
                del logits, losses
            del result
            processed += len(batch)
            if processed % 100 < len(batch) or processed == len(windows):
                print(f"{directory.name}: {processed}/{len(windows)}", file=sys.stderr, flush=True)
    for handle in handles:
        handle.remove()
    return dict(counts=counts, mass=mass, squares=squares, zero=zero_mass,
                examples=examples, window_losses=window_losses)


def worker(uuid, root, windows, batch_size, router_weights, score_text, models):
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    os.environ["USE_TF"] = "0"
    return {name: measure(root / name, windows, "cuda:0", batch_size, router_weights, score_text) for name in models}


def main():
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("texts", nargs="+", type=Path, help="One UTF-8 document per file")
    parser.add_argument("--gpus", nargs="+", type=int, required=True, help="Physical nvidia-smi indices")
    parser.add_argument("--window", type=int, default=512, help="Reset context at this many tokens")
    parser.add_argument("--batch-size", type=int, default=1, help="Group equal-length windows without padding")
    parser.add_argument("--one-full-window", action="store_true",
                        help="Require every input file to encode to exactly one full window")
    parser.add_argument("--router-weights", action="store_true", help="Measure the native post-scaling routing coefficients")
    parser.add_argument("--score-text", action="store_true", help="Score next tokens within each window")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--model", help="Evaluate a single checkpoint directory under root")
    selection.add_argument("--repaired", action="store_true", help="Use the repaired checkpoint pair")
    args = parser.parse_args()
    models = REPAIRED_MODELS if args.repaired else MODELS
    if args.model:
        models = (args.model,)
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    configs = {name: json.loads((args.root / name / "config.json").read_text()) for name in models}
    if not 1 <= args.window <= min(c["max_position_embeddings"] for c in configs.values()):
        parser.error("Window must fit both models")
    if not 1 <= len(args.gpus) <= 8:
        parser.error("Select 1 to 8 GPUs")
    tokenizers = [args.root / name / "tokenizer.json" for name in models]
    if any(t.read_bytes() != tokenizers[0].read_bytes() for t in tokenizers[1:]):
        raise ValueError("Paired input requires identical tokenizers")
    tokenizer = Tokenizer.from_file(str(tokenizers[0]))
    windows, documents = [], []
    for path in args.texts:
        raw = path.read_bytes()
        ids = tokenizer.encode(raw.decode("utf-8"), add_special_tokens=False).ids
        if args.one_full_window and len(ids) != args.window:
            parser.error(f"{path} has {len(ids)} tokens, expected {args.window}")
        windows.extend(ids[i:i+args.window] for i in range(0, len(ids), args.window))
        documents.append(dict(file=path.name, sha256=hashlib.sha256(raw).hexdigest(), tokens=len(ids)))
    if not windows:
        parser.error("Corpus has no tokens")
    uuids = selected_gpus(args.gpus)[:len(windows)]
    with ProcessPoolExecutor(len(uuids), mp_context=get_context("spawn")) as pool:
        futures = [pool.submit(worker, uuid, args.root, windows[i::len(uuids)],
                               args.batch_size, args.router_weights, args.score_text, models)
                   for i, uuid in enumerate(uuids)]
        partials = [future.result() for future in futures]
    tokens = sum(map(len, windows))
    report = dict(batch_size=args.batch_size, documents=documents, tokens=tokens, window_size=args.window, windows=len(windows), models={})
    for name, cfg in configs.items():
        counts = sum(part[name]["counts"] for part in partials)
        k = cfg["num_experts_per_tok"]
        report["models"][name] = dict(top_k=k, shared_tokens_per_expert_per_moe_layer=tokens,
                                     layers={str(i): summarize(row, tokens, k)
                                             for i, row in enumerate(counts, cfg["first_k_dense_replace"])})
        if args.score_text:
            losses = np.empty(len(windows))
            for index, part in enumerate(partials):
                losses[index::len(partials)] = part[name]["window_losses"]
            targets = tokens - len(windows)
            if targets <= 0:
                parser.error("No next-token targets")
            nll = float(losses.sum() / targets)
            report["models"][name]["quality"] = dict(targets=targets, nll=nll, ppl=float(np.exp(nll)),
                                                     window_nll_sums=losses.tolist())
        if args.router_weights:
            model_stats = report["models"][name]
            model_stats["routed_scaling_factor"] = cfg["routed_scaling_factor"]
            mass = sum(part[name]["mass"] for part in partials)
            squares = sum(part[name]["squares"] for part in partials)
            zeros = sum(part[name]["zero"] for part in partials)
            for row, (layer, data) in enumerate(model_stats["layers"].items()):
                count = counts[row]
                mean = mass[row] / np.maximum(count, 1)
                variance = squares[row] / np.maximum(count, 1) - mean**2
                data.update(mean_when_selected=[v if c else None for v, c in zip(mean, count)],
                            std_when_selected=[float(max(v, 0)**0.5) if c else None
                                               for v, c in zip(variance, count)],
                            mean_per_token=(mass[row] / tokens).tolist(),
                            zero_mass_tokens=int(zeros[row]),
                            example=partials[0][name]["examples"][int(layer)])
            report["example_document"] = next(d["file"] for d in documents if d["tokens"])
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
