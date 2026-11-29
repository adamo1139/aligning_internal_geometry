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

from pilot import MODELS, selected_gpus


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


def measure(directory, windows, device, batch_size):
    import torch
    from transformers import AutoModelForCausalLM

    lm, loading = AutoModelForCausalLM.from_pretrained(
        directory, local_files_only=True, trust_remote_code=True, dtype=torch.bfloat16,
        attn_implementation="eager", output_loading_info=True,
    )
    if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Incomplete checkpoint load: {loading}")
    model = lm.model.eval().to(device)
    del lm
    cfg = model.config
    layers = range(cfg.first_k_dense_replace, cfg.num_hidden_layers)
    counts = np.zeros((len(layers), cfg.num_experts), dtype=np.int64)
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
            del result
            processed += len(batch)
            if processed % 100 < len(batch) or processed == len(windows):
                print(f"{directory.name}: {processed}/{len(windows)}", file=sys.stderr, flush=True)
    return counts


def worker(uuid, root, windows, batch_size):
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    os.environ["USE_TF"] = "0"
    return {name: measure(root / name, windows, "cuda:0", batch_size) for name in MODELS}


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
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    configs = {name: json.loads((args.root / name / "config.json").read_text()) for name in MODELS}
    if not 1 <= args.window <= min(c["max_position_embeddings"] for c in configs.values()):
        parser.error("Window must fit both models")
    if not 1 <= len(args.gpus) <= 8:
        parser.error("Select 1 to 8 GPUs")
    tokenizers = [args.root / name / "tokenizer.json" for name in MODELS]
    if tokenizers[0].read_bytes() != tokenizers[1].read_bytes():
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
        futures = [pool.submit(worker, uuid, args.root, windows[i::len(uuids)], args.batch_size)
                   for i, uuid in enumerate(uuids)]
        partials = [future.result() for future in futures]
    tokens = sum(map(len, windows))
    report = dict(batch_size=args.batch_size, documents=documents, tokens=tokens, window_size=args.window, windows=len(windows), models={})
    for name, cfg in configs.items():
        counts = sum(part[name] for part in partials)
        k = cfg["num_experts_per_tok"]
        report["models"][name] = dict(top_k=k, shared_tokens_per_expert_per_moe_layer=tokens,
                                     layers={str(i): summarize(row, tokens, k)
                                             for i, row in enumerate(counts, cfg["first_k_dense_replace"])})
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
