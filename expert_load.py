"""Count native MoE dispatches on paired, unpadded text windows."""
import argparse
import hashlib
import json
import os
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


def measure(directory, windows, device):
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
        for window in windows:
            ids = torch.tensor([window], device=device)
            result = model(ids, output_router_logits=True, use_cache=False)
            if not torch.isfinite(result.last_hidden_state).all():
                raise ValueError(f"Nonfinite contextual states in {directory.name}")
            for row, (_, selected) in zip(counts, result.router_logits, strict=True):
                if selected.shape != (1, len(window), cfg.num_experts_per_tok):
                    raise ValueError(f"Unexpected routing shape {selected.shape}")
                row += torch.bincount(selected.flatten(), minlength=cfg.num_experts).cpu().numpy()
            del result
    return counts


def worker(uuid, root, windows):
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    os.environ["USE_TF"] = "0"
    return {name: measure(root / name, windows, "cuda:0") for name in MODELS}


def main():
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("texts", nargs="+", type=Path, help="One UTF-8 document per file")
    parser.add_argument("--gpus", nargs="+", type=int, required=True, help="Physical nvidia-smi indices")
    parser.add_argument("--window", type=int, default=512, help="Reset context at this many tokens")
    args = parser.parse_args()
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
        windows.extend(ids[i:i+args.window] for i in range(0, len(ids), args.window))
        documents.append(dict(file=path.name, sha256=hashlib.sha256(raw).hexdigest(), tokens=len(ids)))
    if not windows:
        parser.error("Corpus has no tokens")
    uuids = selected_gpus(args.gpus)[:len(windows)]
    with ProcessPoolExecutor(len(uuids), mp_context=get_context("spawn")) as pool:
        futures = [pool.submit(worker, uuid, args.root, windows[i::len(uuids)])
                   for i, uuid in enumerate(uuids)]
        partials = [future.result() for future in futures]
    tokens = sum(map(len, windows))
    report = dict(documents=documents, tokens=tokens, window_size=args.window, windows=len(windows), models={})
    for name, cfg in configs.items():
        counts = sum(part[name] for part in partials)
        k = cfg["num_experts_per_tok"]
        report["models"][name] = dict(top_k=k, shared_tokens_per_expert_per_moe_layer=tokens,
                                     layers={str(i): summarize(row, tokens, k)
                                             for i, row in enumerate(counts, cfg["first_k_dense_replace"])})
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
