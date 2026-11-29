"""Sample one full Polish window from each of n distinct validation records."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import pyarrow.parquet as pq
from langdetect import DetectorFactory, LangDetectException, detect_langs
from tokenizers import Tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path, help="New directory for sampled UTF-8 documents")
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--window", type=int, default=512)
    parser.add_argument("--seed", type=int, default=37)
    args = parser.parse_args()
    if min(args.count, args.window) < 1:
        parser.error("count and window must be positive")
    rng = random.Random(args.seed)
    DetectorFactory.seed = args.seed
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    records = pq.read_table(args.parquet, columns=["record_id", "messages"]).to_pylist()
    rng.shuffle(records)
    seen_docs, seen_windows, seen_ids = set(), set(), set()
    entries = []
    args.output.mkdir()
    for record in records:
        if record["record_id"] in seen_ids:
            continue
        body = next((m["content"] for m in record["messages"]
                     if m["role"] == "assistant" and m["content"]), "")
        digest = hashlib.sha256(" ".join(body.split()).encode()).hexdigest()
        if digest in seen_docs:
            continue
        ids = tokenizer.encode(body, add_special_tokens=False).ids
        if len(ids) < args.window:
            continue
        start = rng.randrange(len(ids) - args.window + 1)
        window = ids[start:start + args.window]
        text = tokenizer.decode(window, skip_special_tokens=False)
        if tokenizer.encode(text, add_special_tokens=False).ids != window:
            continue
        key = hashlib.sha256(text.encode()).hexdigest()
        if key in seen_windows:
            continue
        try:
            lang = detect_langs(text)[0]
        except LangDetectException:
            continue
        if lang.lang != "pl" or lang.prob < 0.99:
            continue
        filename = f"{len(entries):04d}.txt"
        (args.output / filename).write_text(text, encoding="utf-8")
        entries.append(dict(file=filename, record_id=record["record_id"], full_text_sha256=digest,
                            source_tokens=len(ids), offset=start, window_sha256=key))
        seen_docs.add(digest)
        seen_windows.add(key)
        seen_ids.add(record["record_id"])
        if len(entries) == args.count:
            break
    if len(entries) != args.count:
        raise ValueError(f"Found only {len(entries)} qualifying windows")
    manifest = dict(seed=args.seed, window=args.window, count=args.count,
                    parquet_sha256=hashlib.sha256(args.parquet.read_bytes()).hexdigest(),
                    entries=entries)
    (args.output / "manifest.json").write_text(json.dumps(manifest))


if __name__ == "__main__":
    main()
