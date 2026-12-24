"""Parallel HTTP range downloader with retries for large wheel/model files.

Usage:
    python download_parallel.py URL OUTPUT [--threads 8] [--chunk-mb 64]

The direct URL must support HTTP Range requests. Chunks are written to
``OUTPUT.parts`` and merged only after every byte has been downloaded, so an
interrupted run can be resumed by rerunning the same command.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) dpo-reproduction/1.0"
READ_BLOCK = 1024 * 1024


def head(url: str) -> tuple[int, bool]:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as response:
        size = int(response.headers.get("Content-Length", "0"))
        ranges = response.headers.get("Accept-Ranges", "").lower() == "bytes"
        return size, ranges


def fetch_range(url: str, start: int, end: int, target: Path, retries: int = 4) -> int:
    expected = end - start + 1
    if target.exists() and target.stat().st_size == expected:
        return expected
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": USER_AGENT,
                    "Range": f"bytes={start}-{end}",
                },
            )
            with urllib.request.urlopen(req, timeout=120) as response, target.open("wb") as out:
                if response.status != 206:
                    raise RuntimeError(f"server returned HTTP {response.status}, expected 206")
                downloaded = 0
                while True:
                    block = response.read(READ_BLOCK)
                    if not block:
                        break
                    out.write(block)
                    downloaded += len(block)
            if target.stat().st_size == expected:
                return expected
            raise RuntimeError(f"short read: {target.stat().st_size}/{expected}")
        except Exception as exc:  # retry transient network failures
            last_error = exc
            if attempt + 1 < retries:
                time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"range {start}-{end} failed: {last_error}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("output")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--chunk-mb", type=int, default=64)
    args = parser.parse_args()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    parts_dir = Path(str(output) + ".parts")
    parts_dir.mkdir(exist_ok=True)

    size, supports_ranges = head(args.url)
    if size <= 0 or not supports_ranges:
        print(f"Range download unsupported (size={size}, ranges={supports_ranges}); aborting", flush=True)
        return 2

    chunk_size = args.chunk_mb * 1024 * 1024
    ranges = []
    for index, start in enumerate(range(0, size, chunk_size)):
        end = min(size - 1, start + chunk_size - 1)
        ranges.append((index, start, end))

    print(f"Downloading {size / 1e9:.2f} GB in {len(ranges)} chunks with {args.threads} threads", flush=True)
    started = time.time()
    done_bytes = 0
    part_paths: dict[int, Path] = {}
    with ThreadPoolExecutor(max_workers=args.threads) as pool:
        futures = {}
        for index, start, end in ranges:
            part_path = parts_dir / f"part-{index:05d}"
            part_paths[index] = part_path
            futures[pool.submit(fetch_range, args.url, start, end, part_path)] = (index, end - start + 1)
        for future in as_completed(futures):
            index, expected = futures[future]
            future.result()
            done_bytes += expected
            elapsed = time.time() - started
            print(
                f"[{done_bytes / 1e9:6.2f}/{size / 1e9:.2f} GB] "
                f"chunk {index:03d} done in {elapsed:6.1f}s ({done_bytes / max(elapsed, 1) / 1e6:.2f} MB/s)",
                flush=True,
            )

    with output.open("wb") as merged:
        for index, _, _ in ranges:
            with part_paths[index].open("rb") as part:
                while True:
                    block = part.read(READ_BLOCK)
                    if not block:
                        break
                    merged.write(block)

    if output.stat().st_size != size:
        print(f"size mismatch after merge: {output.stat().st_size} != {size}", flush=True)
        return 3
    print(f"Completed {output} ({size / 1e9:.2f} GB) in {time.time() - started:.1f}s", flush=True)
    print("Parts retained for resume/debug; delete *.parts after verification if desired.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
