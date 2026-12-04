"""
Resumable parallel HTTP Range downloader for Hugging Face checkpoints & Well HDF5 datasets.

Global context:
    Avoids single-connection CDN throttling and `hf-xet` Windows stalls by
    fetching files in parallel 16 MB HTTP Range chunks with automatic retry,
    strict content-length verification, and per-chunk persistence so interrupted
    downloads resume seamlessly without re-downloading completed chunks.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import time
import urllib.request
from pathlib import Path


def _get_hf_token() -> str:
    tok = os.getenv("HF_TOKEN", "").strip()
    if tok:
        return tok
    tok_file = Path.home() / ".cache" / "huggingface" / "token"
    if tok_file.exists():
        return tok_file.read_text(encoding="utf-8").strip()
    return ""


def _resolve_url_and_size(url: str, headers: dict[str, str]) -> tuple[str, int]:
    req = urllib.request.Request(url, headers=headers, method="HEAD")
    with urllib.request.urlopen(req, timeout=30) as resp:
        final_url = resp.geturl()
        size = int(resp.headers.get("Content-Length", "0"))
    if size <= 0:
        # Some redirects require a 1-byte Range GET to read Content-Range total size.
        req2 = urllib.request.Request(url, headers={**headers, "Range": "bytes=0-0"})
        with urllib.request.urlopen(req2, timeout=30) as resp:
            final_url = resp.geturl()
            cr = resp.headers.get("Content-Range", "")
            size = int(cr.split("/")[-1])
    return final_url, size


def _download_chunk(
    url: str,
    headers: dict[str, str],
    chunk_path: Path,
    start: int,
    end: int,
    max_retries: int = 8,
) -> int:
    expected = end - start + 1
    if chunk_path.exists() and chunk_path.stat().st_size == expected:
        return expected

    for attempt in range(max_retries):
        try:
            existing = chunk_path.stat().st_size if chunk_path.exists() else 0
            if existing > expected:
                chunk_path.unlink(missing_ok=True)
                existing = 0
            cur_start = start + existing
            req_headers = {**headers, "Range": f"bytes={cur_start}-{end}"}
            req = urllib.request.Request(url, headers=req_headers)
            mode = "ab" if existing > 0 else "wb"
            with urllib.request.urlopen(req, timeout=20) as resp, chunk_path.open(mode) as f:
                t_start = time.time()
                got = 0
                while True:
                    buf = resp.read(256 * 1024)
                    if not buf:
                        break
                    f.write(buf)
                    got += len(buf)
                    elapsed = time.time() - t_start
                    # Reconnect immediately if a single chunk throttles below 60 KB/s after 20s.
                    if elapsed > 20.0 and (got / elapsed) < 60_000:
                        raise TimeoutError(f"Chunk throttled at {got / elapsed / 1024:.1f} KB/s")
            if chunk_path.stat().st_size == expected:
                return expected
        except Exception as exc:
            if attempt == max_retries - 1:
                raise RuntimeError(f"Chunk {start}-{end} failed after {max_retries} attempts: {exc}") from exc
            time.sleep(min(10.0, 1.5 * (attempt + 1)))
    raise RuntimeError(f"Chunk {start}-{end} incomplete")


def download_parallel(url: str, output: Path, workers: int = 8, chunk_mb: int = 16) -> None:
    token = _get_hf_token()
    headers = {"User-Agent": "gphyt-interp-downloader/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    final_url, total_size = _resolve_url_and_size(url, headers)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and output.stat().st_size == total_size:
        print(f"Already complete: {output} ({total_size / 1024**2:.1f} MB)", flush=True)
        return

    chunk_bytes = chunk_mb * 1024 * 1024
    parts_dir = output.parent / f".parts_{output.name}"
    parts_dir.mkdir(parents=True, exist_ok=True)

    ranges: list[tuple[int, int, int]] = []
    pos = 0
    idx = 0
    while pos < total_size:
        end = min(total_size - 1, pos + chunk_bytes - 1)
        ranges.append((idx, pos, end))
        pos = end + 1
        idx += 1

    # Seed existing partial output prefix into part files if present (e.g. from prior curl).
    if output.exists() and output.stat().st_size > 0 and output.stat().st_size < total_size:
        prefix_len = output.stat().st_size
        full_chunks = prefix_len // chunk_bytes
        if full_chunks > 0:
            with output.open("rb") as src:
                for ci in range(full_chunks):
                    p = parts_dir / f"part_{ci:05d}"
                    if not (p.exists() and p.stat().st_size == chunk_bytes):
                        src.seek(ci * chunk_bytes)
                        p.write_bytes(src.read(chunk_bytes))

    # Strip auth header on presigned redirect host (S3/CDN rejects Bearer if redirected off HF).
    dl_headers = {"User-Agent": "gphyt-interp-downloader/1.0"}
    if "huggingface.co" in final_url and token:
        dl_headers["Authorization"] = f"Bearer {token}"

    t0 = time.time()
    done_bytes = sum(
        (parts_dir / f"part_{ci:05d}").stat().st_size
        for ci, s, e in ranges
        if (parts_dir / f"part_{ci:05d}").exists() and (parts_dir / f"part_{ci:05d}").stat().st_size == (e - s + 1)
    )
    print(
        f"Downloading {output.name}: {total_size / 1024**2:.1f} MB ({len(ranges)} chunks, {workers} workers, {done_bytes / 1024**2:.1f} MB cached)",
        flush=True,
    )

    pending = [
        (ci, s, e)
        for ci, s, e in ranges
        if not ((parts_dir / f"part_{ci:05d}").exists() and (parts_dir / f"part_{ci:05d}").stat().st_size == (e - s + 1))
    ]
    new_bytes = 0
    last_log = time.time()

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(_download_chunk, final_url, dl_headers, parts_dir / f"part_{ci:05d}", s, e): (ci, e - s + 1)
            for ci, s, e in pending
        }
        for fut in concurrent.futures.as_completed(futs):
            ci, sz = futs[fut]
            fut.result()
            done_bytes += sz
            new_bytes += sz
            now = time.time()
            if now - last_log >= 5.0 or done_bytes == total_size:
                speed_mb = (new_bytes / 1024**2) / max(now - t0, 1e-3)
                pct = 100.0 * done_bytes / total_size
                eta_s = (total_size - done_bytes) / max(speed_mb * 1024**2, 1.0)
                print(
                    f"  [{pct:5.1f}%] {done_bytes / 1024**2:7.1f} / {total_size / 1024**2:7.1f} MB | {speed_mb:5.2f} MB/s | ETA {eta_s / 60:.1f}m",
                    flush=True,
                )
                last_log = now

    # Assemble cleanly into target file and remove parts dir.
    tmp_out = output.with_suffix(output.suffix + ".assembling")
    with tmp_out.open("wb") as out_f:
        for ci, _, _ in ranges:
            part_p = parts_dir / f"part_{ci:05d}"
            out_f.write(part_p.read_bytes())
    tmp_out.replace(output)
    for p in parts_dir.iterdir():
        p.unlink(missing_ok=True)
    parts_dir.rmdir()
    print(f"Completed {output} ({output.stat().st_size / 1024**2:.1f} MB) in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--chunk-mb", type=int, default=16)
    args = ap.parse_args()
    download_parallel(args.url, Path(args.output), workers=args.workers, chunk_mb=args.chunk_mb)


if __name__ == "__main__":
    main()
