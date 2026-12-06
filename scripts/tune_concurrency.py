"""Measure how MAX_CONCURRENT_INFERENCES affects throughput and p95 latency.

Runs the real model in-process (no server needed) on a fixed workload: all
requests arrive at once, and at most `concurrency` model calls run in parallel,
as the semaphore in /embed allows. If one forward pass already uses all CPU
cores, higher concurrency adds no throughput and makes p95 worse: pick the
lowest level with the best throughput.

Usage (from the repo root):
    uv run python -m scripts.tune_concurrency
    uv run python -m scripts.tune_concurrency --levels 1 2 4 8 --requests 32
"""

import argparse
import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

from app.config import Settings
from app.embedder import Embedder

# A medium-length Danish passage (~100 tokens), similar to a typical document chunk.
_TEXT = (
    "Pensionsopsparing er penge, du sparer op i dit arbejdsliv for at have en "
    "indkomst, når du går på pension. Hvor meget du skal spare op, afhænger af "
    "din alder, din løn og hvornår du ønsker at stoppe med at arbejde. Mange "
    "får indbetalt til en arbejdsmarkedspension via deres arbejdsgiver, men det "
    "kan være en god idé at supplere med en privat opsparing."
)


def run(
    embedder: Embedder, concurrency: int, n_requests: int, batch: list[str]
) -> tuple[float, list[float]]:
    """Send n_requests at once; return throughput (req/s) and per-request latencies (s)."""
    start = time.perf_counter()

    def one_request(_: int) -> float:
        embedder.encode(batch, "passage")
        # Measured from when all requests arrived, so queueing counts, as for a client.
        return time.perf_counter() - start

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        latencies = list(pool.map(one_request, range(n_requests)))
    return n_requests / (time.perf_counter() - start), latencies


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--levels", type=int, nargs="+", default=[1, 2, 4],
                        help="concurrency levels to compare (default: 1 2 4)")
    parser.add_argument("--requests", type=int, default=16,
                        help="requests per level (default: 16)")
    parser.add_argument("--texts", type=int, default=8,
                        help="texts per request (default: 8)")
    args = parser.parse_args()

    settings = Settings()
    embedder = Embedder(
        model_name=settings.model_name,
        revision=settings.model_revision,
        device=settings.device,
        batch_size=settings.encode_batch_size,
    )
    print("Loading model...")
    embedder.start_loading().join()
    if embedder.state != "ready":
        raise SystemExit("Model failed to load; see the log above.")

    batch = [_TEXT] * args.texts
    embedder.encode(batch, "passage")  # warm-up: the first call is slower

    print(f"\n{args.requests} requests x {args.texts} texts, device={settings.device}, "
          f"{os.cpu_count()} CPU cores\n")
    print(f"{'concurrency':>11}  {'req/s':>7}  {'p50 (s)':>8}  {'p95 (s)':>8}")
    for level in args.levels:
        throughput, latencies = run(embedder, level, args.requests, batch)
        p50 = statistics.median(latencies)
        p95 = statistics.quantiles(latencies, n=20)[18]
        print(f"{level:>11}  {throughput:>7.2f}  {p50:>8.2f}  {p95:>8.2f}")


if __name__ == "__main__":
    main()
