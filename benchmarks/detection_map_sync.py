"""Benchmark for MeanAveragePrecision distributed sync performance.

This benchmark measures the sync latency when accumulating detection results
across multiple GPUs. The current implementation uses list states with
`dist_reduce_fx=None`, which requires N all_gather operations for N images.

Run with:
    torchrun --nproc_per_node=2 benchmarks/detection_map_sync.py
    torchrun --nproc_per_node=4 benchmarks/detection_map_sync.py
    torchrun --nproc_per_node=8 benchmarks/detection_map_sync.py

For segmentation mode:
    torchrun --nproc_per_node=2 benchmarks/detection_map_sync.py --iou-type segm

Expected output: Table showing sync latency for different image counts.
"""

import argparse
import os
import random
import statistics
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Literal, Optional

import torch
import torch.distributed as dist

from torchmetrics.detection import MeanAveragePrecision
from torchmetrics.utilities.imports import _FASTER_COCO_EVAL_AVAILABLE

# Use multiples of 8 to ensure equal distribution across 2, 4, or 8 GPUs
# Avoid existing all_reduce hang in mAP implementation when
# ranks have unequal image counts
DEFAULT_IMAGE_COUNTS = [16, 64, 128, 256, 512, 1024]


@dataclass
class BenchmarkResult:
    """Results from a single benchmark run."""

    num_images: int
    num_gpus: int
    iou_type: str = "bbox"
    images_per_rank: list[int] = field(default_factory=list)
    # Cold start: includes metric instantiation
    cold_update_time_ms: float = 0.0
    cold_compute_time_ms: float = 0.0
    cold_total_time_ms: float = 0.0
    # Steady state: reusing metric with reset()
    update_time_ms: float = 0.0
    update_time_std_ms: float = 0.0
    compute_time_ms: float = 0.0
    compute_time_std_ms: float = 0.0
    total_time_ms: float = 0.0
    total_time_std_ms: float = 0.0


def setup_distributed() -> tuple[int, int]:
    """Initialize distributed environment."""
    if not dist.is_initialized():
        # Set device before init_process_group to avoid PyTorch 2.x warnings
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", device_id=torch.device(f"cuda:{local_rank}"))

    rank = dist.get_rank()
    world_size = dist.get_world_size()

    return rank, world_size


def cleanup_distributed() -> None:
    """Clean up distributed environment."""
    if dist.is_initialized():
        dist.destroy_process_group()


@contextmanager
def cuda_timer() -> Generator[Callable[[], float], None, None]:
    """Context manager to measure CUDA-synchronized elapsed time in milliseconds."""
    # Note: Nested timers work correctly because each creates its own CUDA events.
    # The outer timer measures wall-clock time including inner syncs.
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    start_event.record()

    def get_elapsed() -> float:
        end_event.record()
        torch.cuda.synchronize()
        return start_event.elapsed_time(end_event)

    yield get_elapsed


def generate_random_detections(
    num_images: int,
    num_boxes_per_image: int = 10,
    num_classes: int = 80,
    device: Optional[torch.device] = None,
    seed: Optional[int] = None,
    iou_type: Literal["bbox", "segm"] = "bbox",
    mask_size: int = 32,
) -> tuple[list[dict], list[dict]]:
    """Generate random predictions and targets for benchmarking.

    Args:
        num_images: Number of images to generate detections for.
        num_boxes_per_image: Average number of boxes per image.
        num_classes: Number of object classes.
        device: Device to place tensors on.
        seed: Random seed for reproducibility.
        iou_type: Type of IoU to compute ("bbox" or "segm").
        mask_size: Size of square masks for segm mode (default: 32).

    Returns:
        Tuple of (predictions, targets) in torchmetrics format.
    """
    if seed is not None:
        torch.manual_seed(seed)
        random.seed(seed)

    if device is None:
        device = torch.device("cuda")

    preds = []
    targets = []

    include_masks = iou_type == "segm"

    for _ in range(num_images):
        # Variable number of predictions per image
        num_preds = max(1, num_boxes_per_image + random.randint(-5, 5))
        num_gt = max(1, num_boxes_per_image + random.randint(-5, 5))

        # Generate random boxes (x1, y1, x2, y2 format)
        pred_boxes = torch.rand(num_preds, 4, device=device) * 100
        pred_boxes[:, 2:] += pred_boxes[:, :2]  # Ensure x2 > x1, y2 > y1

        gt_boxes = torch.rand(num_gt, 4, device=device) * 100
        gt_boxes[:, 2:] += gt_boxes[:, :2]

        pred_dict = {
            "boxes": pred_boxes,
            "scores": torch.rand(num_preds, device=device),
            "labels": torch.randint(0, num_classes, (num_preds,), device=device),
        }

        target_dict = {
            "boxes": gt_boxes,
            "labels": torch.randint(0, num_classes, (num_gt,), device=device),
        }

        if include_masks:
            # Generate random boolean masks
            pred_dict["masks"] = torch.randint(
                0, 2, (num_preds, mask_size, mask_size), device=device, dtype=torch.uint8
            ).bool()
            target_dict["masks"] = torch.randint(
                0, 2, (num_gt, mask_size, mask_size), device=device, dtype=torch.uint8
            ).bool()

        preds.append(pred_dict)
        targets.append(target_dict)

    return preds, targets


def distribute_images_equally(total_images: int, world_size: int) -> list[int]:
    """Distribute images equally across ranks.

    Args:
        total_images: Total number of images.
        world_size: Number of ranks.

    Returns:
        List of image counts per rank.
    """
    base = total_images // world_size
    remainder = total_images % world_size
    return [base + (1 if i < remainder else 0) for i in range(world_size)]


def run_benchmark(
    num_images: int,
    world_size: int,
    rank: int,
    device: torch.device,
    warmup_runs: int = 1,
    benchmark_runs: int = 5,
    iou_type: Literal["bbox", "segm"] = "bbox",
) -> BenchmarkResult:
    """Run a single benchmark configuration.

    Args:
        num_images: Total number of images across all ranks.
        world_size: Number of distributed processes.
        rank: Current process rank.
        device: CUDA device for this rank.
        warmup_runs: Number of warmup iterations (after cold start).
        benchmark_runs: Number of benchmark iterations to average.
        iou_type: Type of IoU to compute ("bbox" or "segm").

    Returns:
        BenchmarkResult with timing information.
    """
    images_per_rank = distribute_images_equally(num_images, world_size)
    my_images = images_per_rank[rank]

    # Generate data for this rank (deterministic per rank for reproducibility)
    preds, targets = generate_random_detections(my_images, device=device, seed=42 + rank, iou_type=iou_type)

    result = BenchmarkResult(
        num_images=num_images,
        num_gpus=world_size,
        iou_type=iou_type,
        images_per_rank=images_per_rank,
    )

    # === Cold start measurement (includes metric instantiation) ===
    # Cold start is measured separately because initial GPU kernel launches
    # incur JIT compilation and memory allocation overhead. Subsequent runs
    # benefit from cached kernels and pre-allocated memory pools.
    # Barrier ensures all ranks start timing together; barrier cost is excluded
    dist.barrier()
    with cuda_timer() as get_total:
        metric = MeanAveragePrecision(iou_type=iou_type, backend="faster_coco_eval").to(device)

        with cuda_timer() as get_update:
            metric.update(preds, targets)
        result.cold_update_time_ms = get_update()

        # compute() internally calls sync()
        with cuda_timer() as get_compute:
            _result = metric.compute()
        result.cold_compute_time_ms = get_compute()

    result.cold_total_time_ms = get_total()

    # === Warmup runs (reusing metric) ===
    for _ in range(warmup_runs):
        metric.reset()
        dist.barrier()
        metric.update(preds, targets)
        _result = metric.compute()

    # === Steady state measurement (reusing metric with reset) ===
    update_times = []
    compute_times = []
    total_times = []

    for _ in range(benchmark_runs):
        metric.reset()
        dist.barrier()

        with cuda_timer() as get_total:
            with cuda_timer() as get_update:
                metric.update(preds, targets)
            update_times.append(get_update())

            # compute() calls sync() internally - measures sync + COCO eval
            with cuda_timer() as get_compute:
                _result = metric.compute()
            compute_times.append(get_compute())

        total_times.append(get_total())

    result.update_time_ms = statistics.mean(update_times)
    result.update_time_std_ms = statistics.stdev(update_times) if len(update_times) > 1 else 0.0
    result.compute_time_ms = statistics.mean(compute_times)
    result.compute_time_std_ms = statistics.stdev(compute_times) if len(compute_times) > 1 else 0.0
    result.total_time_ms = statistics.mean(total_times)
    result.total_time_std_ms = statistics.stdev(total_times) if len(total_times) > 1 else 0.0

    del metric
    torch.cuda.empty_cache()

    return result


def run_full_benchmark(
    rank: int,
    world_size: int,
    image_counts: list[int],
    warmup_runs: int = 1,
    benchmark_runs: int = 5,
    iou_type: Literal["bbox", "segm"] = "bbox",
) -> list[BenchmarkResult]:
    """Run the full benchmark suite.

    Args:
        rank: Current process rank.
        world_size: Number of distributed processes.
        image_counts: List of total image counts to benchmark.
        warmup_runs: Number of warmup iterations per configuration.
        benchmark_runs: Number of benchmark iterations to average.
        iou_type: Type of IoU to compute ("bbox" or "segm").

    Returns:
        List of BenchmarkResult objects.
    """
    device = torch.device(f"cuda:{rank}")
    results = []

    for num_images in image_counts:
        if rank == 0:
            print(f"\nBenchmarking {num_images} images across {world_size} GPUs (iou_type={iou_type})...")

        result = run_benchmark(
            num_images=num_images,
            world_size=world_size,
            rank=rank,
            device=device,
            warmup_runs=warmup_runs,
            benchmark_runs=benchmark_runs,
            iou_type=iou_type,
        )
        results.append(result)

        if rank == 0:
            print(
                f"  Cold start  - Update: {result.cold_update_time_ms:.1f}ms, "
                f"Compute: {result.cold_compute_time_ms:.1f}ms, Total: {result.cold_total_time_ms:.1f}ms"
            )
            print(
                f"  Steady state - Update: {result.update_time_ms:.1f}±{result.update_time_std_ms:.1f}ms, "
                f"Compute: {result.compute_time_ms:.1f}±{result.compute_time_std_ms:.1f}ms, "
                f"Total: {result.total_time_ms:.1f}±{result.total_time_std_ms:.1f}ms"
            )

    return results


def print_results_table(results: list[BenchmarkResult], show_cold_start: bool = False) -> None:
    """Print results in a formatted table."""
    iou_type = results[0].iou_type if results else "bbox"
    print("\n" + "=" * 115)
    print(f"MeanAveragePrecision Distributed Sync Benchmark Results (Steady State, iou_type={iou_type})")
    print("=" * 115)
    print(
        f"{'Images':>8} | {'GPUs':>4} | {'Update (ms)':>14} | {'Compute (ms)':>16} | "
        f"{'Total (ms)':>16} | {'Imgs/Rank':>12} | {'ms/img':>8}"
    )
    print("-" * 115)

    for r in results:
        ms_per_img = r.compute_time_ms / r.num_images if r.num_images > 0 else 0
        if r.images_per_rank:
            if len(set(r.images_per_rank)) == 1:
                imgs_per_rank_str = str(r.images_per_rank[0])
            else:
                imgs_per_rank_str = f"{min(r.images_per_rank)}-{max(r.images_per_rank)}"
        else:
            imgs_per_rank_str = "?"
        print(
            f"{r.num_images:>8} | {r.num_gpus:>4} | "
            f"{r.update_time_ms:>6.1f}±{r.update_time_std_ms:<5.1f} | "
            f"{r.compute_time_ms:>7.1f}±{r.compute_time_std_ms:<6.1f} | "
            f"{r.total_time_ms:>7.1f}±{r.total_time_std_ms:<6.1f} | "
            f"{imgs_per_rank_str:>12} | {ms_per_img:>8.3f}"
        )

    print("=" * 115)

    if show_cold_start:
        print("\nCold Start Times (includes metric instantiation):")
        print("-" * 70)
        for r in results:
            print(
                f"  {r.num_images:>6} images: Update {r.cold_update_time_ms:.1f}ms, "
                f"Compute {r.cold_compute_time_ms:.1f}ms, Total {r.cold_total_time_ms:.1f}ms"
            )


def main() -> None:
    """Main entry point for the benchmark."""
    parser = argparse.ArgumentParser(description="Benchmark MeanAveragePrecision distributed sync")
    parser.add_argument(
        "--image-counts",
        type=int,
        nargs="+",
        default=DEFAULT_IMAGE_COUNTS,
        help="List of total image counts to benchmark (should be divisible by world_size)",
    )
    parser.add_argument(
        "--warmup-runs",
        type=int,
        default=1,
        help="Number of warmup runs after cold start (default: 1)",
    )
    parser.add_argument(
        "--benchmark-runs",
        type=int,
        default=5,
        help="Number of benchmark runs to average (default: 5)",
    )
    parser.add_argument(
        "--show-cold-start",
        action="store_true",
        help="Show cold start timing in results table",
    )
    parser.add_argument(
        "--iou-type",
        type=str,
        choices=["bbox", "segm"],
        default="bbox",
        help="IoU type to benchmark: 'bbox' for bounding boxes, 'segm' for segmentation masks (default: bbox)",
    )
    args = parser.parse_args()

    rank, world_size = setup_distributed()

    if rank == 0:
        print("Running MeanAveragePrecision sync benchmark")
        print(f"World size: {world_size} GPUs")
        print(f"IoU type: {args.iou_type}")
        print(f"Image counts: {args.image_counts}")
        print(f"Warmup runs: {args.warmup_runs}, Benchmark runs: {args.benchmark_runs}")
        print(f"CUDA device: {torch.cuda.get_device_name(rank)}")

    try:
        results = run_full_benchmark(
            rank,
            world_size,
            args.image_counts,
            warmup_runs=args.warmup_runs,
            benchmark_runs=args.benchmark_runs,
            iou_type=args.iou_type,
        )

        if rank == 0:
            print_results_table(results, show_cold_start=args.show_cold_start)

            # Print summary analysis
            print("\nAnalysis:")
            print("-" * 50)
            if len(results) == 0:
                print("No benchmark results to analyze.")
            elif len(results) >= 2:
                compute_ratio = results[-1].compute_time_ms / results[0].compute_time_ms
                img_ratio = results[-1].num_images / results[0].num_images
                print(f"Compute time scaling: {compute_ratio:.1f}x for {img_ratio:.1f}x more images")
                print(f"Compute time per image: {results[-1].compute_time_ms / results[-1].num_images:.3f}ms")
            else:
                print(f"Single configuration: {results[0].compute_time_ms / results[0].num_images:.3f}ms per image")

    finally:
        cleanup_distributed()


if __name__ == "__main__":
    # This benchmark requires faster_coco_eval for meaningful performance measurements.
    # The pycocotools backend is significantly slower and would dominate the timing results.
    # To benchmark with pycocotools instead, comment out this assert and change the backend
    # in run_benchmark() from "faster_coco_eval" to "pycocotools".
    assert _FASTER_COCO_EVAL_AVAILABLE, (
        "This benchmark requires faster_coco_eval for accurate timing. Install with: pip install faster-coco-eval"
    )

    main()
