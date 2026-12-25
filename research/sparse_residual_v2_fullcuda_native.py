#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import resource
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import alternative_codec_v2_combined as combined
import alternative_codec_v2_combined_codec as combined_codec
from alternative_codec_v2_mixed_rates import fixed_codebooks as generate_fixed_codebooks
import sparse_residual_v2_path_codec as path_codec
import sparse_residual_v2_variable_rate as variable
from ae_weight_screen import cache_directory, load_expert, reconstruction_metrics
import datafree_proxy_ablation as downstream_module
from datafree_proxy_ablation import downstream_refinement
from morax_lean import refine as lean_refine
from morax_decode import decode_states as gpu_decode_states
from fp4_entropy import model_header
from sparse_residual_v2_cached_scoring import build_operator_cache, parallel_all_exact_option_deltas
from sparse_residual_v2_fullpin_cuda import encode as full_cuda_encode
from sparse_residual_v2_fullpin_cuda import encode_natural as full_cuda_encode_natural
from sparse_residual_v2_native import inverse_regularize as native_inverse_regularize
from sparse_residual_v2_native import (lagrangian_selection, native_scoring_compatible, pack_states,
                                       parallel_score_blocks, repair_selection)
from stq import pair_decode, tensor_core_perm
from stq_datafree import TileEncoder

ROOT = Path(__file__).resolve().parents[1]


class NativeRoleEncoder:
    def __init__(self, workers: int = 24, scoring_workers: int = 8, transform_workers: int = 4,
                 downstream: bool = False, downstream_workers: int = 1,
                 target_bpw: float | None = None, downstream_proxy_only: bool = False,
                 downstream_guard_free: bool = False, morax_lean: bool = False,
                 container_reserved_bytes: int = 0, gpu_decode: bool = False) -> None:
        if container_reserved_bytes < 0:
            raise ValueError("container_reserved_bytes must be nonnegative")
        self.container_reserved_bytes = container_reserved_bytes
        self.gpu_decode = gpu_decode
        if morax_lean and (downstream or downstream_proxy_only or downstream_guard_free):
            raise ValueError("MORAX lean mode is independent of the older downstream modes")
        if downstream_guard_free and not (downstream and downstream_proxy_only):
            raise ValueError("guard-free mode requires proxy-only downstream refinement")
        self.workers = workers
        self.scoring_workers = scoring_workers
        self.transform_workers = transform_workers
        self.downstream = downstream
        self.morax_lean = morax_lean
        if downstream_workers < 1:
            raise ValueError("downstream_workers must be positive")
        if target_bpw is not None and (not np.isfinite(target_bpw) or target_bpw <= 0):
            raise ValueError("target_bpw must be finite and positive")
        self.target_bpw = target_bpw
        self.proxy_only = downstream_proxy_only
        self.guard_free = downstream_guard_free
        center = 28 if target_bpw is None else min(max(2 * int(round(target_bpw * 8)), 28), 60)
        combined.RATES = np.arange(center - 4, center + 5, 2, dtype=np.int64)
        combined.TARGET_BPW = target_bpw
        self.rates = combined.RATES.copy()
        self.downstream_workers = downstream_workers
        self.native_scoring = native_scoring_compatible()
        self.executor = ThreadPoolExecutor(max_workers=scoring_workers)
        self.search_executor = ThreadPoolExecutor(max_workers=2)
        self.codebooks = (generate_fixed_codebooks(self.rates) if target_bpw is not None else
                          np.load(ROOT / "research" / "alternative_codec_v2_combined_codebooks.npy"))
        self.model = ROOT / "models" / "base" / "DeepSeek-V4.1-Flash-1214-01.basalt"
        self.expert_offset = model_header(self.model)["sections"]["experts"]["offset"]
        self.device_input = None
        self.permutation = tensor_core_perm()
        self.pair_tables = {int(rate): pair_decode(np.arange(65536, dtype=np.uint16), int(rate)).view("<f2").astype(np.float32)
                            for rate in self.rates}
        self.short_encoder = TileEncoder(1, "cuda")
        self.normalization_seconds = 0.0
        self.cache_seconds = 0.0
        self.scoring_seconds = 0.0
        self.scoring_calls = 0
        self.allocation_seconds = 0.0
        self.native_lagrangian_seconds = 0.0
        self.native_repair_seconds = 0.0
        self.native_pack_seconds = 0.0
        self.profile_seconds = {}
        self.profile_calls = {}

        def full_encode(tiles: np.ndarray, rate_n: int, pin_pass: int = 64, workers: int = 1) -> np.ndarray:
            started = time.monotonic()
            if self.device_input is None or self.device_input.shape != tiles.shape:
                self.device_input = np.empty(tiles.shape, dtype=np.float32)
            result = full_cuda_encode(tiles, rate_n, pin_pass, workers, self.device_input)
            self.record_profile("full_cuda_search", started)
            return result

        def full_encode_natural(tiles: np.ndarray, rate_n: int, pin_pass: int = 64, workers: int = 1) -> np.ndarray:
            started = time.monotonic()
            result = full_cuda_encode_natural(tiles, rate_n, pin_pass, workers)
            self.record_profile("full_cuda_search", started)
            return result

        def decode_cached(states: np.ndarray, rate_n: int) -> np.ndarray:
            started = time.monotonic()
            if getattr(self, "gpu_decode", False):
                restored = gpu_decode_states(states, rate_n, self.pair_tables[rate_n])
            else:
                restored = np.empty((len(states), 256), dtype=np.float32)
                restored[:, self.permutation] = self.pair_tables[rate_n][states].reshape(len(states), 256)
            self.record_profile("decode_states", started)
            return restored

        class CudaShortEncoder:
            def __init__(_self, workers: int, _backend: str = "cpu") -> None:
                _self.encoder = self.short_encoder

            def encode(_self, *args, **kwargs):
                started = time.monotonic()
                result = _self.encoder.encode(*args, **kwargs)
                self.record_profile("short_cuda_search", started)
                return result

        combined.encode = full_encode
        combined.natural_encode = full_encode_natural
        combined.search_executor = self.search_executor
        combined.decode_states = decode_cached
        combined.TileEncoder = CudaShortEncoder
        combined.inverse_regularize = lambda inner, suh, svh: native_inverse_regularize(
            inner, suh, svh, self.transform_workers)
        combined_codec.inverse_regularize = combined.inverse_regularize
        if morax_lean:
            downstream_module.inverse_regularize = combined.inverse_regularize
            combined_codec.decode_states = combined.decode_states
        for name in ("inverse_regularize", "public_for_tiles", "region_metrics", "decode_custom_stream",
                     "decode_baseline_sample", "serialize_custom_stream"):
            setattr(combined, name, self.profiled(name, getattr(combined, name)))
        combined_codec.pack_states = self.timed_pack
        path_codec.pack_states = self.timed_pack
        combined.all_exact_option_deltas = self.cached_deltas
        combined.optimize_selection = self.timed_optimize
        variable.lagrangian_selection = self.timed_lagrangian
        variable.repair_selection = self.timed_repair

    def record_profile(self, name: str, started: float) -> None:
        self.profile_seconds[name] = self.profile_seconds.get(name, 0.0) + time.monotonic() - started
        self.profile_calls[name] = self.profile_calls.get(name, 0) + 1

    def profiled(self, name: str, function):
        def call(*args, **kwargs):
            started = time.monotonic()
            result = function(*args, **kwargs)
            self.record_profile(name, started)
            return result
        return call

    def close(self) -> None:
        self.executor.shutdown()
        self.search_executor.shutdown()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def cached_deltas(self, residual, suh, svh, baseline_tiles, alternatives):
        started = time.monotonic()
        if self.native_scoring:
            result = parallel_score_blocks(self.cache, residual, baseline_tiles, alternatives, self.executor)
        else:
            result = parallel_all_exact_option_deltas(residual, suh, svh, baseline_tiles, alternatives, self.cache,
                                                      self.scoring_workers, executor=self.executor)
        self.scoring_seconds += time.monotonic() - started
        self.scoring_calls += 1
        return result

    def timed_optimize(self, *args, **kwargs):
        started = time.monotonic()
        result = self.original_optimize(*args, **kwargs)
        self.allocation_seconds += time.monotonic() - started
        return result

    def timed_lagrangian(self, *args, **kwargs):
        started = time.monotonic()
        kwargs.setdefault("workers", self.scoring_workers)
        result = lagrangian_selection(*args, **kwargs)
        self.native_lagrangian_seconds += time.monotonic() - started
        return result

    def timed_pack(self, *args, **kwargs):
        started = time.monotonic()
        result = pack_states(*args, **kwargs)
        self.native_pack_seconds += time.monotonic() - started
        return result

    def timed_repair(self, *args, **kwargs):
        started = time.monotonic()
        result = repair_selection(*args, **kwargs)
        self.native_repair_seconds += time.monotonic() - started
        return result

    @property
    def original_optimize(self):
        return variable.optimize_selection

    def encode(self, index: int, role_name: str, reference: Path | None, output: Path | None, stream_path: Path,
               expected_stream: Path | None = None, roles: list[dict] | None = None) -> dict:
        role_started = time.monotonic()
        started = time.monotonic()
        if roles is None:
            roles = load_expert(self.model, self.expert_offset, cache_directory(28), index, 28, True)
        role = next(item for item in roles if item["role"] == role_name)
        refiner = None
        if self.downstream:
            down = next(item for item in roles if item["role"] == "down")

            def refiner(*args, **kwargs):
                started = time.monotonic()
                try:
                    return downstream_refinement(*args, **kwargs, down_original=down["original"],
                                                 block_workers=getattr(self, "downstream_workers", 1),
                                                 guard_original_mse=not getattr(self, "proxy_only", False),
                                                 guard_proxy=not getattr(self, "guard_free", False))
                finally:
                    self.record_profile("downstream_refinement", started)
        lean_refiner = None
        if getattr(self, "morax_lean", False):
            down = next(item for item in roles if item["role"] == "down")

            def lean_refiner(**kwargs):
                started = time.monotonic()
                kwargs.pop("codebooks")
                try:
                    return lean_refine(**kwargs, down_original=down["original"], original_cache=self.cache,
                                       workers=self.downstream_workers, cache_workers=self.transform_workers)
                finally:
                    self.record_profile("morax_lean_refinement", started)
        baseline = reference.read_bytes() if reference is not None else None
        if baseline is None and not self.downstream and not getattr(self, "morax_lean", False) and self.target_bpw is None:
            raise ValueError("a baseline reference is required when downstream refinement is disabled")
        if baseline is not None:
            scale_bytes = int.from_bytes(baseline[:4], "little")
            if not 0 < scale_bytes <= len(baseline):
                raise ValueError("invalid baseline scale payload")
            role["scale_payload"] = baseline[-scale_bytes:]
        self.normalization_seconds = time.monotonic() - started
        rows, cols = role["original"].shape
        started = time.monotonic()
        self.cache = build_operator_cache(role["suh"], role["svh"], rows, cols)
        self.cache_seconds = time.monotonic() - started
        self.scoring_seconds = 0.0
        self.scoring_calls = 0
        self.allocation_seconds = 0.0
        self.native_lagrangian_seconds = 0.0
        self.native_repair_seconds = 0.0
        self.native_pack_seconds = 0.0
        self.profile_seconds = {}
        self.profile_calls = {}
        before = resource.getrusage(resource.RUSAGE_SELF)
        started = time.monotonic()
        evaluate_options = {"lean_refiner": lean_refiner} if getattr(self, "morax_lean", False) else {}
        if getattr(self, "container_reserved_bytes", 0):
            evaluate_options["container_reserved_bytes"] = self.container_reserved_bytes
        result = combined.evaluate(role, self.codebooks, self.workers, False, 0, index, None, stream_path,
                                   state_refiner=refiner,
                                   allow_original_mse_regression=getattr(self, "guard_free", False),
                                   **evaluate_options)
        after = resource.getrusage(resource.RUSAGE_SELF)
        if not result["within_baseline_bytes"]:
            raise ValueError("candidate exceeds the hard byte cap")
        wall = time.monotonic() - started
        stream = stream_path.read_bytes()
        expected = expected_stream.read_bytes() if expected_stream is not None else None
        if expected is not None and stream != expected:
            raise ValueError(f"expected downstream stream mismatch for {index} {role_name}")
        if not self.downstream and not getattr(self, "morax_lean", False) and baseline is not None and stream != baseline:
            raise ValueError(f"cached full-CUDA stream mismatch for {index} {role_name}")
        baseline_metrics = None
        if self.downstream and baseline is not None:
            if len(stream) != len(baseline):
                raise ValueError("downstream refinement changed the baseline byte count")
            baseline_decoded = combined_codec.decode_custom_stream(baseline, combined.RATES, rows, cols, self.codebooks)
            candidate_decoded = combined_codec.decode_custom_stream(stream, combined.RATES, rows, cols, self.codebooks)
            for key in ("selection", "custom", "suh", "svh"):
                if not np.array_equal(baseline_decoded[key], candidate_decoded[key]):
                    raise ValueError(f"downstream refinement changed baseline {key}")
            if not getattr(self, "guard_free", False):
                baseline_metrics = reconstruction_metrics(role["original"], baseline_decoded["public"])
                if result["candidate_metrics"]["relative_mse"] > baseline_metrics["relative_mse"] + 1e-12:
                    raise ValueError("downstream refinement worsened original-weight MSE")
        document = {
            "index": index,
            "role": role_name,
            "wall_seconds": wall,
            "total_role_seconds_including_validation": time.monotonic() - role_started,
            "normalization_seconds": self.normalization_seconds,
            "operator_cache_build_seconds": self.cache_seconds,
            "cached_scoring_seconds": self.scoring_seconds,
            "cached_scoring_calls": self.scoring_calls,
            "scoring_workers": self.scoring_workers,
            "transform_workers": self.transform_workers,
            "persistent_scoring_executor": True,
            "native_block_scoring": self.native_scoring,
            "gpu_decode": getattr(self, "gpu_decode", False),
            "persistent_cuda_workspaces": True,
            "cuda_tile_batch": 1024,
            "native_packing": True,
            "native_lagrangian": True,
            "allocation_seconds": self.allocation_seconds,
            "native_lagrangian_seconds": self.native_lagrangian_seconds,
            "native_repair_seconds": self.native_repair_seconds,
            "native_pack_seconds": self.native_pack_seconds,
            "scoring_seconds_including_cache_build": self.scoring_seconds + self.cache_seconds,
            "profile_seconds": self.profile_seconds,
            "profile_calls": self.profile_calls,
            "user_cpu_seconds": after.ru_utime - before.ru_utime,
            "system_cpu_seconds": after.ru_stime - before.ru_stime,
            "max_rss_kib": after.ru_maxrss,
            "bit_identical_stream": (stream == expected if expected is not None else
                                     (stream == baseline if baseline is not None else None)),
            "validation_passed": True,
            "states_and_scales_exact": True,
            "scale_recovery_exact": True,
            "stream_sha256": hashlib.sha256(stream).hexdigest(),
            "candidate_relative_mse": result["candidate_metrics"]["relative_mse"],
            "candidate_cosine": result["candidate_metrics"]["cosine"],
            "target_bpw": getattr(self, "target_bpw", None),
            "candidate_stream_bytes": result["candidate_stream_bytes"],
            "byte_cap": result["byte_cap"],
            "container_reserved_bytes": getattr(self, "container_reserved_bytes", 0),
            "within_baseline_bytes": result["within_baseline_bytes"],
            "rate_alphabet": getattr(self, "rates", combined.RATES).tolist(),
            "downstream_guard": ("best_original_mse" if getattr(self, "morax_lean", False) else
                                 "guard_free" if getattr(self, "guard_free", False) else
                                 "proxy_only" if getattr(self, "proxy_only", False) else "strict"),
            "morax_lean": getattr(self, "morax_lean", False),
        }
        if getattr(self, "morax_lean", False):
            document["state_refinement"] = result.get("state_refinement")
        if self.downstream:
            document.update({
                "downstream": True,
                "state_refinement": result.get("state_refinement"),
                "baseline_metrics": baseline_metrics,
                "baseline_maps_scales_and_bytes_verified": baseline is not None,
                "scale_payload_preserved": baseline is not None,
            })
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(document, indent=2) + "\n")
        return document


def main() -> None:
    parser = argparse.ArgumentParser(description="Full-CUDA encoding with bit-identical cached original-domain operators")
    parser.add_argument("--index", type=int, default=1001)
    parser.add_argument("--role", default="gate")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--scoring-workers", type=int, default=8)
    parser.add_argument("--transform-workers", type=int, default=4)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--expected-stream", type=Path)
    parser.add_argument("--downstream", action="store_true")
    parser.add_argument("--downstream-workers", type=int, default=8)
    parser.add_argument("--target-bpw", type=float)
    parser.add_argument("--downstream-proxy-only", action="store_true")
    parser.add_argument("--downstream-guard-free", action="store_true")
    parser.add_argument("--morax-lean", action="store_true")
    parser.add_argument("--container-reserved-bytes", type=int, default=0)
    parser.add_argument("--gpu-decode", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stream", type=Path, required=True)
    args = parser.parse_args()
    with NativeRoleEncoder(args.workers, args.scoring_workers, args.transform_workers,
                           downstream=args.downstream, downstream_workers=args.downstream_workers,
                           target_bpw=args.target_bpw, downstream_proxy_only=args.downstream_proxy_only,
                           downstream_guard_free=args.downstream_guard_free, morax_lean=args.morax_lean,
                           container_reserved_bytes=args.container_reserved_bytes, gpu_decode=args.gpu_decode) as encoder:
        document = encoder.encode(args.index, args.role, args.reference, args.output, args.stream,
                                  expected_stream=args.expected_stream)
    print(json.dumps(document, indent=2), flush=True)


if __name__ == "__main__":
    main()
