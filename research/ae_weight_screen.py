#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from fp4_entropy import EXPERT_BYTES, EXPERT_WEIGHTS, EXPERTS, LAYERS, ROLES, model_header
from stq_datafree import all_tiles, fwht, native_matrix, regularize

HIDDEN = 5120
FF = 2304


def quantize_latent(values: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(np.clip(values, -4.0, 4.0) * 32.0), -128, 127) / 32.0


def inverse_regularize(inner: np.ndarray, suh: np.ndarray, svh: np.ndarray) -> np.ndarray:
    work = fwht(np.swapaxes(inner, 0, 1)).swapaxes(0, 1)
    work = work * suh[:, None]
    return fwht(work) * svh[None, :]


def initial_parameters(dim: int, hidden: int, latent: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    parameters = {}
    for name, fan_in, fan_out in (("W1", dim, hidden), ("W2", hidden, latent),
                                  ("W3", latent, hidden), ("W4", hidden, dim)):
        parameters[name] = (rng.standard_normal((fan_in, fan_out)) * np.sqrt(2.0 / (fan_in + fan_out))).astype(np.float32)
    for name, size in (("b1", hidden), ("b2", latent), ("b3", hidden), ("b4", dim)):
        parameters[name] = np.zeros(size, dtype=np.float32)
    return parameters


def forward(parameters: dict[str, np.ndarray], x: np.ndarray, fp16_decoder: bool = False) -> np.ndarray:
    a1 = np.tanh(x @ parameters["W1"] + parameters["b1"])
    latent = quantize_latent(a1 @ parameters["W2"] + parameters["b2"])
    w3, b3, w4, b4 = (parameters[name] for name in ("W3", "b3", "W4", "b4"))
    if fp16_decoder:
        w3, b3, w4, b4 = (value.astype(np.float16).astype(np.float32) for value in (w3, b3, w4, b4))
    a3 = np.tanh(latent @ w3 + b3)
    return a3 @ w4 + b4


def train_step(parameters: dict[str, np.ndarray], moments: dict[str, np.ndarray], variances: dict[str, np.ndarray],
               step: int, x: np.ndarray, learning_rate: float) -> float:
    z1 = x @ parameters["W1"] + parameters["b1"]
    a1 = np.tanh(z1)
    z2 = a1 @ parameters["W2"] + parameters["b2"]
    latent = quantize_latent(z2)
    z3 = latent @ parameters["W3"] + parameters["b3"]
    a3 = np.tanh(z3)
    reconstructed = a3 @ parameters["W4"] + parameters["b4"]
    loss = float(np.mean((reconstructed - x) ** 2))
    dy = (reconstructed - x) * np.float32(2.0 / x.size)
    gradients = {"W4": a3.T @ dy, "b4": dy.sum(axis=0)}
    da3 = dy @ parameters["W4"].T
    dz3 = da3 * (1.0 - a3 * a3)
    gradients.update({"W3": latent.T @ dz3, "b3": dz3.sum(axis=0)})
    dz2 = dz3 @ parameters["W3"].T
    gradients.update({"W2": a1.T @ dz2, "b2": dz2.sum(axis=0)})
    da1 = dz2 @ parameters["W2"].T
    dz1 = da1 * (1.0 - a1 * a1)
    gradients.update({"W1": x.T @ dz1, "b1": dz1.sum(axis=0)})
    norm = float(np.sqrt(sum(np.sum(gradient.astype(np.float64) ** 2) for gradient in gradients.values())))
    if norm > 5.0:
        gradients = {name: gradient * np.float32(5.0 / norm) for name, gradient in gradients.items()}
    for name, parameter in parameters.items():
        gradient = gradients[name]
        moments[name] = 0.9 * moments[name] + 0.1 * gradient
        variances[name] = 0.999 * variances[name] + 0.001 * gradient * gradient
        m = moments[name] / (1.0 - 0.9 ** step)
        v = variances[name] / (1.0 - 0.999 ** step)
        parameter -= learning_rate * m / (np.sqrt(v) + 1e-8)
    return loss


def cache_directory(rate_n: int) -> Path:
    if rate_n == 28:
        return Path("models/work/stq-datafree-1.75")
    return Path("models/work/stq-datafree-2.375")


def load_expert(base: Path, expert_offset: int, cache: Path, index: int, rate_n: int,
                keep_reconstruction: bool) -> list[dict]:
    with base.open("rb") as f:
        f.seek(expert_offset + index * EXPERT_BYTES)
        raw = np.frombuffer(f.read(EXPERT_BYTES), np.uint8)
    summary = json.loads((cache / f"{index:05d}.json").read_text())
    layer, expert = divmod(index, EXPERTS)
    output = []
    for ri, (role, rows, cols) in enumerate(ROLES):
        role_bytes = rows * cols // 32 * 17
        original = native_matrix(raw[ri * role_bytes:(ri + 1) * role_bytes], rows, cols)
        name = f"model.layers.{layer}.mlp.experts.{expert}.{role}_proj.weight"
        inner, suh, svh = regularize(original, name)
        info = next(item for item in summary["roles"] if item["role"] == role)
        scale = np.float32(info["global_scale"])
        record = {"role": role, "tiles": all_tiles(inner * scale), "pair1_relative_mse": info["relative_mse"],
                  "pair1_cosine": info["cosine"]}
        if keep_reconstruction:
            record.update({"original": original, "suh": (suh / scale).astype(np.float16), "svh": svh.astype(np.float16)})
        output.append(record)
    return output


def untile(tiles: np.ndarray, rows: int, cols: int) -> np.ndarray:
    return tiles.reshape(rows // 16, cols // 16, 16, 16).transpose(0, 2, 1, 3).reshape(rows, cols)


def reconstruction_metrics(original: np.ndarray, reconstructed: np.ndarray) -> dict:
    reference = original.astype(np.float64)
    delta = reconstructed.astype(np.float64) - reference
    return {
        "relative_mse": float(np.mean(delta * delta) / np.mean(reference * reference)),
        "cosine": float(np.sum(reconstructed * reference) /
                        np.sqrt(np.sum(reconstructed * reconstructed) * np.sum(reference * reference))),
    }


def effective_bpw(rate_n: int, parameters: dict[str, np.ndarray]) -> tuple[int, float]:
    decoder_bytes = sum(parameters[name].astype(np.float16).nbytes for name in ("W3", "b3", "W4", "b4"))
    scale_bytes = 6 * (HIDDEN + FF)
    bpw = rate_n / 16 + 8 * scale_bytes / EXPERT_WEIGHTS + 8 * decoder_bytes / (LAYERS * EXPERTS * EXPERT_WEIGHTS)
    return decoder_bytes, float(bpw)


def main() -> None:
    parser = argparse.ArgumentParser(description="Small weight-only quantized-latent autoencoder screen")
    parser.add_argument("--model", type=Path, default=Path("models/base/DeepSeek-V4.1-Flash-1214-01.basalt"))
    parser.add_argument("--rate-n", type=int, default=28, choices=(28, 38))
    parser.add_argument("--train-indices", default="0,1,2")
    parser.add_argument("--validation-index", type=int, default=3)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.rate_n % 2 or not 24 <= args.rate_n <= 64 or args.steps <= 0 or args.batch_size <= 0:
        parser.error("invalid rate, step count, or batch size")
    train_indices = [int(value) for value in args.train_indices.split(",")]
    if args.validation_index in train_indices or not train_indices:
        parser.error("validation expert must be held out from training")
    started = time.monotonic()
    expert_offset = model_header(args.model)["sections"]["experts"]["offset"]
    cache = cache_directory(args.rate_n)
    train_roles = [load_expert(args.model, expert_offset, cache, index, args.rate_n, False) for index in train_indices]
    validation = load_expert(args.model, expert_offset, cache, args.validation_index, args.rate_n, True)
    train = np.concatenate([role["tiles"] for roles in train_roles for role in roles])
    validation_tiles = np.concatenate([role["tiles"] for role in validation])
    latent = 2 * args.rate_n
    parameters = initial_parameters(256, args.hidden, latent, 20261223 + args.rate_n)
    moments = {name: np.zeros_like(value) for name, value in parameters.items()}
    variances = {name: np.zeros_like(value) for name, value in parameters.items()}
    rng = np.random.default_rng(20261223)
    subset = validation_tiles[np.linspace(0, len(validation_tiles) - 1, 8192, dtype=int)]
    history = []
    for step in range(1, args.steps + 1):
        batch = train[rng.integers(0, len(train), args.batch_size)]
        loss = train_step(parameters, moments, variances, step, batch, args.learning_rate)
        if not np.isfinite(loss):
            raise FloatingPointError("non-finite training loss")
        if step == 1 or step % 500 == 0 or step == args.steps:
            validation_mse = float(np.mean((forward(parameters, subset) - subset) ** 2))
            history.append({"step": step, "train_tile_mse": loss, "validation_tile_mse": validation_mse})
            print(json.dumps(history[-1]), flush=True)
    role_results = []
    for role in validation:
        rows, cols = role["original"].shape
        reconstructed = forward(parameters, role["tiles"], fp16_decoder=True)
        public = inverse_regularize(untile(reconstructed, rows, cols), role["suh"], role["svh"])
        metrics = reconstruction_metrics(role["original"], public)
        role_results.append({"role": role["role"], **metrics, "pair1_relative_mse": role["pair1_relative_mse"],
                             "pair1_cosine": role["pair1_cosine"]})
        print(json.dumps(role_results[-1]), flush=True)
    decoder_bytes, bpw = effective_bpw(args.rate_n, parameters)
    result = {
        "method": "256-value tile MLP autoencoder with int8 latents and a shared FP16 decoder",
        "rate_n": args.rate_n, "latent_values_per_tile": latent, "latent_bits_per_value": 8,
        "hidden": args.hidden, "steps": args.steps, "batch_size": args.batch_size,
        "learning_rate": args.learning_rate, "train_indices": train_indices,
        "validation_index": args.validation_index, "activation_calibration": False,
        "routing_calibration": False, "text_calibration": False, "uniform_expert_sampling": True,
        "decoder_bytes": decoder_bytes, "effective_bpw_including_scales_and_shared_decoder": bpw,
        "mean_relative_mse": float(np.mean([role["relative_mse"] for role in role_results])),
        "mean_pair1_relative_mse": float(np.mean([role["pair1_relative_mse"] for role in role_results])),
        "mean_cosine": float(np.mean([role["cosine"] for role in role_results])),
        "history": history, "roles": role_results, "elapsed_seconds": time.monotonic() - started,
        "limitations": ["Small research screen on one held-out expert, not a production codec or full-model quality result."],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(args.output.with_suffix(".npz"), **parameters)
    print(json.dumps({key: value for key, value in result.items() if key not in ("roles", "history")}, indent=2))


if __name__ == "__main__":
    main()
