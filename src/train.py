"""Train baseline models (LogReg, HistGBDT) and 3 MLP architectures across seeds."""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from src.data import load_splits
from src.metrics import CLASSES, aggregate_seed_results, evaluate_predictions, softmax_np
from src.models import (
    ARCHITECTURES,
    JetMLP,
    count_parameters,
    effective_model_size_kb,
    set_seed,
)

DEFAULT_SEEDS = [42, 43, 44, 45, 46]
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")


def predict_torch_probs(
    model: nn.Module,
    X: np.ndarray,
    batch_size: int = 8192,
) -> np.ndarray:
    """Run batched CPU inference and return float64 probabilities."""
    model.eval()
    n = len(X)
    logits_chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            xb = torch.from_numpy(X[start : start + batch_size])
            out = model(xb)
            # Support models returning wrapped tensors (e.g. Brevitas QuantTensor).
            if hasattr(out, "value"):
                out = out.value
            logits_chunks.append(out.detach().cpu().numpy())
    logits = np.concatenate(logits_chunks, axis=0)
    return softmax_np(logits)


def train_torch_model(
    model: nn.Module,
    X_train_t: torch.Tensor,
    y_train_t: torch.Tensor,
    X_val_t: torch.Tensor,
    y_val_t: torch.Tensor,
    epochs: int = 40,
    batch_size: int = 1024,
    lr: float = 3e-3,
    eta_min: float = 1e-5,
    seed: int = 42,
    log_every: int = 10,
    tag: str = "model",
) -> tuple[nn.Module, dict[str, Any]]:
    """Fast contiguous-tensor CPU training loop with best-val-loss checkpointing."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=eta_min
    )
    criterion = nn.CrossEntropyLoss()

    n_train = X_train_t.shape[0]
    gen = torch.Generator().manual_seed(seed)

    best_val_loss = float("inf")
    best_epoch = -1
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float | int]] = []

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, generator=gen)
        loss_sum = 0.0
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            xb = X_train_t[idx]
            yb = y_train_t[idx]
            optimizer.zero_grad(set_to_none=True)
            out = model(xb)
            if hasattr(out, "value"):
                out = out.value
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * len(idx)
        scheduler.step()

        train_loss = loss_sum / n_train
        model.eval()
        with torch.inference_mode():
            val_loss_sum = 0.0
            val_correct = 0
            n_val = X_val_t.shape[0]
            for start in range(0, n_val, 8192):
                xb = X_val_t[start : start + 8192]
                yb = y_val_t[start : start + 8192]
                out = model(xb)
                if hasattr(out, "value"):
                    out = out.value
                val_loss_sum += float(criterion(out, yb).item()) * len(yb)
                val_correct += int((out.argmax(dim=1) == yb).sum().item())
            val_loss = val_loss_sum / n_val
            val_acc = val_correct / n_val

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_acc": val_acc,
            }
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch == epochs or (log_every > 0 and epoch % log_every == 0):
            print(
                f"  [{tag} seed={seed}] ep {epoch:02d}/{epochs} "
                f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
            )

    elapsed = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {
        "train_seconds": float(elapsed),
        "epochs": int(epochs),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val_loss),
        "history_tail": history[-3:],
    }


def _train_logreg(data: dict[str, Any], resume: bool = False) -> dict[str, Any]:
    model_path = MODELS_DIR / "logreg.joblib"
    if resume and model_path.exists():
        print("[train] Reusing cached logreg.joblib...")
        clf = joblib.load(model_path)
        elapsed = 0.0
    else:
        print("[train] Fitting LogisticRegression (deterministic L-BFGS)...")
        t0 = time.perf_counter()
        clf = LogisticRegression(max_iter=1000, solver="lbfgs", C=1.0)
        clf.fit(data["X_train"], data["y_train"])
        elapsed = time.perf_counter() - t0
        joblib.dump(clf, model_path)
    disk_kb = model_path.stat().st_size / 1024.0

    probs = clf.predict_proba(data["X_test"])
    metrics = evaluate_predictions(data["y_test"], probs, classes=CLASSES)

    n_weights = int(clf.coef_.size)
    n_biases = int(clf.intercept_.size)
    n_params = n_weights + n_biases
    eff_kb = (n_params * 32) / 8.0 / 1024.0
    print(
        f"  [logreg] acc={metrics['overall_accuracy']:.4f} "
        f"ece={metrics['calibration_overall']['ece']:.4f} "
        f"size={eff_kb:.3f} KB (disk {disk_kb:.2f} KB) time={elapsed:.1f}s"
    )
    return {
        "name": "logreg",
        "label": "Logistic Regression",
        "family": "baseline",
        "deterministic": True,
        "params": {
            "total_params": n_params,
            "nonzero_params": n_params,
            "total_weights": n_weights,
            "nonzero_weights": n_weights,
            "total_biases": n_biases,
            "nonzero_biases": n_biases,
            "weight_sparsity": 0.0,
        },
        "size": {
            "weight_bits": 32,
            "bias_bits": 32,
            "effective_size_kb": float(eff_kb),
            "dense_size_kb": float(eff_kb),
            "disk_size_kb": float(disk_kb),
        },
        "per_seed": [{"seed": 42, "train_seconds": float(elapsed), "metrics": metrics}],
        "aggregate": aggregate_seed_results([metrics], classes=CLASSES),
    }


def _hist_gbdt_worker(seed: int, resume: bool = False) -> dict[str, Any]:
    torch.set_num_threads(1)
    data = load_splits()
    model_path = MODELS_DIR / f"hist_gbdt_seed{seed}.joblib"
    if resume and model_path.exists():
        clf = joblib.load(model_path)
        elapsed = 0.0
    else:
        t0 = time.perf_counter()
        clf = HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.1,
            max_leaf_nodes=31,
            random_state=seed,
        )
        clf.fit(data["X_train"], data["y_train"])
        elapsed = time.perf_counter() - t0
        joblib.dump(clf, model_path, compress=0)
    disk_kb = model_path.stat().st_size / 1024.0
    n_nodes = sum(
        int(tree.nodes.shape[0])
        for iter_trees in clf._predictors
        for tree in iter_trees
    )
    probs = clf.predict_proba(data["X_test"])
    metrics = evaluate_predictions(data["y_test"], probs, classes=CLASSES)
    return {
        "seed": seed,
        "train_seconds": float(elapsed),
        "disk_size_kb": float(disk_kb),
        "n_tree_nodes": n_nodes,
        "metrics": metrics,
    }


def _train_hist_gbdt(
    data: dict[str, Any],
    seeds: list[int],
    workers: int = 1,
    resume: bool = False,
) -> dict[str, Any]:
    print(f"[train] Fitting HistGradientBoostingClassifier across seeds={seeds} (workers={workers}, resume={resume})...")
    per_seed_by_id: dict[int, dict[str, Any]] = {}
    if workers > 1 and len(seeds) > 1 and not all((MODELS_DIR / f"hist_gbdt_seed{s}.joblib").exists() for s in seeds):
        with ProcessPoolExecutor(max_workers=min(workers, len(seeds))) as ex:
            futs = {ex.submit(_hist_gbdt_worker, s, resume): s for s in seeds}
            for fut in as_completed(futs):
                r = fut.result()
                per_seed_by_id[r["seed"]] = r
                print(
                    f"  [hist_gbdt seed={r['seed']}] acc={r['metrics']['overall_accuracy']:.4f} "
                    f"ece={r['metrics']['calibration_overall']['ece']:.4f} "
                    f"nodes={r['n_tree_nodes']} disk={r['disk_size_kb']:.1f} KB "
                    f"time={r['train_seconds']:.1f}s"
                )
    else:
        for s in seeds:
            r = _hist_gbdt_worker(s, resume)
            per_seed_by_id[s] = r
            print(
                f"  [hist_gbdt seed={s}] acc={r['metrics']['overall_accuracy']:.4f} "
                f"ece={r['metrics']['calibration_overall']['ece']:.4f} "
                f"nodes={r['n_tree_nodes']} disk={r['disk_size_kb']:.1f} KB "
                f"time={r['train_seconds']:.1f}s"
            )

    per_seed = [per_seed_by_id[s] for s in seeds]
    mean_disk_kb = float(np.mean([r["disk_size_kb"] for r in per_seed]))
    mean_nodes = int(round(np.mean([r["n_tree_nodes"] for r in per_seed])))
    return {
        "name": "hist_gbdt",
        "label": "HistGradientBoosting",
        "family": "baseline",
        "deterministic": False,
        "params": {
            "total_params": mean_nodes,
            "nonzero_params": mean_nodes,
            "note": "Mean total histogram tree nodes across seeds",
        },
        "size": {
            "effective_size_kb": mean_disk_kb,
            "dense_size_kb": mean_disk_kb,
            "disk_size_kb": mean_disk_kb,
            "note": "Serialized uncompressed joblib tree bundle size (KiB)",
        },
        "per_seed": per_seed,
        "aggregate": aggregate_seed_results([r["metrics"] for r in per_seed], classes=CLASSES),
    }


def _mlp_worker(
    name: str,
    hidden_dims: tuple[int, ...],
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    resume: bool = False,
) -> dict[str, Any]:
    torch.set_num_threads(1)
    data = load_splits()
    ckpt_path = MODELS_DIR / f"{name}_seed{seed}.pt"
    model = JetMLP(in_features=16, hidden_dims=hidden_dims, num_classes=len(CLASSES))

    if resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["state_dict"])
        info = ckpt["train_info"]
    else:
        X_train_t = torch.from_numpy(data["X_train"])
        y_train_t = torch.from_numpy(data["y_train"])
        X_val_t = torch.from_numpy(data["X_val"])
        y_val_t = torch.from_numpy(data["y_val"])
        set_seed(seed)
        model, info = train_torch_model(
            model,
            X_train_t,
            y_train_t,
            X_val_t,
            y_val_t,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            seed=seed,
            log_every=0,
            tag=name,
        )
        torch.save(
            {
                "arch": name,
                "hidden_dims": list(hidden_dims),
                "seed": seed,
                "state_dict": model.state_dict(),
                "train_info": info,
            },
            ckpt_path,
        )
    probs = predict_torch_probs(model, data["X_test"])
    metrics = evaluate_predictions(data["y_test"], probs, classes=CLASSES)
    param_counts = count_parameters(model)
    size_info = effective_model_size_kb(
        model, weight_bits=32, bias_bits=32, param_counts=param_counts
    )
    size_info["disk_size_kb"] = float(ckpt_path.stat().st_size / 1024.0)
    return {
        "seed": seed,
        "train_info": info,
        "metrics": metrics,
        "param_counts": param_counts,
        "size_info": size_info,
    }


def _train_mlp_arch(
    name: str,
    hidden_dims: tuple[int, ...],
    X_train_t: torch.Tensor,
    y_train_t: torch.Tensor,
    X_val_t: torch.Tensor,
    y_val_t: torch.Tensor,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seeds: list[int],
    epochs: int,
    batch_size: int,
    lr: float,
    sanity_check: bool = False,
    workers: int = 1,
    resume: bool = False,
) -> dict[str, Any]:
    print(f"[train] Training {name} hidden={hidden_dims} across seeds={seeds} (workers={workers}, resume={resume})...")
    per_seed_by_id: dict[int, dict[str, Any]] = {}
    param_counts = None
    size_info = None

    remaining_seeds = list(seeds)
    if sanity_check and remaining_seeds:
        seed0 = remaining_seeds.pop(0)
        ckpt_path = MODELS_DIR / f"{name}_seed{seed0}.pt"
        model = JetMLP(in_features=16, hidden_dims=hidden_dims, num_classes=len(CLASSES))
        if resume and ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            model.load_state_dict(ckpt["state_dict"])
            info = ckpt["train_info"]
        else:
            set_seed(seed0)
            model, info = train_torch_model(
                model,
                X_train_t,
                y_train_t,
                X_val_t,
                y_val_t,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                seed=seed0,
                tag=name,
            )
            torch.save(
                {
                    "arch": name,
                    "hidden_dims": list(hidden_dims),
                    "seed": seed0,
                    "state_dict": model.state_dict(),
                    "train_info": info,
                },
                ckpt_path,
            )
        probs = predict_torch_probs(model, X_test)
        metrics = evaluate_predictions(y_test, probs, classes=CLASSES)
        param_counts = count_parameters(model)
        size_info = effective_model_size_kb(
            model, weight_bits=32, bias_bits=32, param_counts=param_counts
        )
        size_info["disk_size_kb"] = float(ckpt_path.stat().st_size / 1024.0)
        acc = metrics["overall_accuracy"]
        ece = metrics["calibration_overall"]["ece"]
        print(
            f"  [{name} seed={seed0}] TEST acc={acc:.4f} ece={ece:.4f} "
            f"gap={metrics['calibration_overall']['signed_overconfidence']:+.4f} "
            f"best_ep={info['best_epoch']} time={info['train_seconds']:.1f}s"
        )
        if acc < 0.735:
            raise RuntimeError(
                f"SANITY CHECK FAILED: {name} seed={seed0} test accuracy {acc:.4f} is far below 75%!"
            )
        per_seed_by_id[seed0] = {"seed": seed0, "train_info": info, "metrics": metrics}

    # Evaluate cached seeds directly in-process (zero spawn overhead).
    to_train: list[int] = []
    for s in remaining_seeds:
        ckpt_path = MODELS_DIR / f"{name}_seed{s}.pt"
        if resume and ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            model = JetMLP(in_features=16, hidden_dims=hidden_dims, num_classes=len(CLASSES))
            model.load_state_dict(ckpt["state_dict"])
            info = ckpt["train_info"]
            probs = predict_torch_probs(model, X_test)
            m = evaluate_predictions(y_test, probs, classes=CLASSES)
            param_counts = count_parameters(model)
            size_info = effective_model_size_kb(
                model, weight_bits=32, bias_bits=32, param_counts=param_counts
            )
            size_info["disk_size_kb"] = float(ckpt_path.stat().st_size / 1024.0)
            print(
                f"  [{name} seed={s} (cached)] TEST acc={m['overall_accuracy']:.4f} "
                f"ece={m['calibration_overall']['ece']:.4f} "
                f"gap={m['calibration_overall']['signed_overconfidence']:+.4f} "
                f"best_ep={info['best_epoch']}"
            )
            per_seed_by_id[s] = {"seed": s, "train_info": info, "metrics": m}
        else:
            to_train.append(s)

    if to_train:
        if workers > 1 and len(to_train) > 1:
            with ProcessPoolExecutor(max_workers=min(workers, len(to_train))) as ex:
                futs = {
                    ex.submit(_mlp_worker, name, hidden_dims, s, epochs, batch_size, lr, False): s
                    for s in to_train
                }
                for fut in as_completed(futs):
                    r = fut.result()
                    param_counts = r["param_counts"]
                    size_info = r["size_info"]
                    m = r["metrics"]
                    info = r["train_info"]
                    print(
                        f"  [{name} seed={r['seed']}] TEST acc={m['overall_accuracy']:.4f} "
                        f"ece={m['calibration_overall']['ece']:.4f} "
                        f"gap={m['calibration_overall']['signed_overconfidence']:+.4f} "
                        f"best_ep={info['best_epoch']} time={info['train_seconds']:.1f}s"
                    )
                    per_seed_by_id[r["seed"]] = {
                        "seed": r["seed"],
                        "train_info": info,
                        "metrics": m,
                    }
        else:
            for s in to_train:
                r = _mlp_worker(name, hidden_dims, s, epochs, batch_size, lr, False)
                param_counts = r["param_counts"]
                size_info = r["size_info"]
                m = r["metrics"]
                info = r["train_info"]
                print(
                    f"  [{name} seed={s}] TEST acc={m['overall_accuracy']:.4f} "
                    f"ece={m['calibration_overall']['ece']:.4f} "
                    f"gap={m['calibration_overall']['signed_overconfidence']:+.4f} "
                    f"best_ep={info['best_epoch']} time={info['train_seconds']:.1f}s"
                )
                per_seed_by_id[s] = {"seed": s, "train_info": info, "metrics": m}

    per_seed = [per_seed_by_id[s] for s in seeds]
    assert param_counts is not None and size_info is not None
    label_dims = "-".join(str(d) for d in hidden_dims)
    return {
        "name": name,
        "label": f"MLP {label_dims} (FP32)",
        "family": "mlp_fp32" if name == "mlp_64_32_32" else "mlp_small",
        "hidden_dims": list(hidden_dims),
        "params": param_counts,
        "size": size_info,
        "per_seed": per_seed,
        "aggregate": aggregate_seed_results([r["metrics"] for r in per_seed], classes=CLASSES),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train baseline and MLP jet classifiers.")
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--workers", type=int, default=None, help="Parallel worker processes (default: 2 if >1 seed).")
    parser.add_argument("--resume", action="store_true", help="Reuse existing saved model checkpoints.")
    parser.add_argument("--skip-baselines", action="store_true")
    parser.add_argument("--quick", action="store_true", help="Smoke test: 1 seed, 5 epochs.")
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.num_threads)

    seeds = [42] if args.quick else args.seeds
    epochs = 5 if args.quick else args.epochs
    workers = args.workers if args.workers is not None else (2 if len(seeds) > 1 else 1)

    data = load_splits()
    X_train_t = torch.from_numpy(data["X_train"])
    y_train_t = torch.from_numpy(data["y_train"])
    X_val_t = torch.from_numpy(data["X_val"])
    y_val_t = torch.from_numpy(data["y_val"])

    results: dict[str, Any] = {
        "seeds": seeds,
        "epochs": epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "num_threads": args.num_threads,
        "workers": workers,
        "models": {},
    }

    # Always run mlp_64_32_32 seed 0 first as the 75% sanity check required by Step 3.
    results["models"]["mlp_64_32_32"] = _train_mlp_arch(
        "mlp_64_32_32",
        ARCHITECTURES["mlp_64_32_32"],
        X_train_t,
        y_train_t,
        X_val_t,
        y_val_t,
        data["X_test"],
        data["y_test"],
        seeds=seeds,
        epochs=epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        sanity_check=not args.quick,
        workers=workers,
        resume=args.resume,
    )

    if not args.skip_baselines:
        results["models"]["logreg"] = _train_logreg(data, resume=args.resume)
        results["models"]["hist_gbdt"] = _train_hist_gbdt(
            data, seeds=seeds, workers=workers, resume=args.resume
        )

    for name in ("mlp_32_16_16", "mlp_16_8_8"):
        results["models"][name] = _train_mlp_arch(
            name,
            ARCHITECTURES[name],
            X_train_t,
            y_train_t,
            X_val_t,
            y_val_t,
            data["X_test"],
            data["y_test"],
            seeds=seeds,
            epochs=epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            sanity_check=False,
            workers=workers,
            resume=args.resume,
        )

    out_path = RESULTS_DIR / "baselines_and_mlps.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[train] Saved {out_path}")


if __name__ == "__main__":
    main()
