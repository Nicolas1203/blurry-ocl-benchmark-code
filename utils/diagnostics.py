from __future__ import annotations

import math
from typing import Iterable

import torch
from torch.nn import functional as F
import wandb


def diagnostics_enabled(args: dict) -> bool:
    return bool(args.get("diagnostics", False) or args.get("diagnostics_enabled", False))


def diagnostic_interval(args: dict, default: int = 10) -> int:
    try:
        return max(1, int(args.get("diagnostic_interval", default)))
    except (TypeError, ValueError):
        return default


def get_diagnostic_state(owner) -> dict:
    """Return a per-learner state dict used by streaming diagnostics."""
    if not hasattr(owner, "_diagnostic_state"):
        owner._diagnostic_state = {}
    return owner._diagnostic_state


def _should_log(args: dict, *, step: int, force: bool = False) -> bool:
    if not diagnostics_enabled(args):
        return False
    return force or step % diagnostic_interval(args) == 0


def _as_int_list(values: Iterable) -> list[int]:
    out = []
    for value in values:
        if isinstance(value, torch.Tensor):
            if value.numel() != 1:
                out.extend(_as_int_list(value.detach().cpu().view(-1).tolist()))
                continue
            value = value.detach().cpu().item()
        out.append(int(value))
    return out


def extract_memory_labels(buffer) -> torch.Tensor:
    """Return labels stored in the supported buffer implementations."""
    if buffer is None:
        return torch.empty(0, dtype=torch.long)

    if isinstance(buffer, list):
        labels = []
        for item in buffer:
            if isinstance(item, dict):
                label = item.get("label", item.get("target", item.get("trgt")))
            elif isinstance(item, (tuple, list)) and len(item) >= 2:
                label = item[1]
            else:
                label = None
            if label is None:
                continue
            labels.extend(_as_int_list(torch.as_tensor(label).view(-1)))
        return torch.tensor(labels, dtype=torch.long)

    if hasattr(buffer, "buffer_labels"):
        labels = buffer.buffer_labels.detach().cpu().long()
        limit = int(min(getattr(buffer, "n_added_so_far", labels.numel()), labels.numel()))
        labels = labels[:limit]
        return labels[labels >= 0]

    if hasattr(buffer, "data"):
        all_labels = []
        for label, cls_data in buffer.data.items():
            n_items = len(cls_data.get("imgs", []))
            if n_items:
                all_labels.extend([int(label)] * n_items)
        return torch.tensor(all_labels, dtype=torch.long)

    return torch.empty(0, dtype=torch.long)


def log_memory_diagnostics(
    args: dict,
    *,
    method: str,
    buffer,
    seen_classes,
    nb_classes: int,
    task: int,
    batch: int,
    step: int,
    force: bool = False,
) -> None:
    if not _should_log(args, step=step, force=force):
        return

    labels = extract_memory_labels(buffer)
    seen = sorted(set(_as_int_list(seen_classes)))
    if not seen and labels.numel() > 0:
        seen = sorted(set(labels.tolist()))

    counts = torch.bincount(labels.clamp_min(0), minlength=nb_classes).float()
    selected = counts[seen] if seen else torch.empty(0)
    memory_size = int(labels.numel())
    seen_count = len(seen)
    present_count = int((selected > 0).sum().item()) if selected.numel() else 0
    coverage = present_count / seen_count if seen_count else 0.0

    if memory_size > 0 and seen_count > 0:
        props = selected / memory_size
        uniform = torch.full_like(props, 1.0 / seen_count)
        l1_to_uniform = 0.5 * torch.sum(torch.abs(props - uniform)).item()
        mean_count = selected.mean().item()
        cv = selected.std(unbiased=False).item() / mean_count if mean_count > 0 else 0.0
        nonzero_props = props[props > 0]
        entropy = -torch.sum(nonzero_props * torch.log(nonzero_props)).item()
        entropy_norm = entropy / math.log(seen_count) if seen_count > 1 else 1.0
        min_count = int(selected.min().item())
        max_count = int(selected.max().item())
    else:
        l1_to_uniform = 0.0
        cv = 0.0
        entropy_norm = 0.0
        min_count = 0
        max_count = 0

    balance_threshold = float(args.get("diagnostic_balance_l1_threshold", 0.10))
    balanced = int(seen_count > 0 and coverage == 1.0 and l1_to_uniform <= balance_threshold)

    wandb.log(
        {
            "diagnostics/memory_size": memory_size,
            "diagnostics/memory_seen_classes": seen_count,
            "diagnostics/memory_classes_present": present_count,
            "diagnostics/memory_seen_class_coverage": coverage,
            "diagnostics/memory_l1_to_uniform": l1_to_uniform,
            "diagnostics/memory_count_cv": cv,
            "diagnostics/memory_entropy_norm": entropy_norm,
            "diagnostics/memory_min_count_seen": min_count,
            "diagnostics/memory_max_count_seen": max_count,
            "diagnostics/memory_balance_ready": balanced,
            "diagnostics/task_window": task,
            "diagnostics/batch_in_window": batch,
            "diagnostics/step": step,
            "diagnostics/method_is_rainbow": int(method == "rainbow"),
            "diagnostics/method_is_reservoir": int(method in {"er", "derpp", "mkd", "mvp", "pdfk", "wptp"}),
        }
    )


def _to_feature_matrix(features: torch.Tensor) -> torch.Tensor:
    features = features.detach().float()
    if features.dim() > 2:
        features = features.flatten(start_dim=1)
    return features.cpu()


def _cosine_distance(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(1.0 - F.cosine_similarity(a.view(1, -1), b.view(1, -1), dim=1).item())


def fixed_probe_representation_drift_metrics(
    current: torch.Tensor,
    previous: torch.Tensor,
    labels: torch.Tensor,
    *,
    old_class_count: int,
    initial: torch.Tensor | None = None,
) -> dict[str, float | int]:
    """Measure representation movement on the same fixed probe images.

    The MKD paper defines feature drift as the L2 change in penultimate
    representations of old images under consecutive model states.  We retain
    that raw L2 view and add per-sample, relative-L2, and cosine summaries so
    degrees can be compared without conflating drift with probe-set size or
    feature scale.
    """
    current = _to_feature_matrix(current)
    previous = _to_feature_matrix(previous)
    labels = labels.detach().cpu().long().view(-1)
    if current.shape != previous.shape:
        raise ValueError(
            "fixed-probe feature shape changed: {} != {}".format(
                tuple(current.shape), tuple(previous.shape)
            )
        )
    if current.shape[0] != labels.numel():
        raise ValueError(
            "fixed-probe labels/features mismatch: {} != {}".format(
                labels.numel(), current.shape[0]
            )
        )

    initial_features = None
    if initial is not None:
        initial_features = _to_feature_matrix(initial)
        if initial_features.shape != current.shape:
            raise ValueError(
                "fixed-probe initial feature shape changed: {} != {}".format(
                    tuple(initial_features.shape), tuple(current.shape)
                )
            )

    metrics: dict[str, float | int] = {
        "diagnostics/fixed_probe_feature_dim": int(current.shape[1]),
        "diagnostics/fixed_probe_all_count": int(current.shape[0]),
    }

    scopes = {
        "all": torch.ones(labels.numel(), dtype=torch.bool),
        "old": labels < int(max(0, old_class_count)),
    }
    for scope, mask in scopes.items():
        count = int(mask.sum().item())
        metrics[f"diagnostics/fixed_probe_{scope}_count"] = count
        if count == 0:
            continue

        now = current[mask]
        before = previous[mask]
        difference = now - before
        sample_l2 = torch.linalg.vector_norm(difference, dim=1)
        before_norm = torch.linalg.vector_norm(before, dim=1).clamp_min(1e-12)
        cosine = 1.0 - F.cosine_similarity(now, before, dim=1)
        metrics.update(
            {
                f"diagnostics/fixed_probe_{scope}_frobenius_l2": float(
                    torch.linalg.vector_norm(difference).item()
                ),
                f"diagnostics/fixed_probe_{scope}_mean_sample_l2": float(
                    sample_l2.mean().item()
                ),
                f"diagnostics/fixed_probe_{scope}_relative_l2": float(
                    (sample_l2 / before_norm).mean().item()
                ),
                f"diagnostics/fixed_probe_{scope}_cosine_distance": float(
                    cosine.mean().item()
                ),
            }
        )

        if initial_features is not None:
            start = initial_features[mask]
            cumulative_difference = now - start
            cumulative_sample_l2 = torch.linalg.vector_norm(
                cumulative_difference, dim=1
            )
            start_norm = torch.linalg.vector_norm(start, dim=1).clamp_min(1e-12)
            cumulative_cosine = 1.0 - F.cosine_similarity(now, start, dim=1)
            metrics.update(
                {
                    f"diagnostics/fixed_probe_{scope}_cumulative_mean_sample_l2": float(
                        cumulative_sample_l2.mean().item()
                    ),
                    f"diagnostics/fixed_probe_{scope}_cumulative_relative_l2": float(
                        (cumulative_sample_l2 / start_norm).mean().item()
                    ),
                    f"diagnostics/fixed_probe_{scope}_cumulative_cosine_distance": float(
                        cumulative_cosine.mean().item()
                    ),
                }
            )

    return metrics


def log_feature_drift_diagnostics(
    args: dict,
    *,
    method: str,
    features: torch.Tensor,
    labels: torch.Tensor,
    state: dict,
    task: int,
    batch: int,
    step: int,
    force: bool = False,
) -> None:
    """Track stream feature-centroid drift across diagnostic checkpoints.

    Two complementary views are logged:
    - batch centroid drift: current batch centroid vs previous diagnostic batch;
    - revisited-class drift: current class centroid vs previous centroid for the
      same class, only for classes that reappear.
    """
    if features is None or labels is None:
        return
    if not _should_log(args, step=step, force=force):
        return

    feats = _to_feature_matrix(features)
    labels = labels.detach().cpu().long().view(-1)
    if feats.numel() == 0 or labels.numel() == 0:
        return

    centroid = feats.mean(dim=0)
    prev_centroid = state.get("feature_prev_centroid")
    batch_cos = 0.0
    batch_l2 = 0.0
    if prev_centroid is not None and prev_centroid.numel() == centroid.numel():
        batch_cos = _cosine_distance(centroid, prev_centroid)
        batch_l2 = float(torch.norm(centroid - prev_centroid, p=2).item())
    state["feature_prev_centroid"] = centroid

    class_state = state.setdefault("feature_class_centroids", {})
    class_cos_drifts = []
    class_l2_drifts = []
    for label in sorted(set(labels.tolist())):
        mask = labels == label
        if not mask.any():
            continue
        class_centroid = feats[mask].mean(dim=0)
        prev = class_state.get(int(label))
        if prev is not None and prev.numel() == class_centroid.numel():
            class_cos_drifts.append(_cosine_distance(class_centroid, prev))
            class_l2_drifts.append(float(torch.norm(class_centroid - prev, p=2).item()))
        class_state[int(label)] = class_centroid

    wandb.log(
        {
            "diagnostics/feature_batch_centroid_cosine_drift": batch_cos,
            "diagnostics/feature_batch_centroid_l2_drift": batch_l2,
            "diagnostics/feature_class_centroid_cosine_drift_mean": (
                float(torch.tensor(class_cos_drifts).mean().item()) if class_cos_drifts else 0.0
            ),
            "diagnostics/feature_class_centroid_l2_drift_mean": (
                float(torch.tensor(class_l2_drifts).mean().item()) if class_l2_drifts else 0.0
            ),
            "diagnostics/feature_revisited_classes": len(class_cos_drifts),
            "diagnostics/feature_batch_classes": len(set(labels.tolist())),
            "diagnostics/task_window": task,
            "diagnostics/batch_in_window": batch,
            "diagnostics/step": step,
            "diagnostics/method": str(method),
        }
    )


def _unwrap_module(module):
    return module.module if hasattr(module, "module") else module


def _classifier_modules(model=None, modules=None) -> list:
    out = []
    if model is not None:
        base = _unwrap_module(model)
        if hasattr(base, "fc") and base.fc is not None:
            out.append(base.fc)
    if modules is not None:
        if isinstance(modules, (list, tuple, torch.nn.ModuleList)):
            out.extend(list(modules))
        else:
            out.append(modules)
    return out


def _gradient_vector(modules: list, max_values: int) -> torch.Tensor:
    chunks = []
    for module in modules:
        if module is None:
            continue
        for param in module.parameters():
            if param.grad is not None:
                chunks.append(param.grad.detach().float().flatten().cpu())
    if not chunks:
        return torch.empty(0)
    vector = torch.cat(chunks)
    if max_values > 0 and vector.numel() > max_values:
        idx = torch.linspace(0, vector.numel() - 1, steps=max_values).long()
        vector = vector[idx]
    return vector


def _gradient_count_sketch(vector: torch.Tensor, size: int) -> torch.Tensor:
    """Return a deterministic, normalized sketch for cross-run comparison.

    Adjacent minibatch gradients are often nearly orthogonal in the full
    classifier space, which makes their cosine distance saturate around one.
    A small CountSketch lets paired runs compare gradients at matched progress
    without uploading the full gradient vector to W&B.
    """
    if size <= 0 or vector.numel() == 0:
        return torch.empty(0)

    indices = torch.arange(vector.numel(), dtype=torch.int64)
    buckets = ((indices * 1103515245 + 12345) % 2147483647) % size
    signs = torch.where(
        ((indices * 2654435761 + 1013904223) % 2) == 0,
        1.0,
        -1.0,
    )
    sketch = torch.zeros(size, dtype=torch.float32)
    sketch.scatter_add_(0, buckets, vector.float() * signs)
    norm = torch.norm(sketch, p=2)
    if norm > 0:
        sketch = sketch / norm
    return sketch


def log_gradient_drift_diagnostics(
    args: dict,
    *,
    method: str,
    state: dict,
    task: int,
    batch: int,
    step: int,
    model=None,
    modules=None,
    force: bool = False,
) -> None:
    """Track classifier-gradient change, coherence, and an optional sketch."""
    if not _should_log(args, step=step, force=force):
        return
    classifier_modules = _classifier_modules(model=model, modules=modules)
    if not classifier_modules:
        return

    max_values = int(args.get("diagnostic_gradient_max_values", 200000))
    grad = _gradient_vector(classifier_modules, max_values=max_values)
    if grad.numel() == 0:
        return

    prev = state.get("last_layer_grad_vector")
    grad_cos = 0.0
    grad_l2 = 0.0
    grad_similarity = 1.0
    if prev is not None and prev.numel() == grad.numel():
        grad_cos = _cosine_distance(grad, prev)
        grad_similarity = 1.0 - grad_cos
        grad_l2 = float(torch.norm(grad - prev, p=2).item())
    state["last_layer_grad_vector"] = grad

    previous_task = state.get("last_layer_grad_task")
    window_start = state.get("last_layer_grad_window_start")
    if previous_task != task or window_start is None or window_start.numel() != grad.numel():
        window_start = grad.clone()
        state["last_layer_grad_window_start"] = window_start
        state["last_layer_grad_task"] = task
    window_start_similarity = 1.0 - _cosine_distance(grad, window_start)

    ema = state.get("last_layer_grad_ema")
    ema_similarity = 1.0
    if ema is not None and ema.numel() == grad.numel():
        ema_similarity = 1.0 - _cosine_distance(grad, ema)
    ema_beta = float(args.get("diagnostic_gradient_ema_beta", 0.9))
    if ema is None or ema.numel() != grad.numel():
        state["last_layer_grad_ema"] = grad.clone()
    else:
        state["last_layer_grad_ema"] = ema_beta * ema + (1.0 - ema_beta) * grad

    sketch_size = int(args.get("diagnostic_gradient_sketch_size", 0))
    sketch = _gradient_count_sketch(grad, sketch_size)
    sketch_metrics = {
        f"diagnostics/last_layer_grad_sketch_{idx:03d}": float(value)
        for idx, value in enumerate(sketch.tolist())
    }

    wandb.log(
        {
            "diagnostics/last_layer_grad_norm": float(torch.norm(grad, p=2).item()),
            "diagnostics/last_layer_grad_cosine_change": grad_cos,
            "diagnostics/last_layer_grad_cosine_similarity_previous": grad_similarity,
            "diagnostics/last_layer_grad_cosine_similarity_window_start": window_start_similarity,
            "diagnostics/last_layer_grad_cosine_similarity_ema": ema_similarity,
            "diagnostics/last_layer_grad_l2_change": grad_l2,
            "diagnostics/last_layer_grad_values": int(grad.numel()),
            "diagnostics/task_window": task,
            "diagnostics/batch_in_window": batch,
            "diagnostics/step": step,
            "diagnostics/method": str(method),
            **sketch_metrics,
        }
    )


def log_wptp_task_inference_diagnostics(
    args: dict,
    *,
    inferred_task_ids: torch.Tensor,
    state: dict,
    task: int,
    batch: int,
    step: int,
    force: bool = False,
) -> None:
    """Log WPTP head/task inference stability diagnostics."""
    if not _should_log(args, step=step, force=force):
        return
    ids = inferred_task_ids.detach().cpu().long().view(-1)
    if ids.numel() == 0:
        return

    counts = torch.bincount(ids, minlength=int(max(ids.max().item() + 1, task + 1))).float()
    props = counts / max(1, ids.numel())
    nonzero = props[props > 0]
    entropy = -torch.sum(nonzero * torch.log(nonzero)).item()
    entropy_norm = entropy / math.log(len(nonzero)) if len(nonzero) > 1 else 0.0

    prev_majority = state.get("wptp_prev_majority_head")
    majority_head = int(torch.argmax(counts).item())
    state["wptp_prev_majority_head"] = majority_head

    wandb.log(
        {
            "diagnostics/wptp_inferred_head_unique": int((counts > 0).sum().item()),
            "diagnostics/wptp_inferred_head_entropy_norm": float(entropy_norm),
            "diagnostics/wptp_inferred_current_window_rate": float((ids == task).float().mean().item()),
            "diagnostics/wptp_inferred_majority_head": majority_head,
            "diagnostics/wptp_majority_head_changed": int(prev_majority is not None and prev_majority != majority_head),
            "diagnostics/task_window": task,
            "diagnostics/batch_in_window": batch,
            "diagnostics/step": step,
            "diagnostics/method": "wptp",
        }
    )


def _class_task_ids(labels: torch.Tensor, args: dict) -> torch.Tensor:
    labels = labels.detach().cpu().long()
    init_cls = int(args.get("init_cls", args.get("increment", 1)))
    increment = max(1, int(args.get("increment", 1)))
    task_ids = torch.zeros_like(labels)
    after_init = labels >= init_cls
    task_ids[after_init] = 1 + ((labels[after_init] - init_cls) // increment)
    return task_ids


def log_confusion_recency_diagnostics(
    args: dict,
    *,
    y_true,
    y_pred,
    task: int,
    step: int,
    force: bool = False,
) -> None:
    """Log compact task-recency bias metrics from evaluation predictions."""
    if not _should_log(args, step=step, force=force):
        return

    true = torch.as_tensor(y_true).long().view(-1)
    pred = torch.as_tensor(y_pred).long()
    if pred.dim() > 1:
        pred = pred[:, 0]
    pred = pred.view(-1)
    if true.numel() == 0 or pred.numel() == 0:
        return

    true_task = _class_task_ids(true, args)
    pred_task = _class_task_ids(pred, args)
    correct = pred.eq(true)
    errors = ~correct
    delta = (pred_task - true_task).float()

    log_data = {
        "diagnostics/confusion_accuracy": float(correct.float().mean().item()),
        "diagnostics/confusion_pred_task_minus_true_task_mean": float(delta.mean().item()),
        "diagnostics/confusion_pred_newer_task_rate": float((delta > 0).float().mean().item()),
        "diagnostics/confusion_pred_older_task_rate": float((delta < 0).float().mean().item()),
        "diagnostics/confusion_pred_same_task_rate": float((delta == 0).float().mean().item()),
        "diagnostics/confusion_error_newer_task_rate": (
            float((delta[errors] > 0).float().mean().item()) if errors.any() else 0.0
        ),
        "diagnostics/confusion_error_older_task_rate": (
            float((delta[errors] < 0).float().mean().item()) if errors.any() else 0.0
        ),
        "diagnostics/confusion_error_same_task_rate": (
            float((delta[errors] == 0).float().mean().item()) if errors.any() else 0.0
        ),
        "diagnostics/confusion_pred_current_window_rate": float((pred_task == task).float().mean().item()),
        "diagnostics/confusion_true_current_window_rate": float((true_task == task).float().mean().item()),
        "diagnostics/task_window": task,
        "diagnostics/step": step,
    }

    if bool(args.get("diagnostic_log_task_confusion_matrix", False)):
        n_tasks = int(max(true_task.max().item(), pred_task.max().item(), task) + 1)
        matrix = torch.zeros(n_tasks, n_tasks, dtype=torch.float)
        for t, p in zip(true_task.tolist(), pred_task.tolist()):
            matrix[t, p] += 1
        matrix = matrix / max(1, true.numel())
        for t in range(n_tasks):
            for p in range(n_tasks):
                value = float(matrix[t, p].item())
                if value > 0:
                    log_data[f"diagnostics/task_confusion_true{t}_pred{p}"] = value

    if bool(args.get("diagnostic_log_class_confusion_table", False)):
        pairs = torch.stack([true, pred], dim=1)
        unique_pairs, counts = torch.unique(pairs, dim=0, return_counts=True)
        table = wandb.Table(columns=["true_class", "pred_class", "count", "task_window"])
        for pair, count in zip(unique_pairs.tolist(), counts.tolist()):
            table.add_data(int(pair[0]), int(pair[1]), int(count), int(task))
        log_data["diagnostics/class_confusion_table"] = table

    wandb.log(log_data)


def log_olora_batch_diagnostics(
    args: dict,
    *,
    task: int,
    batch: int,
    step: int,
    samples_seen: int,
    loss_mean: float,
    loss_variance: float,
    hard_buffer_size: int,
    exposed_classes_count: int,
    detection_count: int,
    force: bool = False,
) -> None:
    if not diagnostics_enabled(args):
        return
    if not force and step % diagnostic_interval(args) != 0:
        return
    wandb.log(
        {
            "diagnostics/olora_loss_window_mean": float(loss_mean),
            "diagnostics/olora_loss_window_variance": float(loss_variance),
            "diagnostics/olora_hard_buffer_size": int(hard_buffer_size),
            "diagnostics/olora_exposed_classes": int(exposed_classes_count),
            "diagnostics/olora_detection_count": int(detection_count),
            "diagnostics/olora_samples_seen": int(samples_seen),
            "diagnostics/task_window": task,
            "diagnostics/batch_in_window": batch,
            "diagnostics/step": step,
        }
    )


def log_olora_detection_event(
    args: dict,
    *,
    task: int,
    batch: int,
    num_batches: int,
    step: int,
    samples_seen: int,
    loss_mean: float,
    loss_variance: float,
    hard_buffer_size: int,
    exposed_classes_count: int,
    detection_count: int,
) -> None:
    if not diagnostics_enabled(args):
        return
    frac = batch / max(1, num_batches - 1)
    wandb.log(
        {
            "diagnostics/olora_detection_event": 1,
            "diagnostics/olora_detection_task_window": task,
            "diagnostics/olora_detection_batch": batch,
            "diagnostics/olora_detection_window_frac": frac,
            "diagnostics/olora_detection_step": step,
            "diagnostics/olora_detection_samples_seen": int(samples_seen),
            "diagnostics/olora_detection_loss_mean": float(loss_mean),
            "diagnostics/olora_detection_loss_variance": float(loss_variance),
            "diagnostics/olora_detection_hard_buffer_size": int(hard_buffer_size),
            "diagnostics/olora_detection_exposed_classes": int(exposed_classes_count),
            "diagnostics/olora_detection_count": int(detection_count),
            "diagnostics/task_window": task,
            "diagnostics/batch_in_window": batch,
            "diagnostics/step": step,
        }
    )


def log_olora_window_summary(
    args: dict,
    *,
    task: int,
    num_batches: int,
    detection_batches: list[int],
    detection_count: int,
    exposed_classes_count: int,
) -> None:
    if not diagnostics_enabled(args):
        return
    first = detection_batches[0] if detection_batches else -1
    last = detection_batches[-1] if detection_batches else -1
    wandb.log(
        {
            "diagnostics/olora_window_detection_count": len(detection_batches),
            "diagnostics/olora_window_has_detection": int(bool(detection_batches)),
            "diagnostics/olora_window_first_detection_batch": first,
            "diagnostics/olora_window_last_detection_batch": last,
            "diagnostics/olora_window_first_detection_frac": (
                first / max(1, num_batches - 1) if first >= 0 else -1
            ),
            "diagnostics/olora_detection_count": int(detection_count),
            "diagnostics/olora_exposed_classes": int(exposed_classes_count),
            "diagnostics/task_window": task,
        }
    )
