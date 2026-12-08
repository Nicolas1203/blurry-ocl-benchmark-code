import sys
import json
import logging
import random
import re
import tempfile
import torch
from utils import factory
from utils.data_manager import DataManager
from utils.toolkit import count_parameters
import os
import numpy as np
import wandb
from utils.continual_metrics import (
    final_accuracy,
    final_forgetting,
    weighted_anytime_accuracy,
)
from utils.reproducibility import (
    ReproducibilityRecorder,
    configure_deterministic_runtime,
)
torch.multiprocessing.set_sharing_strategy('file_system')
_RUNTIME_CONFIGURED = False


def _wandb_log(values):
    """Log only when the caller has explicitly initialized a W&B run."""
    if getattr(wandb, "run", None) is None:
        return False
    wandb.log(values)
    return True


def normalize_single_seed(value):
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise ValueError(
                "Each process must run exactly one seed; got {}. Launch one "
                "process per seed to keep run state and tracking isolated.".format(
                    list(value)
                )
            )
        value = value[0]
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("seed must be an integer, got {!r}".format(value)) from exc


def _safe_filename_part(value):
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(value)).strip(".-")
    return cleaned or "run"


def _write_result_summary(args, values):
    """Atomically write the stable, machine-readable result for one run."""
    results_dir = os.path.expanduser(
        os.fspath(args.get("results_dir") or "artifacts/results")
    )
    os.makedirs(results_dir, exist_ok=True)
    filename = "{}__{}__{}__seed-{}.json".format(
        _safe_filename_part(args.get("prefix", "run")),
        _safe_filename_part(args["model_name"]),
        _safe_filename_part(args["dataset"]),
        int(args["seed"]),
    )
    result_path = os.path.join(results_dir, filename)
    summary = {
        "schema_version": 1,
        "seed": int(args["seed"]),
        "method": str(args["model_name"]),
        "dataset": str(args["dataset"]),
        "scenario": str(args["scenario"]),
        "prefix": str(args.get("prefix", "run")),
    }
    summary.update(values)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=results_dir,
            prefix=".{}-".format(filename),
            suffix=".tmp",
            delete=False,
        ) as result_file:
            temporary_path = result_file.name
            json.dump(summary, result_file, indent=2, sort_keys=True)
            result_file.write("\n")
        os.replace(temporary_path, result_path)
        temporary_path = None
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)
    logging.info("Local result summary: %s", result_path)
    return result_path


def _get_runtime_int(args, key, env_key, default, minimum=0):
    value = args.get(key, os.environ.get(env_key, default))
    if value is None:
        value = default

    try:
        value = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("{} must be an integer, got {!r}".format(key, value)) from exc

    if value < minimum:
        raise ValueError("{} must be >= {}, got {}".format(key, minimum, value))

    args[key] = value
    return value


def _configure_runtime(args):
    global _RUNTIME_CONFIGURED

    num_workers = _get_runtime_int(args, "num_workers", "SURVEY_NUM_WORKERS", 2)
    torch_num_threads = _get_runtime_int(args, "torch_num_threads", "SURVEY_TORCH_NUM_THREADS", 1, minimum=1)
    torch_num_interop_threads = _get_runtime_int(
        args,
        "torch_num_interop_threads",
        "SURVEY_TORCH_NUM_INTEROP_THREADS",
        1,
        minimum=1,
    )

    args["pin_memory"] = bool(args.get("pin_memory", True))

    torch.set_num_threads(torch_num_threads)
    if not _RUNTIME_CONFIGURED:
        try:
            torch.set_num_interop_threads(torch_num_interop_threads)
        except RuntimeError as exc:
            logging.warning(
                "Could not set torch_num_interop_threads to %s: %s",
                torch_num_interop_threads,
                exc,
            )
        _RUNTIME_CONFIGURED = True

    logging.info(
        "Runtime settings: num_workers=%s, torch_num_threads=%s, torch_num_interop_threads=%s, pin_memory=%s",
        num_workers,
        torch_num_threads,
        torch_num_interop_threads,
        args["pin_memory"],
    )

def train(args):
    args = dict(args)
    args["seed"] = normalize_single_seed(args["seed"])
    owned_run = None
    if getattr(wandb, "run", None) is None:
        # Keep the programmatic trainer API safe too. Disabled mode supplies a
        # no-network sink for model-level wandb.log calls without requiring an
        # account or changing the local JSON result path.
        owned_run = wandb.init(
            project=args.get("wandb_project", "blurry-ocl"),
            entity=args.get("wandb_entity"),
            mode=args.get("wandb_mode", "disabled"),
            config=args,
        )
    try:
        _train(args)
    finally:
        if owned_run is not None:
            owned_run.finish()


def _train(args):

    init_cls = 0 if args ["init_cls"] == args["increment"] else args["init_cls"]
    logs_name = "logs/{}/{}/{}/{}".format(args["model_name"],args["dataset"], init_cls, args['increment'])

    if not os.path.exists(logs_name):
        os.makedirs(logs_name)

    logfilename = "logs/{}/{}/{}/{}/{}_{}_{}".format(
        args["model_name"],
        args["dataset"],
        init_cls,
        args["increment"],
        args["prefix"],
        args["seed"],
        args["backbone_type"],
    )
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(filename)s] => %(message)s",
        handlers=[
            logging.FileHandler(filename=logfilename + ".log"),
            logging.StreamHandler(sys.stdout),
        ],
    )

    _configure_runtime(args)
    configure_deterministic_runtime(args)
    _set_random(args["seed"])
    _set_device(args)
    print_args(args)

    data_manager = DataManager(
        args["dataset"],
        args["shuffle"],
        args["seed"],
        args["init_cls"],
        args["increment"],
        args,
        blurry=args['scenario'] != "incremental",
    )
    args["nb_classes"] = data_manager.nb_classes # update args
    args["nb_tasks"] = data_manager.nb_tasks
    model = factory.get_model(args["model_name"], args)
    reproducibility = ReproducibilityRecorder(args, data_manager, model)

    cnn_curve, nme_curve = {"top1": [], "top5": []}, {"top1": [], "top5": []}
    cnn_window_batch_weights = []
    cnn_matrix, nme_matrix = [], []
    per_class_matrix = []
    max_per_class = [0.0] * data_manager.nb_classes
    max_group = []
    remaining_classes = max(0, data_manager.nb_classes - args["init_cls"])
    n_tasks = 1 + (
        remaining_classes + args["increment"] - 1
    ) // args["increment"]
    run_n_tasks = n_tasks
    if args.get("smoke_max_tasks") not in (None, ""):
        run_n_tasks = min(n_tasks, int(args["smoke_max_tasks"]))
        if run_n_tasks < 1:
            raise ValueError("smoke_max_tasks must be >= 1")
        logging.warning(
            "SMOKE VALIDATION: running only %s/%s stream windows",
            run_n_tasks,
            n_tasks,
        )
    for task in range(run_n_tasks):
        logging.info("All params: {}".format(count_parameters(model._network)))
        logging.info(
            "Trainable params: {}".format(count_parameters(model._network, True))
        )
        model.incremental_train(data_manager, n_tasks=n_tasks)
        try:
            window_batches = max(1, int(len(model.train_loader)))
        except (AttributeError, TypeError, ValueError):
            window_batches = 1
        cnn_accy, nme_accy = model.eval_task()
        model.log_fixed_probe_representation_drift(data_manager)
        model.after_task()

        if nme_accy is not None:
            logging.info("CNN: {}".format(cnn_accy["grouped"]))
            logging.info("NME: {}".format(nme_accy["grouped"]))

            cnn_keys = [key for key in cnn_accy["grouped"].keys() if '-' in key]
            cnn_values = [cnn_accy["grouped"][key] for key in cnn_keys]
            cnn_matrix.append(cnn_values)

            nme_keys = [key for key in nme_accy["grouped"].keys() if '-' in key]
            nme_values = [nme_accy["grouped"][key] for key in nme_keys]
            nme_matrix.append(nme_values)

            cnn_curve["top1"].append(cnn_accy["top1"])
            cnn_curve["top5"].append(cnn_accy["top5"])

            nme_curve["top1"].append(nme_accy["top1"])
            nme_curve["top5"].append(nme_accy["top5"])

            logging.info("CNN top1 curve: {}".format(cnn_curve["top1"]))
            logging.info("CNN top5 curve: {}".format(cnn_curve["top5"]))
            logging.info("NME top1 curve: {}".format(nme_curve["top1"]))
            logging.info("NME top5 curve: {}\n".format(nme_curve["top5"]))

            print('Average Accuracy (CNN):', sum(cnn_curve["top1"])/len(cnn_curve["top1"]))
            print('Average Accuracy (NME):', sum(nme_curve["top1"])/len(nme_curve["top1"]))

            logging.info("Average Accuracy (CNN): {}".format(sum(cnn_curve["top1"])/len(cnn_curve["top1"])))
            logging.info("Average Accuracy (NME): {}".format(sum(nme_curve["top1"])/len(nme_curve["top1"])))

        else:
            logging.info("No NME accuracy.")
            logging.info("CNN: {}".format(cnn_accy["grouped"]))

            cnn_accy["grouped"]["task"] = task
            _wandb_log(cnn_accy["grouped"])

            cnn_keys = [key for key in cnn_accy["grouped"].keys() if '-' in key]
            cnn_values = [cnn_accy["grouped"][key] for key in cnn_keys]
            cnn_matrix.append(cnn_values)

            cnn_curve["top1"].append(cnn_accy["top1"])
            cnn_curve["top5"].append(cnn_accy["top5"])

            logging.info("CNN top1 curve: {}".format(cnn_curve["top1"]))
            logging.info("CNN top5 curve: {}\n".format(cnn_curve["top5"]))

            _wandb_log({"top1": cnn_curve["top1"][-1], "task": task})
            _wandb_log({"top5": cnn_curve["top5"][-1], "task": task})

            print('Average Accuracy (CNN):', sum(cnn_curve["top1"])/len(cnn_curve["top1"]))
            logging.info("Average Accuracy (CNN): {} \n".format(sum(cnn_curve["top1"])/len(cnn_curve["top1"])))
            _wandb_log({"average_accuracy": sum(cnn_curve["top1"])/len(cnn_curve["top1"]), "task": task})

        cnn_window_batch_weights.append(window_batches)
        current_wai = weighted_anytime_accuracy(
            cnn_curve["top1"],
            cnn_window_batch_weights,
        )
        logging.info("Anytime window batch weights (CNN): {}".format(cnn_window_batch_weights))
        logging.info("Weighted Anytime Accuracy (CNN): {}".format(current_wai))
        _wandb_log({
            "weighted_anytime_accuracy": current_wai,
            "anytime_window_batches": window_batches,
            "anytime_seen_batches": int(sum(cnn_window_batch_weights)),
            "task": task,
        })

        per_class_matrix.append([cnn_accy["per_class"].get(str(c), 0) for c in range(data_manager.nb_classes)])

        observed_classes = min(
            data_manager.nb_classes,
            max(1, getattr(model, "_total_classes", data_manager.nb_classes)),
        )
        for c in range(observed_classes):
            max_per_class[c] = max(max_per_class[c], per_class_matrix[-1][c])
        avg_fgt = final_forgetting(per_class_matrix, observed_classes)
        _wandb_log({"average_forgetting": avg_fgt, "task": task})

        reproducibility.checkpoint(
            data_manager,
            model,
            {
                "task": int(task),
                "top1": float(cnn_curve["top1"][-1]),
                "top5": float(cnn_curve["top5"][-1]),
                "average_accuracy": float(np.mean(cnn_curve["top1"])),
                "weighted_anytime_accuracy": float(current_wai),
                "average_forgetting": float(avg_fgt),
                "window_batches": int(window_batches),
                "seen_batches": int(sum(cnn_window_batch_weights)),
                "observed_classes": int(observed_classes),
                "seen_classes": sorted(
                    int(value) for value in getattr(model, "seen_classes", [])
                ),
                "per_class_accuracy": [
                    float(value) for value in per_class_matrix[-1]
                ],
            },
        )

        # Update max_group
        for i in range(len(cnn_matrix[-1])):
            if i >= len(max_group):
                max_group.append(cnn_matrix[-1][i])
            else:
                max_group[i] = max(max_group[i], cnn_matrix[-1][i])
        # Compute grouped forgetting for old groups
        if len(cnn_matrix[-1]) > 1:
            current_forgetting_group = [max_group[i] - cnn_matrix[-1][i] for i in range(len(cnn_matrix[-1]) - 1)]
            grouped_forgetting_avg = np.mean(current_forgetting_group)
            _wandb_log({"grouped_forgetting": grouped_forgetting_avg, "task": task})

    _log_final_grouped_forgetting(
        "CNN", cnn_matrix, "grouped_forgetting"
    )
    _log_final_grouped_forgetting("NME", nme_matrix, "nme_forgetting")
    if len(per_class_matrix) > 0:
        final_observed_classes = min(
            data_manager.nb_classes,
            max(1, getattr(model, "_total_classes", data_manager.nb_classes)),
        )
        per_class_forgetting = final_forgetting(
            per_class_matrix,
            final_observed_classes,
        )
        final_wai = weighted_anytime_accuracy(
            cnn_curve["top1"],
            cnn_window_batch_weights,
        )
        final_top1 = final_accuracy(cnn_curve["top1"])
        logging.info('Average Forgetting: {}'.format(per_class_forgetting))
        _wandb_log({"average_forgetting": per_class_forgetting})
        final_values = {
            "checkpoint_count": len(cnn_curve["top1"]),
            "final_accuracy": float(final_top1),
            "average_accuracy": float(np.mean(cnn_curve["top1"])),
            "weighted_anytime_accuracy": float(final_wai),
            "average_forgetting": float(per_class_forgetting),
            "window_batch_counts": [
                int(value) for value in cnn_window_batch_weights
            ],
            "top1_curve": [float(value) for value in cnn_curve["top1"]],
        }
        _write_result_summary(args, final_values)
        reproducibility.finish(
            dict(final_values, top1=final_values["final_accuracy"])
        )

def _final_grouped_forgetting(matrix):
    if not matrix:
        return None, None

    group_count = max(len(line) for line in matrix)
    accuracy_table = np.full(
        [group_count, len(matrix)],
        np.nan,
        dtype=float,
    )
    for window_idx, line in enumerate(matrix):
        accuracy_table[:len(line), window_idx] = np.asarray(line, dtype=float)

    old_group_count = min(len(matrix) - 1, group_count)
    if old_group_count == 0:
        return 0.0, accuracy_table

    old_rows = accuracy_table[:old_group_count]
    valid_rows = np.isfinite(old_rows[:, -1]) & np.any(
        np.isfinite(old_rows), axis=1
    )
    if not np.any(valid_rows):
        return 0.0, accuracy_table
    forgetting = np.mean(
        np.nanmax(old_rows[valid_rows], axis=1) - old_rows[valid_rows, -1]
    )
    return float(forgetting), accuracy_table


def _log_final_grouped_forgetting(label, matrix, metric_name):
    forgetting, accuracy_table = _final_grouped_forgetting(matrix)
    if forgetting is None:
        logging.info(
            "Forgetting (%s): unavailable (no %s evaluations).", label, label
        )
        return None

    print("Accuracy Matrix ({}):".format(label))
    print(accuracy_table)
    logging.info("Forgetting (%s): %s", label, forgetting)
    _wandb_log({metric_name: forgetting})
    return forgetting


def _set_device(args):
    configured = args["device"]
    if not isinstance(configured, (list, tuple)):
        configured = [configured]
    if not configured:
        raise ValueError("device must contain at least one device identifier")

    devices = []
    for value in configured:
        if isinstance(value, torch.device):
            devices.append(value)
            continue

        normalized = str(value).strip().lower()
        if normalized in {"-1", "cpu"}:
            devices.append(torch.device("cpu"))
            continue
        if normalized == "cuda" or normalized.startswith("cuda:"):
            devices.append(torch.device(normalized))
            continue

        try:
            index = int(normalized)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "device entries must be -1, cpu, cuda[:index], or a GPU "
                "index; got {!r}".format(value)
            ) from exc
        if index < 0:
            raise ValueError("GPU device indexes must be >= 0, got {}".format(index))
        devices.append(torch.device("cuda:{}".format(index)))

    args["device"] = devices


def _set_random(seed=1):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def print_args(args):
    for key, value in args.items():
        logging.info("{}: {}".format(key, value))
