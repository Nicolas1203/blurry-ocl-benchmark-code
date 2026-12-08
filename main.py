import argparse
import json
import os

import wandb

from trainer import normalize_single_seed, train


DEFAULT_WANDB_PROJECT = "blurry-ocl"
WANDB_MODES = ("online", "offline", "disabled")


def main(argv=None):
    cli_args = setup_parser().parse_args(argv)
    args = _load_experiment_args(cli_args)
    args["seed"] = normalize_single_seed(args["seed"])
    tracking = _resolve_wandb_settings(args)

    init_kwargs = {
        "project": tracking["project"],
        "entity": tracking["entity"],
        "mode": tracking["mode"],
    }
    # A sweep agent supplies its overrides during init. Passing the base config
    # in that case makes it impossible to distinguish those overrides from the
    # defaults when a sweep selects a different JSON config.
    if not args["sweep"]:
        init_kwargs["config"] = args

    run = wandb.init(**init_kwargs)
    try:
        if args["sweep"]:
            sweep_config = dict(run.config)
            args = _apply_sweep_overrides(args, sweep_config)
            args["seed"] = normalize_single_seed(args["seed"])
            # These describe the run that is already active and therefore are
            # launcher controls, not sweepable experiment parameters.
            args["wandb_mode"] = tracking["mode"]
            args["wandb_project"] = tracking["project"]
            args["wandb_entity"] = tracking["entity"]
            run.config.update(args, allow_val_change=True)
        train(args)
    finally:
        if run is not None:
            run.finish()


def _load_experiment_args(cli_args):
    cli_values = vars(cli_args).copy()
    config_path = cli_values.pop("config")
    args = load_json(config_path)
    args["config"] = config_path

    # None means that the option was not supplied on the command line, so the
    # JSON value (if present) remains authoritative. Explicit CLI launcher
    # options take precedence over the experiment file.
    for key, value in cli_values.items():
        if value is not None:
            args[key] = value
    args.setdefault("sweep", False)
    return args


def _apply_sweep_overrides(base_args, sweep_config):
    """Merge configs in increasing precedence: base, selected JSON, sweep."""
    effective_args = dict(base_args)
    selected_config = sweep_config.get("config")
    if selected_config:
        effective_args.update(load_json(selected_config))
    effective_args.update(sweep_config)
    effective_args["sweep"] = True
    return effective_args


def _resolve_wandb_settings(args):
    is_sweep = bool(args.get("sweep", False))
    default_mode = "online" if is_sweep else "disabled"
    mode = args.get("wandb_mode") or os.environ.get("WANDB_MODE") or default_mode
    mode = str(mode).lower()
    if mode not in WANDB_MODES:
        raise ValueError(
            "wandb_mode must be one of {}, got {!r}".format(WANDB_MODES, mode)
        )
    if is_sweep and mode != "online":
        raise ValueError(
            "W&B sweeps require wandb_mode='online' so the agent can receive "
            "its parameter overrides."
        )

    project = (
        args.get("wandb_project")
        or os.environ.get("WANDB_PROJECT")
        or DEFAULT_WANDB_PROJECT
    )
    entity = args.get("wandb_entity") or os.environ.get("WANDB_ENTITY") or None
    args["wandb_mode"] = mode
    args["wandb_project"] = project
    args["wandb_entity"] = entity
    return {"mode": mode, "project": project, "entity": entity}


def load_json(setting_path):
    with open(setting_path, encoding="utf-8") as data_file:
        return json.load(data_file)


def setup_parser():
    parser = argparse.ArgumentParser(
        description="Online Continual Learning with Blurry Boundaries."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="./exps/er.json",
        help="JSON file of experiment settings.",
    )
    parser.add_argument(
        "--sweep",
        action="store_true",
        default=None,
        help="Run as a W&B sweep agent (requires online mode).",
    )
    parser.add_argument(
        "--wandb-mode",
        choices=WANDB_MODES,
        default=None,
        help="W&B mode. Regular runs default to disabled; sweeps default online.",
    )
    parser.add_argument(
        "--wandb-project",
        default=None,
        help="W&B project (or set WANDB_PROJECT).",
    )
    parser.add_argument(
        "--wandb-entity",
        default=None,
        help="Optional W&B entity/team (or set WANDB_ENTITY).",
    )
    return parser


if __name__ == "__main__":
    main()
