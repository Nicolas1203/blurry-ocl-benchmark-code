import json
import os
import tempfile
import unittest
from unittest import mock

import main
import trainer


class _FakeConfig(dict):
    def update(self, *args, **kwargs):
        kwargs.pop("allow_val_change", None)
        return super().update(*args, **kwargs)


class _FakeRun:
    def __init__(self, config=None):
        self.config = _FakeConfig(config or {})
        self.finish = mock.Mock()


class MainRunFlowTests(unittest.TestCase):
    def _write_config(self, directory, filename, values):
        path = os.path.join(directory, filename)
        with open(path, "w", encoding="utf-8") as config_file:
            json.dump(values, config_file)
        return path

    def test_regular_run_initializes_once_and_defaults_to_disabled(self):
        with tempfile.TemporaryDirectory() as directory:
            config_path = self._write_config(
                directory,
                "base.json",
                {"seed": [0], "device": ["-1"]},
            )
            run = _FakeRun()
            with mock.patch.object(main.wandb, "init", return_value=run) as init_mock:
                with mock.patch.object(main, "train") as train_mock:
                    main.main(["--config", config_path])

        init_mock.assert_called_once()
        self.assertEqual(init_mock.call_args.kwargs["mode"], "disabled")
        self.assertEqual(init_mock.call_args.kwargs["project"], "blurry-ocl")
        self.assertIn("config", init_mock.call_args.kwargs)
        train_mock.assert_called_once()
        run.finish.assert_called_once_with()

    def test_sweep_selected_config_is_overridden_by_sweep_values(self):
        with tempfile.TemporaryDirectory() as directory:
            base_path = self._write_config(
                directory,
                "base.json",
                {"batch_size": 1, "seed": [0], "device": ["-1"]},
            )
            selected_path = self._write_config(
                directory,
                "selected.json",
                {"batch_size": 2, "selected_only": True},
            )
            run = _FakeRun({"config": selected_path, "batch_size": 99})
            with mock.patch.object(main.wandb, "init", return_value=run) as init_mock:
                with mock.patch.object(main, "train") as train_mock:
                    main.main(
                        [
                            "--config",
                            base_path,
                            "--sweep",
                            "--wandb-mode",
                            "online",
                        ]
                    )

        init_mock.assert_called_once()
        self.assertNotIn("config", init_mock.call_args.kwargs)
        self.assertEqual(init_mock.call_args.kwargs["mode"], "online")
        effective = train_mock.call_args.args[0]
        self.assertEqual(effective["batch_size"], 99)
        self.assertTrue(effective["selected_only"])
        self.assertTrue(effective["sweep"])
        run.finish.assert_called_once_with()

    def test_project_and_entity_can_come_from_environment(self):
        args = {"sweep": False}
        with mock.patch.dict(
            os.environ,
            {"WANDB_PROJECT": "paper", "WANDB_ENTITY": "lab"},
            clear=False,
        ):
            settings = main._resolve_wandb_settings(args)
        self.assertEqual(settings["project"], "paper")
        self.assertEqual(settings["entity"], "lab")

    def test_regular_multi_seed_config_is_rejected_before_wandb_init(self):
        with tempfile.TemporaryDirectory() as directory:
            config_path = self._write_config(
                directory,
                "multi-seed.json",
                {"seed": [0, 1], "device": ["-1"]},
            )
            with mock.patch.object(main.wandb, "init") as init_mock:
                with self.assertRaisesRegex(ValueError, "exactly one seed"):
                    main.main(["--config", config_path])
        init_mock.assert_not_called()


class TrainerRunFlowTests(unittest.TestCase):
    def test_train_rejects_multiple_seeds(self):
        with mock.patch.object(trainer, "_train") as train_mock:
            with self.assertRaisesRegex(ValueError, "exactly one seed"):
                trainer.train({"seed": [0, 1], "device": ["-1"]})
        train_mock.assert_not_called()

    def test_single_seed_list_is_normalized_to_scalar(self):
        active_run = object()
        with mock.patch.object(trainer.wandb, "run", active_run):
            with mock.patch.object(trainer.wandb, "init") as init_mock:
                with mock.patch.object(trainer, "_train") as train_mock:
                    trainer.train({"seed": [3], "device": ["-1"]})
        self.assertEqual(train_mock.call_args.args[0]["seed"], 3)
        init_mock.assert_not_called()

    def test_direct_train_uses_owned_disabled_run_when_none_is_active(self):
        run = _FakeRun()
        with mock.patch.object(trainer.wandb, "run", None):
            with mock.patch.object(trainer.wandb, "init", return_value=run) as init_mock:
                with mock.patch.object(trainer, "_train") as train_mock:
                    trainer.train({"seed": 3, "device": ["-1"]})
        init_mock.assert_called_once()
        self.assertEqual(init_mock.call_args.kwargs["mode"], "disabled")
        train_mock.assert_called_once()
        run.finish.assert_called_once_with()

    def test_cpu_device_string_is_normalized(self):
        args = {"device": ["-1"]}
        trainer._set_device(args)
        self.assertEqual(args["device"], [trainer.torch.device("cpu")])

    def test_wandb_log_is_noop_without_active_run(self):
        with mock.patch.object(trainer.wandb, "run", None):
            with mock.patch.object(trainer.wandb, "log") as log_mock:
                self.assertFalse(trainer._wandb_log({"metric": 1.0}))
        log_mock.assert_not_called()

    def test_absent_nme_matrix_does_not_log_nme_forgetting(self):
        with mock.patch.object(trainer, "_wandb_log") as log_mock:
            value = trainer._log_final_grouped_forgetting(
                "NME", [], "nme_forgetting"
            )
        self.assertIsNone(value)
        log_mock.assert_not_called()

    def test_result_summary_is_stable_and_machine_readable(self):
        with tempfile.TemporaryDirectory() as directory:
            args = {
                "results_dir": directory,
                "prefix": "paper run",
                "model_name": "er",
                "dataset": "cifar100",
                "scenario": "si-blurry",
                "seed": 2,
            }
            values = {
                "final_accuracy": 71.0,
                "weighted_anytime_accuracy": 64.5,
                "average_forgetting": 3.25,
                "top1_curve": [58.0, 71.0],
            }
            first_path = trainer._write_result_summary(args, values)
            second_path = trainer._write_result_summary(args, values)
            with open(first_path, encoding="utf-8") as result_file:
                saved = json.load(result_file)

        self.assertEqual(first_path, second_path)
        self.assertEqual(
            os.path.basename(first_path),
            "paper-run__er__cifar100__seed-2.json",
        )
        self.assertEqual(saved["schema_version"], 1)
        self.assertEqual(saved["method"], "er")
        self.assertEqual(saved["final_accuracy"], 71.0)
        self.assertEqual(saved["top1_curve"], [58.0, 71.0])


if __name__ == "__main__":
    unittest.main()
