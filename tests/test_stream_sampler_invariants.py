import unittest

import numpy as np

from utils.blurry_cil import OnlineSampler as BlurryCILSampler
from utils.gsched import OnlineSampler as GaussianScheduleSampler
from utils.i_blurry import OnlineSampler as IBlurrySampler
from utils.si_blurry import IndexedDataset
from utils.si_blurry import OnlineSampler as SiBlurrySampler
from utils.si_blurry import OnlineTestSampler
from utils.tvd_blurry import OnlineSampler as TVDBlurrySampler


class _Dataset:
    def __init__(self, classes=100, examples_per_class=7, labels=None):
        labels = np.arange(classes) if labels is None else np.asarray(labels)
        self.targets = np.repeat(labels, examples_per_class)
        self.classes = np.unique(self.targets)

    def __len__(self):
        return len(self.targets)


class _DatasetWithLabels:
    def __init__(self, labels):
        self.labels = np.asarray(labels)
        self.calls = []

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index, tf=True):
        self.calls.append((index, tf))
        return index, self.labels[index]


def _flatten(windows):
    return [index for window in windows for index in window]


class StreamSamplerInvariantTests(unittest.TestCase):
    def test_d4b_is_task_aligned_and_exact_coverage(self):
        dataset = _Dataset()
        sampler = GaussianScheduleSampler(
            dataset,
            num_tasks=20,
            sigma=5.0,
            rnd_seed=0,
            init_cls=5,
            increment=5,
        )
        flattened = _flatten(sampler.indices)
        self.assertEqual(sorted(flattened), list(range(len(dataset.targets))))
        self.assertEqual(len(flattened), len(set(flattened)))
        self.assertEqual(sampler.task_classes[0], [0, 1, 2, 3, 4])
        self.assertEqual(sampler.task_classes[-1], [95, 96, 97, 98, 99])

    def test_d5_uses_every_example_exactly_once(self):
        dataset = _Dataset()
        sampler = TVDBlurrySampler(
            dataset,
            num_tasks=20,
            sigma_min=0.01,
            sigma_max=5.0,
            rnd_seed=0,
        )
        flattened = _flatten(sampler.indices)
        self.assertEqual(sorted(flattened), list(range(len(dataset.targets))))
        self.assertEqual(len(flattened), len(set(flattened)))

    def test_both_samplers_are_seed_reproducible(self):
        dataset = _Dataset()
        d4b_a = GaussianScheduleSampler(
            dataset, 20, sigma=5.0, rnd_seed=13, init_cls=5, increment=5
        )
        d4b_b = GaussianScheduleSampler(
            dataset, 20, sigma=5.0, rnd_seed=13, init_cls=5, increment=5
        )
        d5_a = TVDBlurrySampler(dataset, 20, 0.01, 5.0, rnd_seed=13)
        d5_b = TVDBlurrySampler(dataset, 20, 0.01, 5.0, rnd_seed=13)
        self.assertEqual(d4b_a.indices, d4b_b.indices)
        self.assertEqual(d5_a.indices, d5_b.indices)

    def test_d1_keeps_non_divisible_classes_and_blurred_examples(self):
        dataset = _Dataset(classes=7, examples_per_class=5)
        sampler = BlurryCILSampler(
            dataset, num_tasks=3, m=50, rnd_seed=7
        )

        flattened = _flatten(sampler.indices)
        self.assertEqual(sorted(flattened), list(range(len(dataset.targets))))
        self.assertEqual(len(flattened), len(set(flattened)))
        self.assertEqual(
            sorted(_flatten(sampler.blurry_classes)), dataset.classes.tolist()
        )

    def test_d2_keeps_all_examples_and_actual_non_contiguous_labels(self):
        labels = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110])
        dataset = _Dataset(examples_per_class=3, labels=labels)
        sampler = IBlurrySampler(
            dataset, num_tasks=4, m=50, n=20, rnd_seed=11
        )

        flattened = _flatten(sampler.indices)
        assigned_classes = _flatten(sampler.disjoint_classes) + _flatten(
            sampler.blurry_classes
        )
        self.assertEqual(sorted(flattened), list(range(len(dataset.targets))))
        self.assertEqual(len(flattened), len(set(flattened)))
        self.assertEqual(sorted(assigned_classes), labels.tolist())
        self.assertEqual(len(_flatten(sampler.disjoint_classes)), 2)

    def test_d1_and_d2_are_seed_reproducible_with_remainders(self):
        dataset = _Dataset(classes=7, examples_per_class=5)

        d1_a = BlurryCILSampler(dataset, num_tasks=3, m=50, rnd_seed=13)
        d1_b = BlurryCILSampler(dataset, num_tasks=3, m=50, rnd_seed=13)
        d2_a = IBlurrySampler(dataset, num_tasks=3, m=50, n=20, rnd_seed=13)
        d2_b = IBlurrySampler(dataset, num_tasks=3, m=50, n=20, rnd_seed=13)

        self.assertEqual(d1_a.indices, d1_b.indices)
        self.assertEqual(d2_a.indices, d2_b.indices)

    def test_d4a_varies_windows_and_preserves_exact_noncontiguous_coverage(self):
        labels = np.arange(10, 170, 10)
        dataset = _Dataset(examples_per_class=9, labels=labels)
        sampler = SiBlurrySampler(
            dataset,
            num_tasks=4,
            m=25,
            n=25,
            rnd_seed=3,
            varing_NM=True,
        )

        flattened = _flatten(sampler.indices)
        assigned_classes = _flatten(sampler.disjoint_classes) + _flatten(
            sampler.blurry_classes
        )
        self.assertEqual(sorted(flattened), list(range(len(dataset))))
        self.assertEqual(len(flattened), len(set(flattened)))
        self.assertEqual(sorted(assigned_classes), labels.tolist())
        self.assertEqual(len(_flatten(sampler.disjoint_classes)), 4)
        self.assertGreater(len({len(window) for window in sampler.indices}), 1)
        self.assertTrue(any(not window for window in sampler.blurry_indices))

        blurry_labels = set(_flatten(sampler.blurry_classes))
        tasks_by_label = {
            label: {
                task_id
                for task_id, window in enumerate(sampler.indices)
                if any(dataset.targets[index] == label for index in window)
            }
            for label in blurry_labels
        }
        self.assertTrue(
            any(len(task_ids) > 1 for task_ids in tasks_by_label.values())
        )

    def test_d4a_is_seed_reproducible_and_has_task_sampler_interface(self):
        dataset = _Dataset(classes=13, examples_per_class=5)
        first = SiBlurrySampler(dataset, 4, m=20, n=30, rnd_seed=19)
        second = SiBlurrySampler(dataset, 4, m=20, n=30, rnd_seed=19)
        self.assertEqual(first.indices, second.indices)
        self.assertEqual(first.disjoint_classes, second.disjoint_classes)
        self.assertEqual(first.blurry_classes, second.blurry_classes)

        for task_id, expected in enumerate(first.indices):
            first.set_task(task_id)
            self.assertEqual(list(first), expected)
            self.assertEqual(first.get_task(task_id), expected)
            self.assertEqual(len(first), len(expected))
        with self.assertRaises(ValueError):
            first.set_task(4)
        with self.assertRaises(ValueError):
            first.get_task(-1)

    def test_d4a_rejects_invalid_controls(self):
        dataset = _Dataset(classes=4, examples_per_class=2)
        invalid_calls = (
            (ValueError, dict(num_tasks=0, m=20, n=20, rnd_seed=0)),
            (ValueError, dict(num_tasks=2, m=-1, n=20, rnd_seed=0)),
            (ValueError, dict(num_tasks=2, m=20, n=101, rnd_seed=0)),
            (ValueError, dict(num_tasks=2, m=20, n=20, rnd_seed=-1)),
            (
                TypeError,
                dict(
                    num_tasks=2,
                    m=20,
                    n=20,
                    rnd_seed=0,
                    varing_NM="yes",
                ),
            ),
        )
        for error, kwargs in invalid_calls:
            with self.subTest(kwargs=kwargs), self.assertRaises(error):
                SiBlurrySampler(dataset, **kwargs)

    def test_indexed_dataset_exposes_numpy_labels_and_delegates_tf(self):
        dataset = _DatasetWithLabels([10, 30, 10])
        indexed = IndexedDataset(dataset)

        self.assertIsInstance(indexed.targets, np.ndarray)
        self.assertIsInstance(indexed.classes, np.ndarray)
        np.testing.assert_array_equal(indexed.targets, [10, 30, 10])
        np.testing.assert_array_equal(indexed.classes, [10, 30])
        self.assertEqual(len(indexed), 3)
        self.assertEqual(indexed.__getitem__(1, tf=False), (1, 30))
        self.assertEqual(dataset.calls, [(1, False)])

    def test_online_test_sampler_handles_count_and_label_iterable_in_order(self):
        dataset = _DatasetWithLabels([2, 0, 3, 1, 2, 5])

        count_sampler = OnlineTestSampler(dataset, 2)
        labels_sampler = OnlineTestSampler(dataset, [2, 5])

        self.assertEqual(list(count_sampler), [1, 3])
        self.assertEqual(len(count_sampler), 2)
        self.assertEqual(list(labels_sampler), [0, 4, 5])
        self.assertEqual(len(labels_sampler), 3)


if __name__ == "__main__":
    unittest.main()
