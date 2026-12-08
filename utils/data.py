import numpy as np
from pathlib import Path
from torch import nn
from torchvision import datasets, transforms
from utils.toolkit import split_images_labels


def _data_root(args):
    """Return the configured dataset root without changing the process cwd."""
    value = "./data" if args is None else args.get("data_root", "./data")
    return Path(value).expanduser()


def _load_imagefolder_pair(data_root, dataset_dir, test_split="test"):
    """Load a class-folder dataset and report the expected layout on failure."""
    dataset_root = Path(data_root) / dataset_dir
    train_dir = dataset_root / "train"
    test_dir = dataset_root / test_split
    missing = [path for path in (train_dir, test_dir) if not path.is_dir()]
    if missing:
        raise FileNotFoundError(
            f"dataset '{dataset_dir}' is incomplete; expected "
            f"{train_dir}/<class>/... and {test_dir}/<class>/.... "
            "Set 'data_root' in the experiment config if data is stored elsewhere."
        )

    train_dset = datasets.ImageFolder(str(train_dir))
    test_dset = datasets.ImageFolder(str(test_dir))
    return (
        split_images_labels(train_dset.imgs),
        split_images_labels(test_dset.imgs),
    )


def build_transform(is_train, args):
    input_size = 224
    resize_im = input_size > 32
    # if is_train:
        # scale = (0.05, 1.0)
        # ratio = (3. / 4., 4. / 3.)

    # transform = [
        # transforms.RandomResizedCrop(input_size, scale=scale, ratio=ratio),
        # transforms.RandomHorizontalFlip(p=0.5),
        # transforms.ToTensor(),
    # ]
    # transform = [transforms.ToTensor()]
    # return transform

    t = []
    if resize_im:
        size = int((256 / 224) * input_size)
        t.append(
            transforms.Resize(size, interpolation=3),  # to maintain same ratio w.r.t. 224 images
        )
        t.append(transforms.CenterCrop(input_size))
    t.append(transforms.ToTensor())

    # return transforms.Compose(t)
    return t

class iData(object):
    train_trsf = []
    test_trsf = []
    common_trsf = []
    class_order = None


class iCIFAR10(iData):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.data_root = _data_root(args)
        self.use_path = False

        self.train_trsf = build_transform(True, args)
        self.test_trsf = build_transform(False, args)
        self.common_trsf = [
            # transforms.ToTensor(),
        ]

        self.class_order = np.arange(10).tolist()

    def download_data(self):
        train_dataset = datasets.cifar.CIFAR10(str(self.data_root), train=True, download=True)
        test_dataset = datasets.cifar.CIFAR10(str(self.data_root), train=False, download=True)
        self.train_data, self.train_targets = train_dataset.data, np.array(
            train_dataset.targets
        )
        self.test_data, self.test_targets = test_dataset.data, np.array(
            test_dataset.targets
        )


class iCIFAR100(iData):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.data_root = _data_root(args)
        self.use_path = False

        self.train_trsf = build_transform(True, args)
        self.test_trsf = build_transform(False, args)
        self.common_trsf = [
            # transforms.ToTensor(),
        ]

        self.class_order = np.arange(100).tolist()

    def download_data(self):
        train_dataset = datasets.cifar.CIFAR100(str(self.data_root), train=True, download=True)
        test_dataset = datasets.cifar.CIFAR100(str(self.data_root), train=False, download=True)
        self.train_data, self.train_targets = train_dataset.data, np.array(
            train_dataset.targets
        )
        self.test_data, self.test_targets = test_dataset.data, np.array(
            test_dataset.targets
        )

class iCIFAR224(iData):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.data_root = _data_root(args)
        self.use_path = False

        self.train_trsf = build_transform(True, args)
        self.test_trsf = build_transform(False, args)
        self.common_trsf = [
            # transforms.ToTensor(),
        ]

        self.class_order = np.arange(100).tolist()

    def download_data(self):
        train_dataset = datasets.cifar.CIFAR100(str(self.data_root), train=True, download=True)
        test_dataset = datasets.cifar.CIFAR100(str(self.data_root), train=False, download=True)
        self.train_data, self.train_targets = train_dataset.data, np.array(
            train_dataset.targets
        )
        self.test_data, self.test_targets = test_dataset.data, np.array(
            test_dataset.targets
        )


class iSynthetic(iData):
    """Small deterministic image dataset for offline pipeline validation."""

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.use_path = False
        self.train_trsf = build_transform(True, args)
        self.test_trsf = build_transform(False, args)
        self.common_trsf = []
        self.num_classes = int(args.get("synthetic_num_classes", 10))
        if self.num_classes < 2:
            raise ValueError("synthetic_num_classes must be >= 2")
        self.class_order = np.arange(self.num_classes).tolist()

    def download_data(self):
        train_per_class = int(self.args.get("synthetic_train_samples_per_class", 2))
        test_per_class = int(self.args.get("synthetic_test_samples_per_class", 2))
        if train_per_class < 1 or test_per_class < 1:
            raise ValueError("synthetic samples per class must be >= 1")
        seed = int(self.args.get("synthetic_seed", 0))
        rng = np.random.default_rng(seed)

        def make_split(samples_per_class):
            targets = np.repeat(np.arange(self.num_classes), samples_per_class)
            images = rng.integers(
                0,
                256,
                size=(len(targets), 32, 32, 3),
                dtype=np.uint8,
            )
            # A class-specific corner makes labels visible to visual debugging.
            images[:, :4, :4, 0] = ((targets * 23) % 256)[:, None, None]
            return images, targets.astype(np.int64)

        self.train_data, self.train_targets = make_split(train_per_class)
        self.test_data, self.test_targets = make_split(test_per_class)

class iImageNet1000(iData):
    use_path = True
    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=63 / 255),
    ]
    test_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]

    class_order = np.arange(1000).tolist()

    def __init__(self, args=None):
        self.data_root = _data_root(args)

    def download_data(self):
        train, test = _load_imagefolder_pair(
            self.data_root, "imagenet1000", test_split="val"
        )
        self.train_data, self.train_targets = train
        self.test_data, self.test_targets = test


class iImageNet100(iData):
    use_path = True
    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
    ]
    test_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]

    class_order = np.arange(100).tolist()

    def __init__(self, args=None):
        self.data_root = _data_root(args)

    def download_data(self):
        train, test = _load_imagefolder_pair(
            self.data_root, "imagenet100", test_split="val"
        )
        self.train_data, self.train_targets = train
        self.test_data, self.test_targets = test


class iImageNetR(iData):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.data_root = _data_root(args)
        self.use_path = True

        self.train_trsf = build_transform(True, args)
        self.test_trsf = build_transform(False, args)
        self.common_trsf = [
            # transforms.ToTensor(),
        ]

        self.class_order = np.arange(200).tolist()

    def download_data(self):
        train, test = _load_imagefolder_pair(self.data_root, "imagenet-r")
        self.train_data, self.train_targets = train
        self.test_data, self.test_targets = test


class iImageNetA(iData):
    use_path = True

    train_trsf = build_transform(True, None)
    test_trsf = build_transform(False, None)
    common_trsf = [    ]

    class_order = np.arange(200).tolist()

    def __init__(self, args=None):
        self.data_root = _data_root(args)

    def download_data(self):
        train, test = _load_imagefolder_pair(self.data_root, "imagenet-a")
        self.train_data, self.train_targets = train
        self.test_data, self.test_targets = test



class CUB(iData):
    use_path = True

    train_trsf = build_transform(True, None)
    test_trsf = build_transform(False, None)
    common_trsf = [    ]

    class_order = np.arange(200).tolist()

    def __init__(self, args=None):
        self.data_root = _data_root(args)

    def download_data(self):
        train, test = _load_imagefolder_pair(self.data_root, "cub")
        self.train_data, self.train_targets = train
        self.test_data, self.test_targets = test


class objectnet(iData):
    use_path = True

    train_trsf = build_transform(True, None)
    test_trsf = build_transform(False, None)
    common_trsf = [    ]

    class_order = np.arange(200).tolist()

    def __init__(self, args=None):
        self.data_root = _data_root(args)

    def download_data(self):
        train, test = _load_imagefolder_pair(self.data_root, "objectnet")
        self.train_data, self.train_targets = train
        self.test_data, self.test_targets = test


class omnibenchmark(iData):
    use_path = True

    train_trsf = build_transform(True, None)
    test_trsf = build_transform(False, None)
    common_trsf = [    ]

    class_order = np.arange(300).tolist()

    def __init__(self, args=None):
        self.data_root = _data_root(args)

    def download_data(self):
        train, test = _load_imagefolder_pair(self.data_root, "omnibenchmark")
        self.train_data, self.train_targets = train
        self.test_data, self.test_targets = test



class vtab(iData):
    use_path = True

    train_trsf = build_transform(True, None)
    test_trsf = build_transform(False, None)
    common_trsf = [    ]

    class_order = np.arange(50).tolist()

    def __init__(self, args=None):
        self.data_root = _data_root(args)

    def download_data(self):
        train, test = _load_imagefolder_pair(self.data_root, "vtab")
        self.train_data, self.train_targets = train
        self.test_data, self.test_targets = test
