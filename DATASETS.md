# Dataset preparation and identity

Dataset files are not redistributed. Obtain them from their official
distributors and comply with their licenses and terms.

This document separates two different claims:

1. A **loader-compatible dataset** has the directory layout the code expects.
2. A **paper-identical dataset** also has the exact source version, class set,
   train/test assignment, filenames, and bytes used for the reported runs.

The first can be checked from this repository. The second requires a reference
manifest made from the original experiment tree. Do not claim byte-identical
paper reproduction merely because the loader accepts a directory.

## Configuring the root

All loaders resolve paths relative to the `data_root` config value:

```json
{
  "data_root": "/datasets/blurry-ocl"
}
```

The default is `./data`. Relative paths are resolved from the repository root
when commands are launched as documented.

## What the loaders actually consume

The five headline datasets are CIFAR-100, ImageNet-A, ImageNet-R, CUB, and the
custom 50-class dataset called `vtab` by this codebase.

| Config key | Consumed paths below `data_root` | Classes | On-disk preparation status |
| --- | --- | ---: | --- |
| `cifar100` | `cifar-100-python/{train,test,meta}` | 100 | Exact standard TorchVision recipe known |
| `imageneta` | `imagenet-a/{train,test}/<class>/...` | 200 | Current experiment tree fingerprinted; split-generation recipe not recovered |
| `imagenetr` | `imagenet-r/{train,test}/<class>/...` | 200 | Current 80/20 experiment tree fingerprinted; original RNG state not recovered |
| `cub` | `cub/{train,test}/<class>/...` | 200 | Current custom 80/20 tree fingerprinted; not the official CUB split |
| `vtab` | `vtab/{train,test}/<class>/...` | 50 | Current custom five-source, 50-class aggregate fingerprinted |

TorchVision `ImageFolder` sorts class-directory names lexicographically and
uses that order as its initial labels. Therefore the class-directory names and
their presence in both splits are part of dataset identity, not cosmetic
metadata.

At runtime, all five headline loaders use the repository's 224-pixel path:
resize the shorter side to 256 with bicubic interpolation, center-crop to 224,
then convert to a tensor. These runtime transforms do not alter the files and
are not part of the on-disk manifest.

## Dataset-specific recipes and gaps

### CIFAR-100

The code calls `torchvision.datasets.CIFAR100(data_root, download=True)` for
the standard 50,000-image training split and 10,000-image test split. The
locked environment resolves TorchVision 0.21.0. TorchVision verifies the
official `cifar-100-python.tar.gz` archive using MD5
`eb9058c3a382ffc7106e4002c42a8d85` before extraction.

A locally available official archive was independently hashed as SHA-256
`85cd44d02ba6437773c5bbd22e183051d648de2e7d6b014e1ef29b855ba677a7`.
For its three selected extracted files, manifest format 2 produced:

| Files | Bytes | Manifest SHA-256 |
| ---: | ---: | --- |
| 3 | 186,301,098 | `6cb5b25b3c0211e922d7e0a5dc7dc103294eb0e51b335a4583be7bdfcd3ceee9` |

Regenerate the record rather than trusting a manually copied value:

```bash
uv run python scripts/hash_dataset.py \
  "$DATA_ROOT/cifar-100-python" \
  --dataset-id cifar100 \
  --include-prefix train \
  --include-prefix test \
  --include-prefix meta \
  --compact \
  --output artifacts/datasets/cifar100.sha256.json
```

`cifar224` reads the same CIFAR-100 files; it is not a different prepared
dataset. The `synthetic` dataset is generated in memory for smoke testing only
and must not be used for benchmark results.

The included compact reference is
`reproducibility/datasets/cifar100.sha256.json`.

### ImageNet-A

The upstream ImageNet-A release is normally a single evaluation collection,
but this repository requires separate `train/` and `test/` class trees. The
current experiment tree has now been fingerprinted read-only: 5,981 training
images and 1,519 test images, with the same 200 class directories in each
split. Its compact reference is
`reproducibility/datasets/imageneta.sha256.json`.

That record fixes the exact prepared-tree identity and lets another copy be
verified. It does not explain how the single upstream tree was divided: no
script, seed, ratio, or split list was recovered. An arbitrary new split must
therefore be labeled as a new release protocol rather than a paper-identical
preparation.

### ImageNet-R

ImageNet-R is also distributed as one 30,000-image class tree. The current
experiment tree contains exactly 24,000 training and 6,000 test images across
matching 200-class directories. Its own README points to the DualPrompt-style
preparation in
[`continual_datasets.py`](https://github.com/JH-LEE-KR/dualprompt-pytorch/blob/master/continual_datasets/continual_datasets.py):
enumerate with
`ImageFolder`, call `torch.utils.data.random_split` at 80/20, and move the
selected files into `train/` and `test/`. That code did not provide an explicit
generator, and the historical repository did not record the RNG state used
when the persistent split was first created.

The exact current tree can be verified with
`reproducibility/datasets/imagenetr.sha256.json`; do not rerun an implicit
random split and call it identical. A future preparation script should either
consume a checked-in split list recovered from this tree or define a newly
seeded release split and label results accordingly.

### CUB-200-2011

The official dataset includes `train_test_split.txt`, whose standard split is
5,994 training and 5,794 test images. A locally recovered archive and the
current experiment tree instead contain 9,430 training and 2,358 test images
across the same 200 class directories, an exact 80/20-sized partition. The two
prepared trees have the same manifest digest:

| Status | Archive SHA-256 | Selected prepared-tree SHA-256 |
| --- | --- | --- |
| Recovered archive; current experiment tree matched | `876c3c857e74ab0b06f39af11f69e415330a8b5e592c35bd732e9ba09c1d1df5` | `f509e78307c82e7d6e1eff649e5eac1d338b96554dae670c82273f5f14c29e1e` |

This rules out documenting the official split as the project recipe. The
included reference is `reproducibility/datasets/cub.sha256.json`. The remaining
provenance gap is the command, seed, or split list that originally produced the
80/20 assignment.

### Custom `vtab` aggregate

The loader does **not** consume all 19 tasks of the original VTAB benchmark.
A locally recovered candidate combines ten classes from each of five sources:

| Source recorded by the candidate | Candidate class-folder block |
| --- | --- |
| RESISC45 | `10`–`19` |
| Describable Textures (DTD) | `20`–`29` |
| Oxford-IIIT Pets | `30`–`39` |
| EuroSAT | `40`–`49` |
| Oxford Flowers 102 | `50`–`59` |

`ImageFolder` remaps those 50 folder names to contiguous labels 0–49. The
recovered archive and current experiment tree contain 1,796 train images and
8,619 test images. The archive SHA-256 is
`08a4c30f23f700f1e894b8b03c108de6d0e0f88373058ef0ff79f4dfc7ed1f01`,
and their matching selected prepared-tree digest is
`2f81ec4d066516ba261099bb554831d523ffe2d9c442bfc16dd021f366d7f136`.

The included reference is `reproducibility/datasets/vtab.sha256.json`. The
tree's `orders` metadata confirms the five source blocks above, but it does not
record the ten original class identities chosen from each source, upstream
versions/checksums, or the rule used to form train/test splits. Until those are
recovered, call this the repository's custom 50-class `vtab` aggregate rather
than the unmodified VTAB benchmark.

A read-only search of the current experiment projects and dedicated dataset
storage did not find surviving raw RESISC45, DTD, Pets, EuroSAT, or Flowers
trees or another class-mapping artifact. Recovering the mapping would therefore
require matching these files against newly obtained official source archives,
which is intentionally left as a separate network/data-license operation.

## Recovered prepared-tree references

On 2026-08-27 the current experiment-storage trees were fingerprinted read-only
with the same canonical algorithm implemented by `scripts/hash_dataset.py`.
No images were copied into this repository.

| Dataset | Train files | Test files | Selected bytes | Manifest SHA-256 |
| --- | ---: | ---: | ---: | --- |
| CIFAR-100 | 50,000 records in `train` | 10,000 records in `test` | 186,301,098 | `6cb5b25b3c0211e922d7e0a5dc7dc103294eb0e51b335a4583be7bdfcd3ceee9` |
| ImageNet-A | 5,981 | 1,519 | 681,684,247 | `d61396cf8e67c2cdd239dbf275a4ff18481cf6495b356b13a137cf8c2c6fc5b3` |
| ImageNet-R | 24,000 | 6,000 | 2,167,990,742 | `b30b272e264c050399a4779624086c489470f317cf0a2bb178a06a74625f5d77` |
| CUB | 9,430 | 2,358 | 1,150,650,529 | `f509e78307c82e7d6e1eff649e5eac1d338b96554dae670c82273f5f14c29e1e` |
| custom `vtab` | 1,796 | 8,619 | 127,188,724 | `2f81ec4d066516ba261099bb554831d523ffe2d9c442bfc16dd021f366d7f136` |

These records settle the identity of the current prepared trees. They do not
retroactively reveal missing random seeds, raw-archive versions, or source
class mappings; those facts must come from surviving preparation artifacts or
be replaced by a newly versioned, deterministic release recipe.

## Creating and verifying manifests

For every ImageFolder dataset, select the `train/` and `test/` paths used by the
loader and validate the split/class contract:

```bash
uv run python scripts/hash_dataset.py \
  "$DATA_ROOT/imagenet-a" \
  --dataset-id imageneta \
  --include-prefix train \
  --include-prefix test \
  --split train \
  --split test \
  --expected-classes 200 \
  --compact \
  --output artifacts/datasets/imageneta.sha256.json
```

Use the same command for `imagenet-r` and `cub` with 200 expected classes, and
for `vtab` with 50. Omit `--compact` to retain every relative filename, byte
size, and file SHA-256 for a full audit record. The compact record keeps the
complete-tree digest without adding thousands of rows to Git.

Within an included prefix the manifest intentionally hashes **every regular
file**, which is stricter than TorchVision `ImageFolder`: it does not filter by
recognized image extension or attempt to decode images. Thus the digest covers
the complete selected directory tree, while `--split` and
`--expected-classes` validate the directory/class-count contract rather than
image readability.

The five compact reference records are included under
`reproducibility/datasets/`. A user can verify a prepared tree with:

```bash
uv run python scripts/hash_dataset.py \
  "$DATA_ROOT/imagenet-a" \
  --verify reproducibility/datasets/imageneta.sha256.json
```

Verification reuses the recorded include prefixes, split names, and expected
class count. The tool rejects symbolic links, a manifest written inside the
dataset tree, missing or mismatched class directories, and any content/path
change in a selected file.

## Release status

The hashing/verification mechanism and five compact current-tree references
are complete. Remaining work is narrower and explicit: recover the historical
split-generation artifact for ImageNet-A, the RNG state or exact split list for
ImageNet-R and CUB, and the original source-class mapping plus construction
recipe for the custom `vtab` aggregate. If those artifacts no longer exist, the
release should publish a deterministic version-2 preparation protocol and
rerun the affected benchmark cells rather than invent historical details.
