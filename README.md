# Blurry Task Boundaries benchmark code

This source release accompanies *Blurry Task Boundaries in Continual Learning
for Image Classification: A Taxonomy and Benchmark* by Nicolas Michel,
Maorong Wang, Danishjeet Singh, Jiangpeng He, and Toshihiko Yamasaki.
See the [project homepage](https://nicolas1203.github.io/btb-benchmark/).

The release contains the benchmark framework, stream samplers, and implementations
of Experience Replay, DER++, GDumb, Rainbow Memory, MKD, PDFK, WPTP, and the
task-free MAS baseline. The archived manifest covers all 1,050 benchmark
configurations, including MVP and O-LoRA. This release provides the configurations
for those two methods and links to their upstream implementations in
[the third-party notices](THIRD_PARTY_NOTICES.md).

## Quick start

Use Python 3.10 or 3.11 and the locked dependencies.

```sh
git clone https://github.com/Nicolas1203/blurry-ocl-benchmark-code.git
cd blurry-ocl-benchmark-code
uv sync --frozen
uv run python scripts/validate_release.py
uv run python main.py --config exps/smoke_synthetic_cpu.json --wandb-mode disabled
```

To inspect one archived configuration:

```sh
uv run python scripts/run_frozen_config.py --method er --dataset cifar100 --degree D4a --seed 0 --dry-run
```

See [dataset preparation](DATASETS.md) and the [reproducibility guide](REPRODUCIBILITY.md)
for the dataset requirements, checksums, and the distinction between running this
release and replaying the historical results. The configuration key `tfcl` refers
to MAS in the paper, and `rainbow` refers to Rainbow Memory.

## Acknowledgments

We thank Xiwen Wei, Guihong Li, and Radu Marculescu for their
[Online-LoRA implementation](https://github.com/Christina200/Online-LoRA-official)
and Jun-Yeong Moon, Keon-Hee Park, Jung Uk Kim, and Gyeong-Moon Park for their
[MVP implementation](https://github.com/KU-VGI/Si-Blurry).

## Contact

For questions about the benchmark or code, contact
[Nicolas Michel](mailto:nicolasmichel1203@gmail.com) ([website](https://nicolas1203.github.io/)).

## License

Original project code is released under the [MIT License](LICENSE).
See [third-party notices](THIRD_PARTY_NOTICES.md) for upstream attribution.
