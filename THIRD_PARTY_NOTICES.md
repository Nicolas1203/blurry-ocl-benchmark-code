# Third-party notices

- The experiment and model framework builds on [LAMDA-PILOT](https://github.com/LAMDA-CL/LAMDA-PILOT).
  This project adapts the entry point, trainer, learner and dataset utilities for
  online streams, replay, evaluation, and reproducibility tracing. Its MIT notice
  is included in [licenses/LAMDA-PILOT.txt](licenses/LAMDA-PILOT.txt).
- The task-free MAS learner references the [Task-Free Continual Learning implementation](https://github.com/kkelchte/task_free_continual_learning).
  This project uses its own image-stream learner and evaluation harness. The upstream
  MIT notice is included in [licenses/task-free-continual-learning.txt](licenses/task-free-continual-learning.txt).
- The MKD learner adapts Nicolas Michel's [MKD implementation](https://github.com/Nicolas1203/mkd_ocl)
  to the benchmark's online training and evaluation interface.
- Other method and code references are documented in the corresponding learner
  modules. Use third-party packages and datasets under their respective terms.
- The [Online-LoRA implementation](https://github.com/Christina200/Online-LoRA-official)
  and [MVP implementation](https://github.com/KU-VGI/Si-Blurry) are available from
  their upstream projects. The archived manifest retains both methods' configurations.
