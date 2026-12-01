<h1 align="center">RECIPE bridges transcriptomics and proteomics with deep graph learning on Ribo-seq data</h1>

![logo](RECIPE_logo.png)

## Overview

RECIPE is a deep graph learning framework for estimating protein abundance from RNA/Ribo-seq signals, transcript sequence embeddings, and protein-protein interaction topology. The Python package lives in [`RECIPE/`](./RECIPE).

![Workflow](riboseq_WORKFLOW.png)

## Package Directory

Code, command-line runners, data layout, benchmark wrappers, and detailed documentation are under [`RECIPE/`](./RECIPE).

## Modules

- Module A: bulk protein abundance prediction for proteins with measured labels.
- Module B: bulk inference for proteomics-undetected or unknown proteins.
- Module C: self-supervised PPI refinement.
- Module D: single-cell protein prediction from either scRibo-seq or scRNA-seq input.

## Install

Method 1: clone the repository and install from the local package directory:

```bash
git lfs install
git clone https://github.com/mcgilldinglab/RECIPE.git
cd RECIPE/RECIPE
git lfs pull

conda create -n recipe python=3.8 -y
conda activate recipe

# Install PyTorch and PyTorch Geometric for your CUDA or CPU setup first.
python -m pip install "torch>=2.1" "torch-geometric>=2.5"
python -m pip install -r requirements.txt
python -m pip install -e .
```

Method 2: install the package directly from GitHub:

```bash
conda create -n recipe python=3.8 -y
conda activate recipe

# Install PyTorch and PyTorch Geometric for your CUDA or CPU setup first.
python -m pip install "torch>=2.1" "torch-geometric>=2.5"
python -m pip install "git+https://github.com/mcgilldinglab/RECIPE.git@main#subdirectory=RECIPE"
```

If the package is installed directly from GitHub, keep data and checkpoints outside the Python environment and pass `--data-root /path/to/RECIPE/RECIPE/data` plus `--model-root /path/to/RECIPE/RECIPE/models`, or use the file-level input arguments shown in the reproduction guide. For full manuscript-scale reproduction, especially Module D scRNA-seq phase scripts, clone the repository and run from the checkout.

## Quick Start

```bash
git lfs install
git clone https://github.com/mcgilldinglab/RECIPE.git
cd RECIPE/RECIPE
git lfs pull
python -m pip install -e . --no-deps
python scripts/run_smoke_demo.py \
  --data-dir examples/smoke_data \
  --device cpu \
  --output-dir outputs/smoke_demo
```

The smoke demo should finish in under 1 minute.

## Tutorial

A step-by-step notebook on the real HEK293T data, from the inputs to prediction with the pretrained model and to training and
evaluating a held-out-protein model: [`RECIPE/tutorials/01_bulk_known_unknown.ipynb`](./RECIPE/tutorials/01_bulk_known_unknown.ipynb)
(executed copy with all outputs: [`01_bulk_known_unknown.executed.ipynb`](./RECIPE/tutorials/01_bulk_known_unknown.executed.ipynb);
guide: [`RECIPE/docs/tutorial.md`](./RECIPE/docs/tutorial.md)).

## Reproducing the revised manuscript

The exact scripts behind every figure of the revised manuscript, a figure–input–population–script index, replicate-level
predictions with the limma code, and the software environment are in [`revision/`](./revision/README.md)
(index: [`revision/FIGURE_INDEX.md`](./revision/FIGURE_INDEX.md)). Parameter choices: [`RECIPE/docs/parameter_selection.md`](./RECIPE/docs/parameter_selection.md).

## Documentation

- Full package documentation: [`RECIPE/README.md`](./RECIPE/README.md)
- Reproduction commands and explicit input data paths: [`RECIPE/docs/reproduction.md`](./RECIPE/docs/reproduction.md)
- Data layout: [`RECIPE/docs/data.md`](./RECIPE/docs/data.md)
- Benchmark wrappers: [`RECIPE/docs/benchmarks.md`](./RECIPE/docs/benchmarks.md)
- Tutorial: [`RECIPE/docs/tutorial.md`](./RECIPE/docs/tutorial.md)
- Revision reproduction: [`revision/README.md`](./revision/README.md)

## Contact

Luying Su (luying.su@mail.mcgill.ca), Bowen Zhao (bowen.zhao@mail.mcgill.ca), Wei Song (songwei@ibms.pumc.edu.cn), Jun Ding (jun.ding@mcgill.ca)

Affiliations: Meakins-Christie Laboratories, RI-MUHC, McGill University

## Licensing

RECIPE is offered under two licensing options:

- **Noncommercial:** [PolyForm Noncommercial License 1.0.0](LICENSE-NONCOMMERCIAL.txt), under its complete, unmodified terms.
- **Commercial:** uses outside those permissions require a separate written agreement with the copyright holders or their authorized representatives. Contact [jun.ding@mcgill.ca](mailto:jun.ding@mcgill.ca).

See [LICENSE](LICENSE) and [commercial licensing](COMMERCIAL-LICENSING.md) for scope and details. Earlier licenses and third-party notices remain applicable to the material they cover. This is a source-available licensing model with a noncommercial restriction; it is not an OSI open-source license.
