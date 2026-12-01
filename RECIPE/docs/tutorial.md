# Tutorial: bulk prediction on real HEK293T data

A step-by-step notebook, `RECIPE/tutorials/01_bulk_known_unknown.ipynb`, runs the packaged bulk workflow on the real HEK293T
data shipped with the repository:

1. **Inputs**: Ribo-seq counts, ribosome-pausing counts, DNABERT transcript embeddings and the PPI network.
2. **Preprocessing**: `log2(x / median + 1)` scaling of the Ribo-seq input and of the proteomics target.
3. **Known proteins (Module A)**: prediction of the knockdown (KD) proteome with the bundled checkpoint (as in Figure 2a).
4. **Held-out proteins (Module B)**: training on the control (NC) condition with a protein-level train/validation/test split,
   early stopping on the validation proteins, and evaluation on the independent test proteins (as in Figure 3a).
5. **Using your own data**: the expected input formats.

The executed notebook (with all outputs) is `RECIPE/tutorials/01_bulk_known_unknown.executed.ipynb`.

## Running it

```bash
git clone https://github.com/mcgilldinglab/RECIPE.git && cd RECIPE
git lfs pull                                  # data and checkpoints
# the human held-out-protein network is an external download, see docs/data.md
python3.11 -m venv recipe-env && source recipe-env/bin/activate
pip install -r RECIPE/requirements.txt jupyter
cd RECIPE/tutorials && RECIPE_ROOT=.. jupyter nbconvert --to notebook --execute 01_bulk_known_unknown.ipynb
```

It runs on CPU; see the executed notebook for the runtime and the package versions it was last run with
(`RECIPE/tutorials/pip_freeze_tutorial.txt`).
