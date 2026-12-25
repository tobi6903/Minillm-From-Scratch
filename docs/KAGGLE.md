# Running on Kaggle

## First run
1. On your computer: `python scripts/make_zip.py`
2. On Kaggle, create a **Dataset** and upload `minillm-code.zip`.
3. Create a notebook with **File > Import Notebook** and choose `notebooks/kaggle.ipynb`.
4. Set Accelerator to **GPU T4 x2** and Internet to **On**. Avoid P100: newer
   PyTorch builds may not support it.
5. Add your dataset as an input.
6. Run interactively up to the speed check, then **Save Version > Save & Run All**
   so it runs in the background. That run starts fresh, so it prepares the data again.

## Resuming
Sessions are limited to 12 hours. The notebook stops cleanly after 11. Add the
previous version's output as an input and Save Version again: data and
checkpoints are restored and training continues.

## Quota
Kaggle gives a weekly GPU allowance (about 30 hours; check your account).
Interactive sessions use it while they are running, so stop them when done.

## Changing code
Rebuild the zip, upload it as a new version of the dataset, and update the
dataset version in the notebook.

## Common messages
- `ChildFailedError` after a time limit: a two-GPU run stopped early. The
  checkpoint is saved; resume.
- A finished stage is skipped on rerun. After changing its settings, delete its
  folder under `runs/` (and `data/base/` if you changed data settings).
