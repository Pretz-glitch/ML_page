# Colab demo

`PAGE_Colab_Demo.ipynb` is the live demo for the presentation. It clones this
repository, runs a one-seed version of the experiment, and replays the full
five-seed tables and figures.

## Open it

**Option A — from GitHub (after the notebook is pushed):**

https://colab.research.google.com/github/Pretz-glitch/ML_page/blob/main/demo/PAGE_Colab_Demo.ipynb

**Option B — upload manually:**

1. Open https://colab.research.google.com
2. **File → Upload notebook** → choose `PAGE_Colab_Demo.ipynb`
3. **Runtime → Run all**

## What it does

| Section | What you see |
|---|---|
| 1 | 705 x 37 x 11 tensor, 26,085 station-days |
| 2 | Within-station scaling: medians 0, IQR ~1 |
| 3 | One injected spike plotted on its station series |
| 4 | Live ROC-AUC and recall@k for five detectors |
| 5 | Live top-1 recovery for simple vs conditional vs exact attribution |
| 6 | Full five-seed tables from `results/tables/` |
| 7 | Detection, faithfulness and case-study figures |

Runtime is about one minute on a free CPU. `isotree` is installed for Extended
Isolation Forest; if the install fails, the notebook skips that detector and
everything else still runs.

## Expected live result (seed 0, spike magnitude 6)

| Detector | ROC-AUC | recall@k |
|---|---:|---:|
| Mahalanobis | 0.995 | 0.718 |
| Extended IF | 0.945 | 0.211 |
| PCA | 0.893 | 0.201 |
| MAD | 0.828 | 0.105 |
| Isolation Forest | 0.763 | 0.029 |

Attribution top-1 on the same rows: simple 0.622, conditional 0.995, exact
0.967, IF simple 0.766.

The small differences from the paper are expected: the live cells use one seed
and one magnitude, while the paper averages five seeds and three magnitudes.

## Troubleshooting

- **`git clone` fails:** download the repository ZIP from GitHub and upload it
  to Colab, then unzip and open the notebook from inside the folder.
- **`isotree` fails to install:** ignore it; Extended IF is optional.
- **Runtime disconnects:** re-run the setup cell, then **Run all** again.
- **Figures missing:** make sure the working directory is the repository root
  (`ML_page`); the notebook prints it in the setup cell.
