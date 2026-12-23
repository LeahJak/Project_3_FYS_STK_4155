# FYS-STK3155/4155 Project 3: Classifying organs in CT images
 
Group members: Nora Arnesen, Viktoria Krogen, Natalie Kristiansen, Leah Jakobsen
 
This repository contains the code, results and report for Project 3 in FYS-STK3155/4155, fall 2026 (Path B: a classification study with several methods). We classify 28×28 axial CT slices of 11 abdominal organs from **OrganAMNIST** (MedMNIST v2) with logistic regression, our own feed-forward neural network from Project 2, a random forest, gradient boosting and a convolutional neural network (PyTorch). All methods are evaluated on the same test set and compared with the published MedMNIST benchmarks.


## Repository layout
 
```
Project_3_FYS_STK_4155/
├── Code/
│   ├── src/            Shared code. Notebooks import from here.
│   │   ├── data.py         OrganAMNIST download and loading, subsets, folds
│   │   ├── network.py      FFNN + backprop (own code, from Project 2)
│   │   ├── functions.py    costs, activations, derivatives (from Project 2)
│   │   ├── optimizers.py   GD, RMSprop, Adam (from Project 2)
│   │   ├── tuning.py       cross-validation by hand
│   │   ├── trees.py        random forest, gradient boosting (scikit-learn)
│   │   ├── cnn.py          convolutional neural network (PyTorch)
│   │   ├── metrics.py      accuracy, standard error, confusion matrix, F1, ROC/AUC, McNemar
│   │   ├── evaluation.py   common format for test-set results and chosen hyperparameters
│   │   └── plotting.py     shared plot style and helpers
│   ├── notebooks/      One notebook per method, plus data and comparison
│   ├── results/        Test-set probabilities of every method (npz)
│   ├── configs/        Chosen hyperparameters and seed of every method (json)
│   ├── tests/          pytest tests
│   ├── data/           Downloaded data (not committed)
│   ├── pyproject.toml
│   └── requirements.txt
├── figures/            All figures produced in the notebooks
└── Report/             PDF of the final report
```
 
## Installation

The project uses Python (3.10 or newer) and the dependencies listed in `Code/requirements.txt`. To install them, first create and activate a virtual environment, then install the requirements:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r Code/requirements.txt
nbstripout --install          # strips notebook outputs on commit (once per clone)
```

This installs the required packages in the virtual environment. Make sure the environment is activated whenever you run the project.


## Data
 
OrganAMNIST is downloaded automatically (about 38 MB, from Zenodo) to `Code/data/` the first time a notebook loads it, and its MD5 checksum is checked. The data are not committed to the repository. If the download fails, download `organamnist.npz` from <https://zenodo.org/records/10519652> and put it in `Code/data/`.
 
We use the official split, which is by CT scan, so no patient is in more than one set: 34 561 training images (115 scans), 6 491 validation images (16 scans) and 17 778 test images (70 scans).


## Reproducing the results

Open each notebook in `Code/notebooks/` and run **Kernel → Restart & Run All**. Figures are saved to `figures/`, with names starting with the number of the notebook (the tree figures start with `trees_`).

| Notebook | Content | Produces |
|---|---|---|
| `01_data.ipynb` | Class balance and example images | figures |
| `02_logreg.ipynb` | Logistic regression (baseline): search, check against scikit-learn, final model | `results/logreg.npz`, `configs/logreg.json` |
| `03_ffnn.ipynb` | Own FFNN from Project 2: search, learning curve, final model | `results/ffnn.npz`, `configs/ffnn.json` |
| `04_trees.ipynb` | Random forest and gradient boosting: search, feature importances, final models | `results/random_forest.npz`, `results/gradient_boosting.npz` and configs |
| `05_cnn.ipynb` | CNN (PyTorch): search, learning curve, filters and feature maps, final model | `results/cnn.npz`, `configs/cnn.json` |
| `06_comparison.ipynb` | All methods on the same test set | tables, figures |

Notebooks 02–05 can be run in any order. Notebook 06 only reads the saved results, so it runs in seconds. The results of our runs are included in `results/` and `configs/`, so 06 can be run without retraining. Notebooks 03 and 05 take the longest; the CNN search takes roughly half an hour on a CPU.
 
The rules all methods follow:
 
- **The test set is used once.** All tuning uses the training and validation data only (`load_train_val()`). `load_test()` is called once per method, in the last cell of its notebook, which trains the final model on the training set and saves the results. Nothing was tuned after that.

- **Common results format.** Every method saves its test-set class probabilities (17 778 × 11, rows summing to 1), the true labels, the training time of the final model and the number of trainable parameters with `save_results()` in `src/evaluation.py`, and its chosen hyperparameters with `save_config()`. For the trees, the number of leaves is counted instead of parameters (see `notes` in the result files).

- **Seeds.** All randomness uses the seed 2026 (`src.data.seed`): `np.random.default_rng(seed)`, `random_state=seed` in scikit-learn and `torch.manual_seed(seed)`. On a CPU, repeated runs give identical results; on a GPU, PyTorch may differ in the last decimals. Training times were measured on one computer and will differ on others.

## Running tests
 
The project uses `pytest` for testing. Make sure your virtual environment is activated and the required dependencies are installed.
 
To run all tests, execute the following command from the `Code/` directory:

```bash
pytest -v
```

## Use of LLMs

LLMs were used to set up the repository structure, `src/data.py`, `src/evaluation.py`, the tests in `tests/test_cnn.py`, the notebook skeletons and the first draft of this README (Claude, November 2026). Every LLM-assisted function carries an `LLM-assisted` tag. For the full declaration, see the appendix of the report.


## Data references:

- J. Yang et al., *MedMNIST v2 – A large-scale lightweight benchmark for 2D and 3D biomedical image classification*, Scientific Data **10**, 41 (2023).
- J. Yang, R. Shi, B. Ni, *MedMNIST Classification Decathlon: A Lightweight AutoML Benchmark for Medical Image Analysis*, IEEE ISBI (2021).
- P. Bilic et al., *The Liver Tumor Segmentation Benchmark (LiTS)*, Medical Image Analysis **84**, 102680 (2023).

## File overview
 
| File | Content |
|---|---|
| `src/data.py` | `download_organamnist`, `load_train_val`, `load_test`, `class_counts`, `subset`, `make_batches`, `scale_data`, `one_hot`, `stratified_kfold_indices` |
| `src/network.py` | `NeuralNetwork`: `create_layers`, `predict`, `penalty`, `cost`, `feed_forward_saver`, `compute_gradient` w/L1/L2, `update_weights`, `train` |
| `src/optimizers.py` | `GD`, `RMSprop`, `Adam` |
| `src/functions.py` | `mse`, `mse_der`, `L1`, `L1_der`, `L2`, `L2_der`, `cross_entropy`, `softmax`, `softmax_cross_entropy_der`, `sigmoid`, `sigmoid_der`, `ReLU`, `ReLU_der`, `leaky_ReLU`, `leaky_ReLU_der`, `identity`, `identity_der` |
| `src/tuning.py` | `cross_validate_by_hand` |
| `src/trees.py` | `forest_m_scan`, `boosting_scan`, `final_forest`, `final_boosting` |
| `src/cnn.py` | `get_device`, `standardize_images`, `to_tensors`, `build_cnn`, `count_params`, `layer_summary`, `evaluate`, `train_cnn`, `predict_prob`, `first_layer_filters`, `feature_maps` |
| `src/metrics.py` | `accuracy`, `standard_error`, `confusion_matrix_multiclass`, `per_class_from_confusion`, `f1_per_class`, `roc_one_vs_rest`, `mcnemar`, `r2` |
| `src/evaluation.py` | `save_results`, `load_results`, `load_all_results`, `save_config`, `load_config` |
| `src/plotting.py` | `save_fig`, `line_plot`, `heatmap` |
| `notebooks/01_data.ipynb` | Class balance, example images |
| `notebooks/02_logreg.ipynb` | Logistic regression |
| `notebooks/03_ffnn.ipynb` | Feed-forward neural network |
| `notebooks/04_trees.ipynb` | Random forest and gradient boosting |
| `notebooks/05_cnn.ipynb` | Convolutional neural network |
| `notebooks/06_comparison.ipynb` | Comparison of all methods |
 