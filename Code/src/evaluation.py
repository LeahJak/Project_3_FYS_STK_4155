# Shared format for final results and chosen hyperparameters.
#
# Every method ends its notebook with ONE final run:
#   1. train the chosen model,
#   2. predict class probabilities on the test set,
#   3. save_results(...) and save_config(...).
# notebooks/06_comparison.ipynb then loads everything with load_all_results().
#
# Method names: "logreg", "ffnn", "random_forest", "gradient_boosting", "cnn".
#
# Skeleton: function names and docstrings suggested by an LLM (Claude, November
# 2026); the function bodies are to be written by the group.

from pathlib import Path
import numpy as np
import json 
from src.data import N_CLASSES, N_SAMPLES

CODE_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = CODE_DIR / "results"
CONFIGS_DIR = CODE_DIR / "configs"


def save_results(method, proba, y_test, train_time, n_params, notes="",
                 results_dir=RESULTS_DIR):
    """
    Save the test-set predictions of one method to results/<method>.npz.

    Parameters
    ----------
    method : str. Short name, e.g. "cnn".
    proba : array (n_test, 11). Predicted class probabilities on the full test set.
    y_test : array (n_test,). True labels, so 06 can check all methods used the same order.
    train_time : float. Training time of the final model in seconds.
    n_params : int. Number of trainable parameters (trees: say in notes what was counted).
    notes : str. Anything the comparison person should know.

    CNN: convert with .detach().cpu().numpy() beofre saving 
    """
    proba = np.asarray(proba, dtype=np.float64)
    y_test = np.asarray(y_test).ravel()
    if len(y_test) != len(proba): raise ValueError('y_test and proba must have same dimensions')
    # Make path, directory if it does not exist , filename 
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    file_path = results_dir / f'{method}.npz'
    if proba.shape != (N_SAMPLES["test"], N_CLASSES):   #check proba shape
        raise ValueError("Unexpected shape of proba")
    if not np.allclose(proba.sum(axis=1), 1.0):         #check probability distribution
        raise ValueError("Probabilities must sum to 1 for each sample")

    #Save the file 
    np.savez_compressed(
    file_path,
    proba=proba,
    y_test=y_test,
    train_time=train_time,
    n_params=n_params,
    notes=notes)


def load_results(method, results_dir=RESULTS_DIR):
    """Load one method's results, as a dict with keys proba, y_test, train_time, n_params, notes."""
    results_dir = Path(results_dir)
    file_path = results_dir / f'{method}.npz'
    with np.load(file_path) as data:
        proba = (data['proba'])
        y_test = (data['y_test'])
        train_time = float(data['train_time'])
        n_params = int(data['n_params'])
        notes = str(data['notes'])

        results = {
            'proba': proba, 
            'y_test': y_test,
            'train_time': train_time,
            'n_params': n_params,
            'notes': notes
        }

    return results 


def load_all_results(results_dir=RESULTS_DIR):
    """
    Load every results/*.npz, as {method: results}.

    Suggestion: check that all methods have identical y_test (same images, same order).
    """
    all_results = {}
    results_dir = Path(results_dir)
    result_files = sorted(results_dir.glob('*.npz'))

    for file_path in result_files:
        method = file_path.stem             # name is filename 
        results = load_results(method, results_dir) 
        all_results[method] = results       #put in dictionary 

    # Checking the y_test is identical for all methods 
    if all_results:
        methods = list(all_results)
        y_test_reference = all_results[methods[0]]['y_test']

        for method in methods[1:]:
            y_test = all_results[method]['y_test']

            if not np.array_equal(y_test_reference, y_test):
                raise ValueError('Models have different test labels or ordering')

    return all_results 


def save_config(method, config, configs_dir=CONFIGS_DIR):
    """
    Save the chosen hyperparameters and seed of one method to configs/<method>.json,
    e.g. {"seed": 2026, "eta": 1e-3, "lambda": 1e-4, "layers": [100]}.
    Hint: the json module (json.dump).
    """
    configs_dir = Path(configs_dir)
    configs_dir.mkdir(parents=True, exist_ok=True)
    file_path = configs_dir / f'{method}.json'

    with open(file_path, 'w') as f:
        json.dump(config, f, indent=4)


def load_config(method, configs_dir=CONFIGS_DIR):
    """Read configs/<method>.json back as a dict."""
    configs_dir = Path(configs_dir)
    file_path = configs_dir / f'{method}.json'

    with open(file_path, "r") as f:
        config = json.load(f)

    return config 
