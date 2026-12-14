# Tree-based ensembles: random forest and gradient boosting.
# Owner: trees person.
# Code from the lecture notebooks of weeks 46, 47 and 48 (FYS-STK3155/4155, fall 2026).

import time
import numpy as np
from src.data import seed

# Plan (fill in):
# - Random forest: sklearn.ensemble.RandomForestClassifier.
#   Hyperparameters: n_estimators, max_depth, max_features (features per split).
# - Gradient boosting: sklearn.ensemble.HistGradientBoostingClassifier
#   (fast on 34 561 x 784) and/or xgboost.XGBClassifier.
#   Hyperparameters: learning_rate, max_depth / max_leaf_nodes, number of trees.
# - Input: flattened images from src.data.load_train_val(flatten=True).
# - Tune on train/val (or cross-validation), heat maps with src.plotting.heatmap.
# - Final run: model.predict_proba(X_test) -> src.evaluation.save_results(
#       "random_forest" / "gradient_boosting", proba, y_test, train_time, n_params).
# - Feature importances: reshape model.feature_importances_ to (28, 28) and plot.
#
# Always pass random_state=seed (from src.data) for reproducibility.

SEED = seed
# Random forest, used code from week 46 lectures.
def forest_m_scan(Xtr, ytr, ms, B=100): # training images, true organs, list of m values and 100 trees as input
    """Out-of-bag accuracy of a random forest for each number of features per split m."""
    from sklearn.ensemble import RandomForestClassifier as SkForest # scikit learns random forest 
    m_oob = []                                   # To be filled with one accuracy per m, removed m_rho since we're only interested in accuracy
    for m in ms: 
        f = SkForest(n_estimators=B, max_features=m, oob_score=True, random_state=SEED).fit(Xtr, ytr) # build forest with specific m value
        m_oob.append(f.oob_score_) #  add fraction of correct out-of-bag predictions (accuracy for this specific m) to list
    return m_oob                                 # return accuracy list, one accuracy for each m

# Gradient boosting
def boosting_scan(Xtr, ytr, Xval, yval, nus, leaves, M=100):
    """Validation accuracy of histogram gradient boosting for each learning rate nu
    and number of leaves per tree. The double loop of week 47 (xgb_cancer) with the
    model of week 48 (mnist_trees)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    scan = np.zeros((len(nus), len(leaves)))     # CHANGED: an array for src.plotting.heatmap instead of a dict
    for i, nu in enumerate(nus):                 # CHANGED: loops over nu and leaves instead of lambda and gamma
        for j, L in enumerate(leaves):
            m = HistGradientBoostingClassifier(max_iter=M, learning_rate=nu, max_leaf_nodes=L,
                                               random_state=SEED).fit(Xtr, ytr)   # CHANGED: nu and L instead of 0.1 and 31
            scan[i, j] = m.score(Xval, yval)     # CHANGED: validation set instead of the test set
    return scan

# Final random forest 
def final_forest(Xtr, ytr, m_best, B=100):
    """Train the chosen random forest and time it. From week 48, mnist_trees."""
    from sklearn.ensemble import RandomForestClassifier
    t0 = time.time()
    m = RandomForestClassifier(n_estimators=B, max_features=m_best, n_jobs=-1,
                               random_state=SEED).fit(Xtr, ytr)          # CHANGED: max_features=m_best added
    train_time = time.time() - t0                # CHANGED: stored instead of out[...] with the test score
    n_params = sum(t.get_n_leaves() for t in m.estimators_)   # CHANGED: leaves counted (get_n_leaves, as in week 48)
    return m, train_time, n_params

# Final gradient boosting 
def final_boosting(Xtr, ytr, nu_best, L_best, M=100):
    """Train the chosen histogram gradient boosting model and time it. From week 48, mnist_trees."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    t0 = time.time()
    m = HistGradientBoostingClassifier(max_iter=M, learning_rate=nu_best, max_leaf_nodes=L_best,
                                       random_state=SEED).fit(Xtr, ytr)  # CHANGED: nu_best and L_best
    train_time = time.time() - t0                # CHANGED: stored instead of out[...] with the test score
    n_params = m.n_iter_ * m.n_trees_per_iteration_ * L_best   # CHANGED (new): upper bound on the number of leaves
    return m, train_time, n_params
