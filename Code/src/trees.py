# Tree-based ensembles: random forest and gradient boosting.
# Owner: trees person.
# Code from the lecture notebooks of weeks 46, 47 and 48 (FYS-STK3155/4155, fall 2026).
# Claude.ai has written the lines marked 'CHANGED' (based on the lecture code), the function lines (def, arguments, return) and the dockstrings

import time
import numpy as np
from src.data import seed

SEED = seed
# Random forest, used code from week 46 lectures.
def forest_m_scan(Xtr, ytr, ms, B=100): # training images, true organs, list of m values and 100 trees as input
    """LLM-assisted: Claude (claude.ai) cut the lecture code into this function and wrote the CHANGED lines."""
    from sklearn.ensemble import RandomForestClassifier as SkForest # scikit learns random forest 
    m_oob = []                                   # CHANGED: To be filled with one accuracy per m, removed m_rho since we're only interested in accuracy
    for m in ms: 
        f = SkForest(n_estimators=B, max_features=m, oob_score=True, random_state=SEED).fit(Xtr, ytr) # build forest with specific m value
        m_oob.append(f.oob_score_) #  add fraction of correct out-of-bag predictions (accuracy for this specific m) to list
    return m_oob                                 # CHANGED: return accuracy list, one accuracy for each m

# Gradient boosting
def boosting_scan(Xtr, ytr, Xval, yval, nus, leaves, M=100): # training images, validation images and organs, learning rates, tree sizes and M: maximum number of rounds
    """LLM-assisted: Claude (claude.ai) cut the lecture code into this function and wrote the CHANGED lines."""
    from sklearn.ensemble import HistGradientBoostingClassifier # scikit-learn's fast gradient boosting
    scan = np.zeros((len(nus), len(leaves)))     # CHANGED: to be filled with accuracies, one row per learning rate and one column per tree size
    for i, nu in enumerate(nus):                 # CHANGED: loops over nu and leaves instead of lambda and gamma
        for j, L in enumerate(leaves):
            m = HistGradientBoostingClassifier(max_iter=M, learning_rate=nu, max_leaf_nodes=L,
                                               random_state=SEED).fit(Xtr, ytr)   # CHANGED: nu and L instead of 0.1 and 31
            scan[i, j] = m.score(Xval, yval)     # CHANGED: validation set instead of the test set
    return scan # returns the filled table of accuracies

# Final random forest 
def final_forest(Xtr, ytr, m_best, B=100): # Takes all training images and organs, the best m from the scan and the number of trees
    """LLM-assisted: Claude (claude.ai) cut the lecture code into this function and wrote the CHANGED lines."""
    from sklearn.ensemble import RandomForestClassifier
    t0 = time.time() # notes the time before training starts
    m = RandomForestClassifier(n_estimators=B, max_features=m_best, n_jobs=-1,
                               random_state=SEED).fit(Xtr, ytr)          # CHANGED: max_features=m_best added. Builds and trains the final forest with the best m
    train_time = time.time() - t0                # CHANGED: total training time
    n_params = sum(t.get_n_leaves() for t in m.estimators_)   # CHANGED: leaves counted (get_n_leaves, as in week 48)
    return m, train_time, n_params # return the trained forest, its training time and the leaf count.

# Final gradient boosting 
def final_boosting(Xtr, ytr, nu_best, L_best, M=100): # training images and organs, the best learning rate and tree size and the maximum number of rounds.
    """LLM-assisted: Claude (claude.ai) cut the lecture code into this function and wrote the CHANGED lines."""
    # Same principle as in final_forest:
    from sklearn.ensemble import HistGradientBoostingClassifier
    t0 = time.time()
    m = HistGradientBoostingClassifier(max_iter=M, learning_rate=nu_best, max_leaf_nodes=L_best,
                                       random_state=SEED).fit(Xtr, ytr)  # CHANGED: nu_best and L_best. 
    train_time = time.time() - t0                # CHANGED
    n_params = m.n_iter_ * m.n_trees_per_iteration_ * L_best   # CHANGED (new): upper bound on the number of leaves
    return m, train_time, n_params
