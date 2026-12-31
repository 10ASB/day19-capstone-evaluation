"""python practical.py ../day18-capstone-build/mvtec_features.npz
Install numpy scikit-learn. Scores are distances, not probabilities.
"""
import sys
import re
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score


def score(images, reference):
    # Compare each grid cell to the same location across aligned good examples.
    similarity = np.einsum('npc,rpc->npr', images, reference, optimize=True)
    distances = 1 - similarity.max(axis=2) / 2
    return np.partition(distances, -3, axis=1)[:, -3:].mean(axis=1)


def main(path):
    data = np.load(path, allow_pickle=False)
    ref = data['reference']
    calibration_set = data['calibration']
    test = data['test']
    for name, array, count in [('reference', ref, 169), ('calibration', calibration_set, 40),
                               ('test', test, 83)]:
        if (array.ndim != 3 or len(array) != count or array.shape[1:] != ref.shape[1:]
                or array.shape[1] < 3 or not array.shape[2] or not np.isfinite(array).all()):
            raise ValueError(f'Invalid {name} feature array')
    calibration = score(calibration_set, ref)
    if not np.isfinite(calibration).all():
        raise ValueError('Nonfinite calibration scores')
    threshold = np.quantile(calibration, .95, method='higher')
    names = data['names']
    if names.shape != (83,) or names.dtype.kind != 'U' or len(set(names)) != 83:
        raise ValueError('Expected 83 distinct test image paths')
    pattern = r'test/(good|broken_small|broken_large|contamination)/[0-9]+[.]png'
    if any(not re.fullmatch(pattern, name) for name in names):
        raise ValueError('Invalid glass bottle test path or defect category')
    groups = np.array([name.split('/')[1] for name in names])
    truth = groups != 'good'
    scores = score(test, ref)
    if truth.shape != (83,) or truth.sum() != 63 or not np.isfinite(scores).all():
        raise ValueError('Invalid test labels or scores')
    labels = scores > threshold
    print('Threshold', threshold, 'ROC AUC', roc_auc_score(truth, scores))
    print(confusion_matrix(truth, labels))
    print(classification_report(truth, labels, target_names=['Good','Anomaly'], zero_division=0))
    for group in np.unique(groups):
        mask = groups == group
        print(group, 'flagged', labels[mask].sum(), 'of', mask.sum())
    np.savez('mvtec_model.npz', reference=ref, threshold=threshold, names=names,
             scores=scores, truth=truth)


if __name__ == '__main__':
    main(sys.argv[1])
