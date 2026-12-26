"""python practical.py ../day18-capstone-build/mvtec_features.npz
Install numpy scikit-learn. Scores are distances, not probabilities.
"""
import sys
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
    assert len(ref) == 169 and len(data['calibration']) == 40
    calibration = score(data['calibration'], ref)
    threshold = np.quantile(calibration, .95, method='higher')
    names = data['names']
    groups = np.array([name.split('/')[1] for name in names])
    truth = groups != 'good'
    scores = score(data['test'], ref)
    assert len(scores) == 83 and truth.sum() == 63 and np.isfinite(scores).all()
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
