"""Audit the saved MVTec test results. Run python lab.py from Day 19."""
import numpy as np

data = np.load('mvtec_model.npz', allow_pickle=False)
groups = np.array([name.split('/')[1] for name in data['names']])
assert len(set(data['names'])) == 83
np.testing.assert_array_equal(groups != 'good', data['truth'])
for category in np.unique(groups):
    values = data['scores'][groups == category]
    flagged = int((values > data['threshold']).sum())
    print(category, 'range', values.min(), values.max(), 'flagged', flagged, 'of', len(values))
