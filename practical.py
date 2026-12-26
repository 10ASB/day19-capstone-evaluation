"""python practical.py PATH_TO_DAY18/features.npz. Install numpy scikit-learn."""
import sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, classification_report, confusion_matrix

data = np.load(sys.argv[1],allow_pickle=False)
best = None
for strength in [.001,.01,.1,1,10]:
    model = LogisticRegression(C=strength,max_iter=1500,class_weight='balanced')
    model.fit(data['train'],data['train_y'])
    prob = model.predict_proba(data['val'])[:,1]
    for threshold in np.linspace(.05,.95,91):
        score = f1_score(data['val_y'],prob>=threshold,zero_division=0)
        rank = (score,-abs(threshold-.5))
        if best is None or rank>best[0]:
            best = rank,model,threshold
rank,model,threshold = best
print('Source',data['source'],'validation F1',rank[0],'C',model.C,'threshold',threshold)
truth = data['test_y']
prob = model.predict_proba(data['test'])[:,1]
pred = prob>=threshold
print(confusion_matrix(truth,pred))
print(classification_report(truth,pred,target_names=['Good','Anomaly'],zero_division=0))
weights = model.coef_[0]
bias = model.intercept_[0]
np.testing.assert_allclose(data['test']@weights+bias,model.decision_function(data['test']),atol=1e-6)
np.savez_compressed('demo.npz',weights=weights,bias=bias,threshold=threshold,
                    source=data['source'],truth=truth,prob=prob)
