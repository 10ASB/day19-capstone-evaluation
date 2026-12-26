# Evaluate a synthetic anomaly classification experiment
# Install: pip install scikit-learn
from sklearn.metrics import classification_report,confusion_matrix,recall_score
y=[0]*35+[1]*9
p=[0]*34+[1]+[0]*2+[1]*7
print("Illustrative predictions, not a trained model result")
print(confusion_matrix(y,p))
print(classification_report(y,p,zero_division=0))
assert abs(recall_score(y,p)-7/9)<1e-9
