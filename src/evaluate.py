results = {
    'TF-IDF + Logistic Regression': roc_auc_score(y_test, y_prob_lr),
    'TF-IDF + Random Forest': roc_auc_score(y_test, y_prob_rf),
    'TF-IDF + XGBoost': roc_auc_score(y_test, y_prob_xgb),
    'SBERT + Logistic Regression': roc_auc_score(y_test, clf_bert.predict_proba(X_test_emb)[:,1]),
}

import pandas as pd, matplotlib.pyplot as plt
pd.Series(results).sort_values().plot(kind='barh', figsize=(7,3))
plt.title('AUC Comparison Across Models')
plt.xlabel('AUC')
plt.tight_layout()
plt.show()

for model, auc in sorted(results.items(), key=lambda x: -x[1]):
    print(f"{model}: {auc:.4f}")