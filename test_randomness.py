import pandas as pd
import numpy as np
import xgboost as xgb

# 1. Load Data
df = pd.read_csv('lottery_data.csv')

# Encode Target: Big = 1, Small = 0
df['target'] = df['size'].astype(str).str.strip().map({'Big': 1, 'Small': 0})

# Encode Color: Red = 0, Green = 1, Violet = 2
df['color_num'] = df['color'].astype(str).str.strip().map({'Red': 0, 'Green': 1, 'Violet': 2})

# 2. Feature Engineering (Last 5 rounds history)
lags = 5
for i in range(1, lags + 1):
    df[f'prev_size_{i}'] = df['target'].shift(i)
    df[f'prev_num_{i}'] = df['number'].shift(i)
    df[f'prev_color_{i}'] = df['color_num'].shift(i)

df['big_count_last_5'] = df['target'].shift(1).rolling(window=5).sum()
df = df.dropna().reset_index(drop=True)

# 3. Features & Target
feature_cols = [col for col in df.columns if col.startswith(('prev_', 'big_count'))]
X = df[feature_cols].to_numpy(dtype=np.float32)
y = df['target'].to_numpy(dtype=np.float32)

# Time-series Split (80% Train, 20% Test)
split = int(len(df) * 0.8)
dtrain = xgb.DMatrix(X[:split], label=y[:split], feature_names=feature_cols)
dtest = xgb.DMatrix(X[split:], label=y[split:], feature_names=feature_cols)
y_test = y[split:]

# 4. Train Native XGBoost Model (No sklearn required)
params = {
    'objective': 'binary:logistic',
    'eval_metric': 'logloss',
    'max_depth': 3,
    'eta': 0.05,
    'seed': 42,
}
booster = xgb.train(params, dtrain, num_boost_round=100)

# 5. Evaluate
probs = booster.predict(dtest)
y_pred = (probs >= 0.5).astype(np.float32)
acc = np.mean(y_pred == y_test)

print(f"\nTotal Test Rounds: {len(y_test)}")
print(f"Model Accuracy (Big/Small): {acc * 100:.2f}%")

for cls, name in [(0.0, 'Small'), (1.0, 'Big')]:
    mask = (y_test == cls)
    cls_acc = np.mean(y_pred[mask] == y_test[mask]) if np.any(mask) else 0.0
    print(f"{name} recall/acc: {cls_acc * 100:.2f}% (n={np.sum(mask)})")
    # Baseline majority-class accuracy on test set
maj_class = 1.0 if np.mean(y[:split]) >= 0.5 else 0.0
maj_acc = np.mean(y_test == maj_class)
print(f"Majority Baseline Acc: {maj_acc * 100:.2f}%")

# Top feature split weights from native booster
scores = booster.get_score(importance_type='gain')
top_feats = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:5]
print("Top features by gain:", top_feats)
import math

eps = 1e-15
p_clip = np.clip(probs, eps, 1 - eps)
logloss = -np.mean(y_test * np.log(p_clip) + (1 - y_test) * np.log(1 - p_clip))

n = len(y_test)
k = int(np.sum(y_pred == y_test))
p_hat = k / n
z = (p_hat - 0.5) / math.sqrt(0.25 / n)
# Two-sided approx p-value via complementary error function
p_val = math.erfc(abs(z) / math.sqrt(2.0))

print(f"Log-Loss: {logloss:.4f} (Coin-flip baseline: 0.6931)")
print(f"Correct: {k}/{n} | z-score: {z:.2f} | approx p-value: {p_val:.4f}")