"""
Replicates the Spark notebook's model evaluation pipeline using scikit-learn
on the sample dataset. Adapted for the columns available in yt_trending_sample.csv.
  - RandomForestRegressor (n_estimators=50, max_depth=10)
  - Target: log_views (log1p of view_count)
  - Evaluates R² and RMSE on actual view counts (expm1 inverse transform),
    plus R² on the log scale, which is not dominated by a few viral videos

Requires scikit-learn (not in requirements.txt, which is kept lean for the
Streamlit deployment): pip install scikit-learn
"""
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

N_FOLDS = 5

# --- Load & Clean ---
print("Loading data...")
sample_csv = Path(__file__).resolve().parent.parent / "yt_trending_sample.csv"
df = pd.read_csv(sample_csv)
print(f"Loaded: {len(df):,} rows")

df = df.dropna(subset=['view_count', 'like_count', 'comment_count', 'title'])
print(f"After cleaning: {len(df):,} rows")

# --- Feature Engineering ---
df['engagement_rate'] = ((df['like_count'] + df['comment_count']) / df['view_count']) * 100
df['like_ratio'] = (df['like_count'] / df['view_count']) * 100
df['title_length'] = df['title'].str.len()
df['log_views'] = np.log1p(df['view_count'])

# --- Train/Test Split (BEFORE aggregation to prevent leakage) ---
# The sample has one row per video per country/day, so split by video
# (title + channel, as there is no video_id column). A row-level split puts
# the same video in both train and test.
video_key = df['title'] + '||' + df['channel_name']
rng = np.random.RandomState(42)
videos = video_key.unique()
train_videos = set(videos[rng.rand(len(videos)) < 0.8])
mask = video_key.isin(train_videos)
train_data = df[mask].copy()
test_data = df[~mask].copy()
print(f"Train: {len(train_data):,} | Test: {len(test_data):,}")

# --- Aggregated Features (from TRAIN only) ---
global_avg_views = train_data['view_count'].mean()


def oof_mean(data, key, target, folds):
    """Mean of `target` per `key`, computed for each row from the other folds only,
    so a row's own target never feeds its feature. Keys absent from the other
    folds get NaN, as unseen keys in the test set do."""
    out = pd.Series(np.nan, index=data.index)
    for k in range(N_FOLDS):
        in_fold = folds == k
        means = data[~in_fold].groupby(key)[target].mean()
        out[in_fold] = data.loc[in_fold, key].map(means)
    return out


# Fold by video so repeated rows of one video don't leak into each other's features
video_codes, unique_train_videos = pd.factorize(video_key[mask])
train_folds = rng.randint(0, N_FOLDS, len(unique_train_videos))[video_codes]

# Country stats (proxy for category stats since 'kind' is not in sample)
train_data['cat_avg_views'] = oof_mean(train_data, 'country', 'view_count', train_folds)
train_data['ch_avg_views'] = oof_mean(train_data, 'channel_name', 'view_count', train_folds)

country_stats = train_data.groupby('country')['view_count'].mean().rename('cat_avg_views')
ch_stats = train_data.groupby('channel_name').agg(
    ch_avg_views=('view_count', 'mean'),
    ch_video_count=('title', 'count')
)

# Join stats (test uses the full-train stats; ch_video_count is not target-derived)
train_final = train_data.join(ch_stats[['ch_video_count']], on='channel_name')
test_final = test_data.join(country_stats, on='country').join(ch_stats, on='channel_name')

# Fill NAs: unseen channels/countries get the train global mean. 0 would be far
# below anything seen in training and the model would predict near-zero views.
for d in (train_final, test_final):
    d['ch_avg_views'] = d['ch_avg_views'].fillna(global_avg_views)
    d['cat_avg_views'] = d['cat_avg_views'].fillna(global_avg_views)
    d['ch_video_count'] = d['ch_video_count'].fillna(0)

# --- Modeling ---
# engagement_rate and like_ratio are left out: they are divided by view_count,
# so together with like/comment counts they give the target back exactly
feature_cols = [
    'like_count', 'comment_count',
    'title_length',
    'cat_avg_views', 'ch_avg_views', 'ch_video_count'
]

X_train = train_final[feature_cols].values
y_train = train_final['log_views'].values
X_test = test_final[feature_cols].values
y_test_log = test_final['log_views'].values
y_test_actual = test_final['view_count'].values

# Drop any rows with NaN/inf features
train_mask = np.isfinite(X_train).all(axis=1)
test_mask = np.isfinite(X_test).all(axis=1)
X_train, y_train = X_train[train_mask], y_train[train_mask]
X_test, y_test_log, y_test_actual = X_test[test_mask], y_test_log[test_mask], y_test_actual[test_mask]

print(f"\nFinal Training samples: {len(X_train):,}")
print(f"Final Test samples:     {len(X_test):,}")
print("\nTraining Random Forest (50 trees, max_depth=10)...")
rf = RandomForestRegressor(n_estimators=50, max_depth=10, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
print("Training complete.")

# --- Evaluation ---
y_pred_log = rf.predict(X_test)
y_pred_actual = np.expm1(y_pred_log)

r2 = r2_score(y_test_actual, y_pred_actual)
r2_log = r2_score(y_test_log, y_pred_log)
rmse = np.sqrt(mean_squared_error(y_test_actual, y_pred_actual))

print("\n" + "=" * 40)
print("Random Forest Results (Refactored):")
print(f"R² Score:        {r2:.4f}")
print(f"R² (log scale):  {r2_log:.4f}")
print(f"RMSE:            {rmse:,.0f}")
print("=" * 40)

# Feature Importances
print("\nFeature Importances:")
for name, imp in sorted(zip(feature_cols, rf.feature_importances_), key=lambda x: -x[1]):
    print(f"  {name}: {imp:.4f}")
