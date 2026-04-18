"""
========================================================
  END-TO-END MACHINE LEARNING PIPELINE
  House Price Prediction
========================================================
  Pipeline Stages:
    1. Data Ingestion & Generation
    2. Exploratory Data Analysis
    3. Preprocessing Pipeline (Scikit-learn)
    4. Model Training (5 models)
    5. Performance Comparison
    6. Best Model Evaluation
    7. Dashboard Visualization
========================================================
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import warnings
warnings.filterwarnings('ignore')

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# ─────────────────────────────────────────
# STAGE 1: DATA INGESTION
# ─────────────────────────────────────────
print("=" * 58)
print("  END-TO-END ML PIPELINE — HOUSE PRICE PREDICTION")
print("=" * 58)
print("\n[STAGE 1] Data Ingestion...")

np.random.seed(42)
n = 1000

area           = np.random.randint(500, 5000, n)
bedrooms       = np.random.choice([1,2,3,4,5,6], n, p=[0.05,0.20,0.35,0.25,0.10,0.05])
bathrooms      = np.random.choice([1,2,3,4], n, p=[0.15,0.45,0.30,0.10])
stories        = np.random.choice([1,2,3,4], n, p=[0.30,0.40,0.20,0.10])
parking        = np.random.choice([0,1,2,3], n, p=[0.20,0.40,0.30,0.10])
age            = np.random.randint(0, 50, n)
mainroad       = np.random.choice(['yes','no'], n, p=[0.70,0.30])
guestroom      = np.random.choice(['yes','no'], n, p=[0.35,0.65])
basement       = np.random.choice(['yes','no'], n, p=[0.40,0.60])
hotwaterheating= np.random.choice(['yes','no'], n, p=[0.25,0.75])
airconditioning= np.random.choice(['yes','no'], n, p=[0.45,0.55])
prefarea       = np.random.choice(['yes','no'], n, p=[0.30,0.70])
furnishingstatus=np.random.choice(['furnished','semi-furnished','unfurnished'], n, p=[0.30,0.40,0.30])

# Price formula with realistic factors
price = (
    area * 120
  + bedrooms * 150000
  + bathrooms * 80000
  + stories * 60000
  + parking * 50000
  - age * 8000
  + (mainroad == 'yes') * 200000
  + (guestroom == 'yes') * 100000
  + (basement == 'yes') * 80000
  + (airconditioning == 'yes') * 120000
  + (prefarea == 'yes') * 180000
  + (furnishingstatus == 'furnished') * 150000
  + (furnishingstatus == 'semi-furnished') * 75000
  + np.random.normal(0, 150000, n)
)
price = np.clip(price, 500000, 15000000).astype(int)

df = pd.DataFrame({
    'area': area, 'bedrooms': bedrooms, 'bathrooms': bathrooms,
    'stories': stories, 'mainroad': mainroad, 'guestroom': guestroom,
    'basement': basement, 'hotwaterheating': hotwaterheating,
    'airconditioning': airconditioning, 'parking': parking,
    'prefarea': prefarea, 'furnishingstatus': furnishingstatus,
    'age': age, 'price': price
})

# Inject ~5% missing values to make pipeline realistic
for col in ['area','age','bathrooms']:
    df.loc[df.sample(frac=0.05).index, col] = np.nan

print(f"  ✔ Dataset loaded     : {df.shape[0]} rows × {df.shape[1]} columns")
print(f"  ✔ Missing values     : {df.isnull().sum().sum()} cells")
print(f"  ✔ Price range        : ₹{df['price'].min():,} – ₹{df['price'].max():,}")
print(f"  ✔ Avg house price    : ₹{df['price'].mean():,.0f}")

# ─────────────────────────────────────────
# STAGE 2: EDA
# ─────────────────────────────────────────
print("\n[STAGE 2] Exploratory Data Analysis...")

num_cols = ['area','bedrooms','bathrooms','stories','parking','age']
cat_cols = ['mainroad','guestroom','basement','hotwaterheating',
            'airconditioning','prefarea','furnishingstatus']

print(f"  ✔ Numerical features : {num_cols}")
print(f"  ✔ Categorical features: {cat_cols}")

corr = df[num_cols + ['price']].corr()['price'].drop('price').sort_values(ascending=False)
print("\n  Correlation with Price:")
for feat, val in corr.items():
    bar = '█' * int(abs(val) * 30)
    sign = '+' if val > 0 else '-'
    print(f"    {feat:<12} {sign}{abs(val):.3f}  {bar}")

# ─────────────────────────────────────────
# STAGE 3: PREPROCESSING PIPELINE
# ─────────────────────────────────────────
print("\n[STAGE 3] Building Preprocessing Pipeline...")

X = df.drop('price', axis=1)
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Scikit-learn ColumnTransformer pipeline
numeric_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler',  StandardScaler())
])

categorical_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer([
    ('num', numeric_transformer, num_cols),
    ('cat', categorical_transformer, cat_cols)
])

print("  ✔ Numerical   → Median Imputer → StandardScaler")
print("  ✔ Categorical → Mode Imputer  → OneHotEncoder")
print(f"  ✔ Train size  : {X_train.shape[0]} samples")
print(f"  ✔ Test size   : {X_test.shape[0]} samples")

# ─────────────────────────────────────────
# STAGE 4: MODEL TRAINING
# ─────────────────────────────────────────
print("\n[STAGE 4] Training Models...")

model_defs = {
    'Linear Regression':  LinearRegression(),
    'Ridge Regression':   Ridge(alpha=10.0),
    'Lasso Regression':   Lasso(alpha=1000),
    'Decision Tree':      DecisionTreeRegressor(max_depth=7, random_state=42),
    'Random Forest':      RandomForestRegressor(n_estimators=200, max_depth=10,
                                                random_state=42, n_jobs=-1),
    'Gradient Boosting':  GradientBoostingRegressor(n_estimators=200,
                                                     learning_rate=0.08,
                                                     max_depth=4, random_state=42),
}

pipelines = {}
results   = {}
kf = KFold(n_splits=5, shuffle=True, random_state=42)

print(f"\n  {'Model':<22} {'RMSE':>12} {'MAE':>12} {'R²':>8} {'CV-R²':>8}")
print("  " + "-"*66)

for name, model in model_defs.items():
    pipe = Pipeline([('prep', preprocessor), ('model', model)])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    rmse  = np.sqrt(mean_squared_error(y_test, preds))
    mae   = mean_absolute_error(y_test, preds)
    r2    = r2_score(y_test, preds)
    cv_r2 = cross_val_score(pipe, X_train, y_train, cv=kf, scoring='r2').mean()

    pipelines[name] = pipe
    results[name]   = {'preds':preds,'rmse':rmse,'mae':mae,'r2':r2,'cv_r2':cv_r2}

    print(f"  {name:<22} {rmse:>12,.0f} {mae:>12,.0f} {r2:>8.4f} {cv_r2:>8.4f}")

best_name = max(results, key=lambda k: results[k]['r2'])
best      = results[best_name]
print(f"\n  🏆 Best Model : {best_name}")
print(f"     R²   = {best['r2']:.4f}")
print(f"     RMSE = ₹{best['rmse']:,.0f}")
print(f"     MAE  = ₹{best['mae']:,.0f}")

# ─────────────────────────────────────────
# STAGE 5: FEATURE IMPORTANCE
# ─────────────────────────────────────────
print("\n[STAGE 5] Feature Importance (Random Forest)...")

rf_pipe  = pipelines['Random Forest']
rf_model = rf_pipe.named_steps['model']
ohe_cols = (rf_pipe.named_steps['prep']
              .named_transformers_['cat']
              .named_steps['encoder']
              .get_feature_names_out(cat_cols))
all_features = num_cols + list(ohe_cols)
feat_imp = pd.Series(rf_model.feature_importances_, index=all_features)

# Group OHE back to original category names
group_imp = {}
for col in num_cols:
    group_imp[col] = feat_imp[col]
for col in cat_cols:
    group_imp[col] = feat_imp[[c for c in feat_imp.index if c.startswith(col)]].sum()

feat_series = pd.Series(group_imp).sort_values(ascending=False)
print("\n  Feature importances:")
for f, v in feat_series.items():
    bar = '█' * int(v * 150)
    print(f"    {f:<20} {v:.4f}  {bar}")

# ─────────────────────────────────────────
# STAGE 6: DASHBOARD
# ─────────────────────────────────────────
print("\n[STAGE 6] Generating Dashboard...")

DARK  = '#0d1117'; CARD  = '#161b22'; CARD2 = '#1c2230'
ACCENT= '#58a6ff'; GREEN = '#3fb950'; ORANGE= '#f0883e'
PINK  = '#ff6e96'; TEXT  = '#c9d1d9'; DIM   = '#8b949e'
WHITE = '#e6edf3'; PURPLE= '#bc8cff'

fig = plt.figure(figsize=(22, 28), facecolor=DARK)
gs  = gridspec.GridSpec(5, 3, figure=fig, hspace=0.48, wspace=0.32,
                         left=0.06, right=0.97, top=0.96, bottom=0.03)

def style_ax(ax, title):
    ax.set_facecolor(CARD)
    ax.set_title(title, color=WHITE, fontsize=12, pad=9, fontweight='bold')
    ax.tick_params(colors=DIM)
    for sp in ax.spines.values(): sp.set_color('#30363d')

# ── Banner ───────────────────────────────
ax0 = fig.add_subplot(gs[0, :])
ax0.set_facecolor(DARK); ax0.axis('off')
ax0.text(0.5, 0.72, '🏠 End-to-End ML Pipeline — House Price Prediction',
         ha='center', va='center', fontsize=26, fontweight='bold', color=WHITE,
         transform=ax0.transAxes)
ax0.text(0.5, 0.22,
         'Data Ingestion → Preprocessing → Model Training → Evaluation → Insights',
         ha='center', va='center', fontsize=13, color=DIM, transform=ax0.transAxes)

# ── 1: Price Distribution ────────────────
ax1 = fig.add_subplot(gs[1, 0])
style_ax(ax1, 'Price Distribution')
n_h, edges, patches = ax1.hist(df['price']/1e6, bins=40, color=ACCENT,
                                edgecolor=DARK, linewidth=0.4, rwidth=0.88)
for p, h in zip(patches, n_h):
    if h == max(n_h): p.set_facecolor(GREEN)
ax1.axvline(df['price'].mean()/1e6, color=PINK, lw=2, ls='--',
            label=f"Mean ₹{df['price'].mean()/1e6:.1f}M")
ax1.set_xlabel('Price (Millions ₹)', color=DIM)
ax1.set_ylabel('Count', color=DIM)
ax1.legend(facecolor=CARD2, labelcolor=WHITE, fontsize=9)

# ── 2: Area vs Price scatter ─────────────
ax2 = fig.add_subplot(gs[1, 1])
style_ax(ax2, 'Area vs Price')
sc = ax2.scatter(df['area'], df['price']/1e6, c=df['bedrooms'],
                 cmap='cool', alpha=0.45, s=14)
cb = plt.colorbar(sc, ax=ax2)
cb.ax.tick_params(colors=DIM); cb.set_label('Bedrooms', color=DIM)
m, b = np.polyfit(df['area'].fillna(df['area'].median()), df['price']/1e6, 1)
xl = np.linspace(500, 5000, 100)
ax2.plot(xl, m*xl+b, color=GREEN, lw=2.5)
ax2.set_xlabel('Area (sq ft)', color=DIM); ax2.set_ylabel('Price (M ₹)', color=DIM)

# ── 3: Model RMSE comparison ─────────────
ax3 = fig.add_subplot(gs[1, 2])
style_ax(ax3, 'RMSE by Model (↓ Better)')
names_s = [n.replace(' Regression','').replace(' ','\n') for n in results]
rmses   = [v['rmse']/1e6 for v in results.values()]
cols_b  = [GREEN if n==best_name else ACCENT for n in results]
bars = ax3.barh(names_s, rmses, color=cols_b, edgecolor=DARK, linewidth=0.3, height=0.55)
for bar, val in zip(bars, rmses):
    ax3.text(val+0.01, bar.get_y()+bar.get_height()/2,
             f'₹{val:.2f}M', va='center', color=WHITE, fontsize=8)
ax3.set_xlabel('RMSE (Millions ₹)', color=DIM)

# ── 4: R² comparison ─────────────────────
ax4 = fig.add_subplot(gs[2, 0])
style_ax(ax4, 'R² — Test vs Cross-Validation')
r2s  = [v['r2'] for v in results.values()]
cvs  = [v['cv_r2'] for v in results.values()]
xi   = np.arange(len(results)); w = 0.35
ax4.bar(xi-w/2, r2s, w, label='Test R²',  color=ACCENT,  edgecolor=DARK)
ax4.bar(xi+w/2, cvs, w, label='CV R²',   color=ORANGE, edgecolor=DARK)
ax4.set_xticks(xi); ax4.set_xticklabels(names_s, fontsize=7.5, color=DIM)
ax4.set_ylabel('R²', color=DIM)
ax4.legend(facecolor=CARD2, labelcolor=WHITE, fontsize=9)
ax4.axhline(0.9, color=GREEN, lw=1, ls=':', alpha=0.7)

# ── 5: Actual vs Predicted ───────────────
ax5 = fig.add_subplot(gs[2, 1])
style_ax(ax5, f'Actual vs Predicted\n({best_name})')
ax5.scatter(y_test/1e6, best['preds']/1e6, alpha=0.45, color=ACCENT, s=16)
lo = min(y_test.min(), best['preds'].min())/1e6
hi = max(y_test.max(), best['preds'].max())/1e6
ax5.plot([lo,hi],[lo,hi], color=GREEN, lw=2.5, ls='--', label='Perfect')
ax5.set_xlabel('Actual (M ₹)', color=DIM); ax5.set_ylabel('Predicted (M ₹)', color=DIM)
ax5.legend(facecolor=CARD2, labelcolor=WHITE, fontsize=9)
ax5.text(0.05, 0.90, f"R²={best['r2']:.4f}\nRMSE=₹{best['rmse']/1e6:.2f}M",
         transform=ax5.transAxes, color=WHITE, fontsize=9,
         bbox=dict(facecolor=CARD2, edgecolor=ACCENT, boxstyle='round,pad=0.4'))

# ── 6: Residuals ─────────────────────────
ax6 = fig.add_subplot(gs[2, 2])
style_ax(ax6, 'Residual Plot')
residuals = (y_test.values - best['preds'])/1e6
ax6.scatter(best['preds']/1e6, residuals, alpha=0.45, color=PINK, s=16)
ax6.axhline(0, color=GREEN, lw=2, ls='--')
ax6.axhline( residuals.std(), color=ACCENT, lw=1, ls=':', alpha=0.7)
ax6.axhline(-residuals.std(), color=ACCENT, lw=1, ls=':', alpha=0.7)
ax6.set_xlabel('Predicted (M ₹)', color=DIM); ax6.set_ylabel('Residual (M ₹)', color=DIM)

# ── 7: Feature Importance ────────────────
ax7 = fig.add_subplot(gs[3, :2])
style_ax(ax7, 'Feature Importance — Random Forest (grouped)')
top = feat_series.head(13)
pal = [GREEN if i<2 else ACCENT if i<6 else DIM for i in range(len(top))]
brs = ax7.barh(top.index[::-1], top.values[::-1], color=pal[::-1],
               edgecolor=DARK, linewidth=0.3, height=0.6)
for bar, val in zip(brs, top.values[::-1]):
    ax7.text(val+0.002, bar.get_y()+bar.get_height()/2,
             f'{val:.4f}', va='center', color=WHITE, fontsize=8.5)
ax7.set_xlabel('Importance', color=DIM)

# ── 8: Pipeline Diagram ──────────────────
ax8 = fig.add_subplot(gs[3, 2])
ax8.set_facecolor(CARD); ax8.axis('off')
ax8.set_title('Pipeline Architecture', color=WHITE, fontsize=12, pad=9, fontweight='bold')

stages = [
    ('Data Ingestion', ACCENT),
    ('EDA', PURPLE),
    ('Preprocessing', ORANGE),
    ('Model Training', GREEN),
    ('Evaluation', PINK),
]
for i, (label, color) in enumerate(stages):
    y_pos = 0.82 - i * 0.17
    rect = FancyBboxPatch((0.1, y_pos-0.06), 0.8, 0.11,
                           boxstyle="round,pad=0.02", linewidth=1.5,
                           edgecolor=color, facecolor=CARD2, transform=ax8.transAxes)
    ax8.add_patch(rect)
    ax8.text(0.5, y_pos, label, ha='center', va='center',
             color=color, fontsize=10, fontweight='bold', transform=ax8.transAxes)
    if i < 4:
        ax8.annotate('', xy=(0.5, y_pos-0.085), xytext=(0.5, y_pos-0.065),
                     xycoords='axes fraction', textcoords='axes fraction',
                     arrowprops=dict(arrowstyle='->', color=DIM, lw=1.5))

# ── 9: Metrics Card ──────────────────────
ax9 = fig.add_subplot(gs[4, :])
ax9.set_facecolor(CARD); ax9.axis('off')
ax9.set_title('Model Comparison Summary', color=WHITE, fontsize=12, pad=9, fontweight='bold')

col_x = [0.08, 0.24, 0.42, 0.58, 0.74]
headers = ['Model', 'RMSE (₹)', 'MAE (₹)', 'R² Score', 'CV R²']
for cx, h in zip(col_x, headers):
    ax9.text(cx, 0.88, h, transform=ax9.transAxes,
             color=DIM, fontsize=9.5, fontweight='bold')

ax9.plot([0.02, 0.98], [0.82, 0.82], color='#30363d', lw=0.8,
         transform=ax9.transAxes, clip_on=False)

for row_i, (name, res) in enumerate(results.items()):
    y_r  = 0.72 - row_i * 0.13
    is_b = name == best_name
    col  = GREEN if is_b else WHITE
    vals = [
        name + (' ★' if is_b else ''),
        f"₹{res['rmse']:,.0f}",
        f"₹{res['mae']:,.0f}",
        f"{res['r2']:.4f}",
        f"{res['cv_r2']:.4f}",
    ]
    for cx, v in zip(col_x, vals):
        ax9.text(cx, y_r, v, transform=ax9.transAxes,
                 color=col, fontsize=9)

plt.savefig('house_price_dashboard.png', dpi=150, bbox_inches='tight', facecolor=DARK)
print("  ✔ Dashboard saved → house_price_dashboard.png")
print("\n✅ Pipeline complete!")
