import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from math import pi
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("="*70)
print("FOOTBALL PLAYERS CLUSTERING - AUTO VISUALIZATION")
print("="*70)

# ============================================
# 1. LOAD DATA
# ============================================
print("\n[1/12] Loading dataset...")
df = pd.read_csv('players_data-2024_2025.csv')
print(f"✓ Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")

# ============================================
# 2. AUTO DETECT FEATURES
# ============================================
print("\n[2/12] Auto-detecting features...")

# Fungsi untuk mencari kolom berdasarkan keyword
def find_columns(df, keywords):
    found = []
    for col in df.columns:
        col_lower = col.lower()
        if any(kw.lower() in col_lower for kw in keywords):
            found.append(col)
    return found

# Cari kolom untuk setiap kategori
passing_cols = find_columns(df, ['pass', 'assist'])
shooting_cols = find_columns(df, ['goal', 'shot', 'xg'])
dribbling_cols = find_columns(df, ['dribble', 'take_on', 'carry'])
defensive_cols = find_columns(df, ['tackle', 'interception', 'block', 'clearance'])
duel_cols = find_columns(df, ['duel', 'aerial'])
playmaking_cols = find_columns(df, ['sca', 'gca', 'key'])

print(f"  - Passing cols: {len(passing_cols)}")
print(f"  - Shooting cols: {len(shooting_cols)}")
print(f"  - Dribbling cols: {len(dribbling_cols)}")
print(f"  - Defensive cols: {len(defensive_cols)}")
print(f"  - Duel cols: {len(duel_cols)}")
print(f"  - Playmaking cols: {len(playmaking_cols)}")

# Pilih features yang numerik dan tidak banyak missing
features = []
all_potential_cols = (passing_cols[:3] + shooting_cols[:3] + dribbling_cols[:2] + 
                     defensive_cols[:4] + duel_cols[:2] + playmaking_cols[:2])

for col in all_potential_cols:
    if col in df.columns:
        if df[col].dtype in ['int64', 'float64']:
            missing_pct = df[col].isnull().sum() / len(df) * 100
            if missing_pct < 50:  # Ambil kolom dengan missing < 50%
                features.append(col)

# Pastikan minimal 10 features
if len(features) < 10:
    # Fallback: ambil semua kolom numerik
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    # Filter yang bukan ID atau year
    numeric_cols = [c for c in numeric_cols if not any(x in c.lower() for x in ['id', 'year', 'born', 'age'])]
    features = numeric_cols[:15]

features = list(set(features))[:15]  # Ambil max 15 features unique

print(f"\n✓ Selected {len(features)} features:")
for i, feat in enumerate(features, 1):
    print(f"  {i:2d}. {feat}")

# ============================================
# 3. DATA PREPROCESSING
# ============================================
print("\n[3/12] Preprocessing data...")

# Handle missing values
for col in features:
    df[col].fillna(df[col].median(), inplace=True)

# Remove rows with too many missing
df_clean = df.dropna(subset=features, thresh=len(features)*0.7)
print(f"✓ Data cleaned: {len(df_clean)} rows remaining")

# Extract features
X = df_clean[features].copy()

# Remove outliers (optional)
from scipy import stats
z_scores = np.abs(stats.zscore(X))
X_filtered = X[(z_scores < 4).all(axis=1)]
df_clean = df_clean.loc[X_filtered.index]

print(f"✓ After outlier removal: {len(df_clean)} rows")

# Standardization
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_filtered)

# ============================================
# 4. DIAGRAM 1: DISTRIBUSI DATA
# ============================================
print("\n[4/12] Creating diagram 1: Distribusi Data...")

fig, axes = plt.subplots(3, 3, figsize=(16, 12))
fig.suptitle('Distribusi Statistik Utama Pemain', fontsize=16, fontweight='bold')

for idx in range(9):
    if idx < len(features):
        ax = axes[idx // 3, idx % 3]
        X_filtered[features[idx]].hist(bins=30, ax=ax, color='skyblue', edgecolor='black', alpha=0.7)
        ax.set_title(f'{features[idx]}', fontsize=9, fontweight='bold')
        ax.set_xlabel('')
        ax.set_ylabel('Frequency')
        ax.grid(alpha=0.3)
    else:
        axes[idx // 3, idx % 3].axis('off')

plt.tight_layout()
plt.savefig('1_distribusi_data.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Saved: 1_distribusi_data.png")

# ============================================
# 5. DIAGRAM 2: CORRELATION HEATMAP
# ============================================
print("\n[5/12] Creating diagram 2: Correlation Heatmap...")

plt.figure(figsize=(14, 10))
correlation_matrix = X_filtered.corr()
mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))

sns.heatmap(correlation_matrix, mask=mask, annot=True, fmt='.2f', 
            cmap='coolwarm', center=0, square=True, linewidths=1,
            cbar_kws={"shrink": 0.8})
plt.title('Correlation Matrix - Features untuk Clustering', fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('2_correlation_heatmap.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Saved: 2_correlation_heatmap.png")

# ============================================
# 6. DIAGRAM 3 & 4: ELBOW & SILHOUETTE
# ============================================
print("\n[6/12] Creating diagram 3 & 4: Elbow Method & Silhouette...")

inertias = []
silhouette_scores = []
K_range = range(2, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertias.append(kmeans.inertia_)
    
    labels = kmeans.labels_
    score = silhouette_score(X_scaled, labels)
    silhouette_scores.append(score)

# Elbow Method
plt.figure(figsize=(10, 6))
plt.plot(K_range, inertias, marker='o', linewidth=2, markersize=10, color='darkblue')
plt.xlabel('Number of Clusters (k)', fontsize=12, fontweight='bold')
plt.ylabel('Inertia', fontsize=12, fontweight='bold')
plt.title('Elbow Method - Menentukan Jumlah Cluster Optimal', fontsize=14, fontweight='bold')
plt.grid(alpha=0.3)
plt.xticks(K_range)
plt.axvline(x=3, color='red', linestyle='--', alpha=0.7, label='k=3')
plt.legend()
plt.tight_layout()
plt.savefig('3_elbow_method.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Saved: 3_elbow_method.png")

# Silhouette Analysis
plt.figure(figsize=(10, 6))
plt.plot(K_range, silhouette_scores, marker='s', linewidth=2, markersize=10, color='green')
plt.xlabel('Number of Clusters (k)', fontsize=12, fontweight='bold')
plt.ylabel('Silhouette Score', fontsize=12, fontweight='bold')
plt.title('Silhouette Score Analysis', fontsize=14, fontweight='bold')
plt.grid(alpha=0.3)
plt.xticks(K_range)
max_score = max(silhouette_scores)
max_k = K_range[silhouette_scores.index(max_score)]
plt.axvline(x=max_k, color='red', linestyle='--', alpha=0.7, label=f'Best k={max_k} (Score={max_score:.3f})')
plt.axhline(y=0.4, color='orange', linestyle=':', alpha=0.7, label='Target ≥ 0.40')
plt.legend()
plt.tight_layout()
plt.savefig('4_silhouette_analysis.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Saved: 4_silhouette_analysis.png")

print(f"\n  Best k: {max_k} with Silhouette Score: {max_score:.4f}")

# ============================================
# 7. TRAIN FINAL MODEL
# ============================================
print(f"\n[7/12] Training final model with k=3...")

kmeans_final = KMeans(n_clusters=3, random_state=42, n_init=20, max_iter=300)
cluster_labels = kmeans_final.fit_predict(X_scaled)

df_clean['cluster'] = cluster_labels

# Evaluasi
silhouette = silhouette_score(X_scaled, cluster_labels)
dbi = davies_bouldin_score(X_scaled, cluster_labels)
ch_score = calinski_harabasz_score(X_scaled, cluster_labels)

print(f"\n  Silhouette Score: {silhouette:.4f}")
print(f"  Davies-Bouldin Index: {dbi:.4f}")
print(f"  Calinski-Harabasz Score: {ch_score:.2f}")

# ============================================
# 8. DIAGRAM 5: CLUSTER DISTRIBUTION
# ============================================
print("\n[8/12] Creating diagram 5: Cluster Distribution...")

cluster_counts = df_clean['cluster'].value_counts().sort_index()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']

# Pie chart
labels = [f'Cluster {i}\n({cluster_counts[i]} pemain)' for i in range(3)]
ax1.pie(cluster_counts, labels=labels, autopct='%1.1f%%', colors=colors, 
        startangle=90, textprops={'fontsize': 11, 'fontweight': 'bold'})
ax1.set_title('Distribusi Pemain per Cluster', fontsize=13, fontweight='bold')

# Bar chart
ax2.bar(range(3), cluster_counts, color=colors, edgecolor='black', linewidth=1.5)
ax2.set_xlabel('Cluster', fontsize=12, fontweight='bold')
ax2.set_ylabel('Jumlah Pemain', fontsize=12, fontweight='bold')
ax2.set_title('Jumlah Pemain per Cluster', fontsize=13, fontweight='bold')
ax2.set_xticks(range(3))
ax2.set_xticklabels([f'Cluster {i}' for i in range(3)])
ax2.grid(axis='y', alpha=0.3)

for i, v in enumerate(cluster_counts):
    ax2.text(i, v + max(cluster_counts)*0.02, str(v), ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig('5_cluster_distribution.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Saved: 5_cluster_distribution.png")

# ============================================
# 9. DIAGRAM 6: PCA 2D
# ============================================
print("\n[9/12] Creating diagram 6: PCA 2D Visualization...")

pca_2d = PCA(n_components=2)
X_pca = pca_2d.fit_transform(X_scaled)

plt.figure(figsize=(12, 8))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=cluster_labels, 
                      cmap='viridis', s=60, alpha=0.6, edgecolors='black', linewidth=0.5)

centroids_pca = pca_2d.transform(kmeans_final.cluster_centers_)
plt.scatter(centroids_pca[:, 0], centroids_pca[:, 1], 
            c='red', s=300, alpha=0.8, edgecolors='black', linewidth=2,
            marker='*', label='Centroids')

plt.xlabel(f'PC1 ({pca_2d.explained_variance_ratio_[0]:.1%} variance)', fontsize=12, fontweight='bold')
plt.ylabel(f'PC2 ({pca_2d.explained_variance_ratio_[1]:.1%} variance)', fontsize=12, fontweight='bold')
plt.title('K-Means Clustering - PCA 2D Visualization', fontsize=14, fontweight='bold')
plt.colorbar(scatter, label='Cluster')
plt.legend(fontsize=10)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('6_pca_2d_visualization.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Saved: 6_pca_2d_visualization.png")

# ============================================
# 10. DIAGRAM 7: PCA 3D
# ============================================
print("\n[10/12] Creating diagram 7: PCA 3D Visualization...")

from mpl_toolkits.mplot3d import Axes3D

pca_3d = PCA(n_components=3)
X_pca_3d = pca_3d.fit_transform(X_scaled)

fig = plt.figure(figsize=(12, 9))
ax = fig.add_subplot(111, projection='3d')

scatter = ax.scatter(X_pca_3d[:, 0], X_pca_3d[:, 1], X_pca_3d[:, 2], 
                     c=cluster_labels, cmap='viridis', s=50, alpha=0.6, edgecolors='black', linewidth=0.3)

centroids_3d = pca_3d.transform(kmeans_final.cluster_centers_)
ax.scatter(centroids_3d[:, 0], centroids_3d[:, 1], centroids_3d[:, 2],
           c='red', s=400, alpha=0.9, edgecolors='black', linewidth=2, marker='*')

ax.set_xlabel(f'PC1 ({pca_3d.explained_variance_ratio_[0]:.1%})', fontweight='bold')
ax.set_ylabel(f'PC2 ({pca_3d.explained_variance_ratio_[1]:.1%})', fontweight='bold')
ax.set_zlabel(f'PC3 ({pca_3d.explained_variance_ratio_[2]:.1%})', fontweight='bold')
ax.set_title('K-Means Clustering - 3D Visualization', fontsize=14, fontweight='bold', pad=20)

plt.colorbar(scatter, label='Cluster', shrink=0.5)
plt.tight_layout()
plt.savefig('7_pca_3d_visualization.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Saved: 7_pca_3d_visualization.png")

# ============================================
# 11. DIAGRAM 8: CLUSTER PROFILES HEATMAP
# ============================================
print("\n[11/12] Creating diagram 8: Cluster Profiles Heatmap...")

cluster_profiles = df_clean.groupby('cluster')[features].mean()
cluster_profiles_norm = (cluster_profiles - cluster_profiles.mean()) / cluster_profiles.std()

plt.figure(figsize=(14, 6))
sns.heatmap(cluster_profiles_norm.T, annot=True, fmt='.2f', 
            cmap='RdYlGn', center=0, linewidths=1, cbar_kws={"label": "Normalized Value"})
plt.xlabel('Cluster', fontsize=12, fontweight='bold')
plt.ylabel('Features', fontsize=12, fontweight='bold')
plt.title('Cluster Profiles Heatmap (Normalized)', fontsize=14, fontweight='bold', pad=20)
plt.xticks([0.5, 1.5, 2.5], ['Cluster 0', 'Cluster 1', 'Cluster 2'], rotation=0)
plt.tight_layout()
plt.savefig('8_cluster_profiles_heatmap.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Saved: 8_cluster_profiles_heatmap.png")

# ============================================
# 12. DIAGRAM 9: RADAR CHART
# ============================================
print("\n[12/12] Creating diagram 9: Radar Chart...")

# Pilih 8 features untuk radar
radar_features = features[:8]

cluster_profiles_radar = df_clean.groupby('cluster')[radar_features].mean()
for col in radar_features:
    max_val = cluster_profiles_radar[col].max()
    if max_val > 0:
        cluster_profiles_radar[col] = cluster_profiles_radar[col] / max_val

categories = [f[:15] for f in radar_features]  # Shorten names
N = len(categories)
angles = [n / float(N) * 2 * pi for n in range(N)]
angles += angles[:1]

fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))

colors_radar = ['#FF6B6B', '#4ECDC4', '#45B7D1']
cluster_names = ['Cluster 0', 'Cluster 1', 'Cluster 2']

for idx, cluster in enumerate(range(3)):
    values = cluster_profiles_radar.loc[cluster].values.tolist()
    values += values[:1]
    ax.plot(angles, values, 'o-', linewidth=2, label=cluster_names[idx], color=colors_radar[idx])
    ax.fill(angles, values, alpha=0.25, color=colors_radar[idx])

ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, size=10, fontweight='bold')
ax.set_ylim(0, 1)
ax.set_title('Cluster Comparison - Radar Chart', size=14, fontweight='bold', pad=20)
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
ax.grid(True)

plt.tight_layout()
plt.savefig('9_radar_chart_comparison.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Saved: 9_radar_chart_comparison.png")

# ============================================
# 13. SAVE SUMMARY
# ============================================
summary_stats = df_clean.groupby('cluster')[features].agg(['mean', 'std'])
summary_stats.to_csv('cluster_summary_statistics.csv')
print("\n✓ Saved: cluster_summary_statistics.csv")

# Save cluster assignments
df_clean[['cluster'] + features].to_csv('clustering_results.csv', index=False)
print("✓ Saved: clustering_results.csv")

print("\n" + "="*70)
print("SEMUA DIAGRAM BERHASIL DIBUAT!")
print("="*70)
print("\nFile yang dihasilkan:")
print("1.  1_distribusi_data.png")
print("2.  2_correlation_heatmap.png")
print("3.  3_elbow_method.png")
print("4.  4_silhouette_analysis.png")
print("5.  5_cluster_distribution.png")
print("6.  6_pca_2d_visualization.png")
print("7.  7_pca_3d_visualization.png")
print("8.  8_cluster_profiles_heatmap.png")
print("9.  9_radar_chart_comparison.png")
print("10. cluster_summary_statistics.csv")
print("11. clustering_results.csv")
print("\n✓ Semua diagram siap digunakan untuk laporan!")
print("="*70)