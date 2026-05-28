"""
Tugas 2: Perbandingan Fitur untuk Klasifikasi Tekstur (Menengah)
================================================================
- Metode ekstraksi fitur: LBP, HOG, GLCM
- Classifier: SVM, Random Forest
- Dataset: Describable Textures Dataset (DTD) — simulasi dengan dataset tekstur
  dari skimage (karena DTD memerlukan download manual ~600MB)
  Untuk dataset nyata: https://www.robots.ox.ac.uk/~vgg/data/dtd/
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
import warnings
import time
import os

# Ekstraksi fitur tekstur
from skimage.feature import local_binary_pattern, hog, graycomatrix, graycoprops
from skimage import io, color, transform, filters
from skimage.data import brick, checkerboard, grass

warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────
# 1. Pembuatan Dataset Tekstur Simulasi
# ─────────────────────────────────────────────

def generate_texture_dataset(n_per_class=80, img_size=64, seed=42):
    """
    Buat dataset tekstur sintetis 6 kelas.
    Gunakan ini jika tidak ada akses ke DTD asli.
    Kelas: bricks, checkerboard, noise_fine, noise_coarse, stripes_h, stripes_v
    """
    np.random.seed(seed)
    images, labels = [], []

    print("Membuat dataset tekstur sintetis (6 kelas)...")

    for i in range(n_per_class):
        rng = np.random.default_rng(seed + i)

        # ── Kelas 0: Bricks (gradient + noise) ──
        img = np.zeros((img_size, img_size))
        for r in range(0, img_size, 8):
            offset = 4 if (r // 8) % 2 == 0 else 0
            for c in range(0, img_size, 16):
                img[r:r+7, (c+offset)%img_size:(c+offset+15)%img_size] = 0.8
        img += rng.normal(0, 0.05, img.shape)
        images.append(np.clip(img, 0, 1))
        labels.append('bricks')

        # ── Kelas 1: Checkerboard ──
        sz = rng.integers(4, 12)
        img = np.zeros((img_size, img_size))
        for r in range(img_size):
            for c in range(img_size):
                if ((r // sz) + (c // sz)) % 2 == 0:
                    img[r, c] = 1.0
        img += rng.normal(0, 0.05, img.shape)
        images.append(np.clip(img, 0, 1))
        labels.append('checkerboard')

        # ── Kelas 2: Fine Noise ──
        img = rng.uniform(0, 1, (img_size, img_size))
        images.append(img)
        labels.append('fine_noise')

        # ── Kelas 3: Coarse Noise (blurred) ──
        img = rng.uniform(0, 1, (img_size, img_size))
        img = filters.gaussian(img, sigma=rng.uniform(3, 6))
        images.append(img)
        labels.append('coarse_noise')

        # ── Kelas 4: Horizontal Stripes ──
        freq = rng.integers(4, 12)
        img = np.tile(np.linspace(0, 1, freq), img_size * (img_size // freq + 1))[:img_size * img_size]
        img = img.reshape(img_size, img_size)
        img += rng.normal(0, 0.05, img.shape)
        images.append(np.clip(img, 0, 1))
        labels.append('stripes_h')

        # ── Kelas 5: Vertical Stripes ──
        freq = rng.integers(4, 12)
        img = np.tile(np.linspace(0, 1, freq), img_size * (img_size // freq + 1))[:img_size * img_size]
        img = img.reshape(img_size, img_size).T
        img += rng.normal(0, 0.05, img.shape)
        images.append(np.clip(img, 0, 1))
        labels.append('stripes_v')

    X = np.array(images)
    y = np.array(labels)
    print(f"Dataset: {X.shape[0]} gambar, ukuran {img_size}x{img_size}, {len(set(y))} kelas")
    print(f"Kelas  : {sorted(set(y))}\n")
    return X, y


# ─────────────────────────────────────────────
# 2. Ekstraksi Fitur
# ─────────────────────────────────────────────

def extract_lbp(images, radius=3, n_points=24):
    """Local Binary Pattern: menangkap pola tekstur lokal."""
    features = []
    for img in images:
        img_uint8 = (img * 255).astype(np.uint8)
        lbp = local_binary_pattern(img_uint8, n_points, radius, method='uniform')
        hist, _ = np.histogram(lbp.ravel(), bins=n_points + 2,
                                range=(0, n_points + 2), density=True)
        features.append(hist)
    return np.array(features)


def extract_hog(images, pixels_per_cell=8, cells_per_block=2):
    """Histogram of Oriented Gradients: menangkap struktur tepi & gradien."""
    features = []
    for img in images:
        hog_feat = hog(img,
                       orientations=9,
                       pixels_per_cell=(pixels_per_cell, pixels_per_cell),
                       cells_per_block=(cells_per_block, cells_per_block),
                       feature_vector=True)
        features.append(hog_feat)
    return np.array(features)


def extract_glcm(images, distances=[1, 3], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4]):
    """
    Gray Level Co-occurrence Matrix: menangkap statistik tekstur (contrast,
    dissimilarity, homogeneity, energy, correlation, ASM).
    """
    features = []
    props = ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation', 'ASM']
    for img in images:
        img_uint8 = (img * 255).astype(np.uint8)
        glcm = graycomatrix(img_uint8, distances=distances, angles=angles,
                            levels=256, symmetric=True, normed=True)
        feat = []
        for prop in props:
            val = graycoprops(glcm, prop)
            feat.extend(val.ravel())
        features.append(feat)
    return np.array(features)


# ─────────────────────────────────────────────
# 3. Klasifikasi & Evaluasi
# ─────────────────────────────────────────────

def run_experiments(X, y):
    """
    Jalankan semua kombinasi fitur × classifier dengan 5-fold CV.
    Returns: dict hasil eksperimen
    """
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    class_names = le.classes_

    print("Mengekstraksi fitur...")
    t0 = time.time()
    feat_lbp  = extract_lbp(X)
    t_lbp = time.time() - t0
    print(f"  LBP  selesai: {feat_lbp.shape[1]} dim | {t_lbp:.2f}s")

    t0 = time.time()
    feat_hog  = extract_hog(X)
    t_hog = time.time() - t0
    print(f"  HOG  selesai: {feat_hog.shape[1]} dim | {t_hog:.2f}s")

    t0 = time.time()
    feat_glcm = extract_glcm(X)
    t_glcm = time.time() - t0
    print(f"  GLCM selesai: {feat_glcm.shape[1]} dim | {t_glcm:.2f}s")
    print()

    features_dict = {
        'LBP' : feat_lbp,
        'HOG' : feat_hog,
        'GLCM': feat_glcm,
    }

    classifiers = {
        'SVM': SVC(kernel='rbf', C=10, gamma='scale', random_state=42),
        'RandomForest': RandomForestClassifier(n_estimators=200, random_state=42),
    }

    results = {}
    print("=" * 70)
    print(f"{'Fitur':<8} {'Classifier':<16} {'CV Mean':>10} {'CV Std':>10} {'Train':>10} {'Test':>10}")
    print("-" * 70)

    X_train, X_test, y_train, y_test = train_test_split(
        np.arange(len(y_enc)), y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )

    for feat_name, feat in features_dict.items():
        for clf_name, clf in classifiers.items():
            key = f"{feat_name}+{clf_name}"

            pipeline = Pipeline([
                ('scaler', StandardScaler()),
                ('clf', clf)
            ])

            # 5-fold CV
            cv_scores = cross_val_score(pipeline, feat, y_enc, cv=5, scoring='accuracy')

            # Train/test split
            pipeline.fit(feat[X_train], y_train)
            y_pred = pipeline.predict(feat[X_test])
            train_acc = pipeline.score(feat[X_train], y_train)
            test_acc  = accuracy_score(y_test, y_pred)

            results[key] = {
                'cv_mean'   : cv_scores.mean(),
                'cv_std'    : cv_scores.std(),
                'train_acc' : train_acc,
                'test_acc'  : test_acc,
                'y_pred'    : y_pred,
                'y_test'    : y_test,
                'feat_dim'  : feat.shape[1],
            }

            print(f"{feat_name:<8} {clf_name:<16} {cv_scores.mean():>10.4f} {cv_scores.std():>10.4f} "
                  f"{train_acc:>10.4f} {test_acc:>10.4f}")

    print("=" * 70)
    best_key = max(results, key=lambda k: results[k]['cv_mean'])
    print(f"\nKombinasi Terbaik: {best_key} | CV Mean: {results[best_key]['cv_mean']:.4f}")
    print()

    return results, y_test, class_names


# ─────────────────────────────────────────────
# 4. Visualisasi
# ─────────────────────────────────────────────

def visualize_results(results, X_sample, y_sample, class_names):
    """Buat dashboard visualisasi hasil eksperimen."""

    keys      = list(results.keys())
    cv_means  = [results[k]['cv_mean']  for k in keys]
    cv_stds   = [results[k]['cv_std']   for k in keys]
    test_accs = [results[k]['test_acc'] for k in keys]

    fig = plt.figure(figsize=(20, 14))
    fig.suptitle("Tugas 2: Perbandingan Fitur Tekstur (LBP, HOG, GLCM)\n"
                 "Classifier: SVM & Random Forest | Dataset: Tekstur Sintetis",
                 fontsize=15, fontweight='bold')
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

    colors_feat = {'LBP': '#4C72B0', 'HOG': '#DD8452', 'GLCM': '#55A868'}
    bar_colors  = [colors_feat[k.split('+')[0]] for k in keys]

    # ── Plot 1: CV Accuracy ──
    ax1 = fig.add_subplot(gs[0, :2])
    x = np.arange(len(keys))
    bars = ax1.bar(x, cv_means, yerr=cv_stds, capsize=5, color=bar_colors,
                   edgecolor='black', alpha=0.85, width=0.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(keys, rotation=20, ha='right', fontsize=10)
    ax1.set_ylabel('Akurasi CV (5-fold)', fontsize=12)
    ax1.set_title('Perbandingan Akurasi Cross-Validation (5-Fold)', fontsize=13)
    ax1.set_ylim(0, 1.05)
    for bar, val in zip(bars, cv_means):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                 f'{val:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    from matplotlib.patches import Patch
    legend_elems = [Patch(facecolor=c, label=n) for n, c in colors_feat.items()]
    ax1.legend(handles=legend_elems, title='Metode Fitur', fontsize=9)
    ax1.grid(True, alpha=0.3, axis='y')

    # ── Plot 2: Train vs Test ──
    ax2 = fig.add_subplot(gs[0, 2])
    train_accs = [results[k]['train_acc'] for k in keys]
    x_short = np.arange(len(keys))
    ax2.plot(x_short, train_accs, 'o-', color='royalblue', label='Train', linewidth=2, markersize=7)
    ax2.plot(x_short, test_accs,  's--', color='tomato',    label='Test',  linewidth=2, markersize=7)
    ax2.set_xticks(x_short)
    ax2.set_xticklabels([k.replace('+', '\n') for k in keys], fontsize=8)
    ax2.set_ylabel('Akurasi', fontsize=11)
    ax2.set_title('Train vs Test Accuracy', fontsize=12)
    ax2.legend(fontsize=10)
    ax2.set_ylim(0, 1.05)
    ax2.grid(True, alpha=0.3)

    # ── Plot 3: Heatmap CV per kombinasi ──
    ax3 = fig.add_subplot(gs[1, 0])
    feat_names = ['LBP', 'HOG', 'GLCM']
    clf_names  = ['SVM', 'RandomForest']
    heat_data  = np.array([[results[f"{f}+{c}"]['cv_mean'] for c in clf_names] for f in feat_names])
    im = ax3.imshow(heat_data, cmap='YlOrRd', vmin=0, vmax=1, aspect='auto')
    plt.colorbar(im, ax=ax3)
    ax3.set_xticks([0, 1])
    ax3.set_xticklabels(clf_names, fontsize=10)
    ax3.set_yticks([0, 1, 2])
    ax3.set_yticklabels(feat_names, fontsize=10)
    ax3.set_title('Heatmap CV Mean\n(Fitur × Classifier)', fontsize=12)
    for i in range(len(feat_names)):
        for j in range(len(clf_names)):
            ax3.text(j, i, f"{heat_data[i,j]:.3f}",
                     ha='center', va='center', fontsize=11, fontweight='bold',
                     color='white' if heat_data[i,j] > 0.7 else 'black')

    # ── Plot 4 & 5: Confusion Matrix best 2 ──
    sorted_keys = sorted(keys, key=lambda k: results[k]['cv_mean'], reverse=True)
    for idx, ax_pos in enumerate([(gs[1, 1], gs[1, 2])]):
        for j, (g, sk) in enumerate(zip(ax_pos, sorted_keys[:2])):
            ax = fig.add_subplot(g)
            cm = confusion_matrix(results[sk]['y_test'], results[sk]['y_pred'])
            im2 = ax.imshow(cm, interpolation='nearest', cmap='Blues')
            ax.set_title(f'CM: {sk}\n(CV={results[sk]["cv_mean"]:.3f})', fontsize=10)
            ticks = np.arange(len(class_names))
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
            ax.set_xticklabels(class_names, rotation=40, ha='right', fontsize=8)
            ax.set_yticklabels(class_names, fontsize=8)
            for ii in range(cm.shape[0]):
                for jj in range(cm.shape[1]):
                    ax.text(jj, ii, str(cm[ii, jj]), ha='center', va='center',
                            color='white' if cm[ii, jj] > cm.max()/2 else 'black', fontsize=9)

    # ── Plot 6: Sample tekstur ──
    ax6 = fig.add_subplot(gs[2, :])
    unique_labels = sorted(set(y_sample))
    n_show = min(len(unique_labels), 6)
    for j, label in enumerate(unique_labels[:n_show]):
        idx_sample = np.where(y_sample == label)[0][0]
        ax = fig.add_axes([0.05 + j * 0.155, 0.02, 0.14, 0.17])
        ax.imshow(X_sample[idx_sample], cmap='gray', vmin=0, vmax=1)
        ax.set_title(label, fontsize=9)
        ax.axis('off')
    ax6.axis('off')
    ax6.set_title('Contoh Sampel Tiap Kelas Tekstur', fontsize=12, x=0.5, y=0.95)

    plt.savefig('tugas2_hasil.png', dpi=150, bbox_inches='tight')
    print("Visualisasi disimpan ke: tugas2_hasil.png")
    plt.show()


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print("\n" + "=" * 70)
    print("  TUGAS 2: PERBANDINGAN FITUR UNTUK KLASIFIKASI TEKSTUR")
    print("  Fitur: LBP, HOG, GLCM | Classifier: SVM, Random Forest")
    print("  Dataset: Tekstur Sintetis (6 kelas)")
    print("=" * 70 + "\n")

    # 1. Load data
    X, y = generate_texture_dataset(n_per_class=80, img_size=64)

    # 2. Jalankan eksperimen
    results, y_test, class_names = run_experiments(X, y)

    # 3. Analisis mendalam per kombinasi
    print("\n" + "=" * 70)
    print("ANALISIS MENDALAM - CLASSIFICATION REPORT")
    print("=" * 70)
    for key in results:
        print(f"\n── {key} ──")
        print(classification_report(
            results[key]['y_test'],
            results[key]['y_pred'],
            target_names=class_names
        ))

    # 4. Visualisasi
    visualize_results(results, X, y, class_names)

    # 5. Kesimpulan
    print("\n" + "=" * 70)
    print("KESIMPULAN")
    print("=" * 70)
    sorted_r = sorted(results.items(), key=lambda x: x[1]['cv_mean'], reverse=True)
    for rank, (key, val) in enumerate(sorted_r, 1):
        print(f"#{rank} {key:<22} CV={val['cv_mean']:.4f}±{val['cv_std']:.4f}  Test={val['test_acc']:.4f}")


if __name__ == "__main__":
    main()