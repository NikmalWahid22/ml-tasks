"""
Tugas 1: Implementasi KNN dari Nol (Fundamental)
=================================================
- Implementasi KNN tanpa sklearn
- Perbandingan dengan sklearn KNN
- Evaluasi K (1, 3, 5, 7, 10, 15) dengan 5-fold Cross Validation
- Dataset: Iris Dataset (dari sklearn.datasets)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from collections import Counter
from sklearn.datasets import load_iris
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
import time

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 1. Implementasi KNN dari Nol
# ─────────────────────────────────────────────

class KNNFromScratch:
    """
    Implementasi K-Nearest Neighbors dari nol menggunakan Euclidean Distance.
    """

    def __init__(self, k=3):
        self.k = k
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        """Simpan data training."""
        self.X_train = np.array(X)
        self.y_train = np.array(y)

    def _euclidean_distance(self, x1, x2):
        """Hitung jarak Euclidean antara dua titik."""
        return np.sqrt(np.sum((x1 - x2) ** 2))

    def _predict_single(self, x):
        """Prediksi kelas untuk satu sampel."""
        # Hitung jarak ke semua data training
        distances = [self._euclidean_distance(x, x_train) for x_train in self.X_train]

        # Ambil indeks K tetangga terdekat
        k_indices = np.argsort(distances)[:self.k]

        # Ambil label K tetangga terdekat
        k_labels = [self.y_train[i] for i in k_indices]

        # Voting mayoritas
        most_common = Counter(k_labels).most_common(1)
        return most_common[0][0]

    def predict(self, X):
        """Prediksi kelas untuk sekumpulan sampel."""
        return np.array([self._predict_single(x) for x in X])

    def score(self, X, y):
        """Hitung akurasi."""
        predictions = self.predict(X)
        return accuracy_score(y, predictions)


# ─────────────────────────────────────────────
# 2. Load & Persiapkan Dataset
# ─────────────────────────────────────────────

def load_and_prepare_data():
    """Load Iris dataset dan normalisasi fitur."""
    print("=" * 60)
    print("DATASET: Iris Dataset")
    print("=" * 60)

    iris = load_iris()
    X, y = iris.data, iris.target

    print(f"Jumlah Sampel   : {X.shape[0]}")
    print(f"Jumlah Fitur    : {X.shape[1]}")
    print(f"Nama Fitur      : {iris.feature_names}")
    print(f"Kelas           : {iris.target_names}")
    print(f"Distribusi Kelas: {dict(Counter(y))}")
    print()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, iris


# ─────────────────────────────────────────────
# 3. Cross Validation 5-Fold untuk Berbagai K
# ─────────────────────────────────────────────

def evaluate_k_values(X, y, k_values):
    """
    Evaluasi pengaruh nilai K menggunakan 5-fold cross-validation.
    Membandingkan implementasi scratch vs sklearn.
    """
    print("=" * 60)
    print("5-FOLD CROSS VALIDATION - PENGARUH NILAI K")
    print("=" * 60)
    print(f"{'K':<6} {'Scratch Mean':>14} {'Scratch Std':>12} {'Sklearn Mean':>14} {'Sklearn Std':>12} {'Selisih':>10}")
    print("-" * 68)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    scratch_scores = {}
    sklearn_scores = {}

    for k in k_values:
        # --- Scratch KNN ---
        fold_scratch = []
        for train_idx, val_idx in kf.split(X):
            X_tr, X_val = X[train_idx], X[val_idx]
            y_tr, y_val = y[train_idx], y[val_idx]

            knn = KNNFromScratch(k=k)
            knn.fit(X_tr, y_tr)
            acc = knn.score(X_val, y_val)
            fold_scratch.append(acc)

        # --- Sklearn KNN ---
        knn_sk = KNeighborsClassifier(n_neighbors=k)
        sk_scores = cross_val_score(knn_sk, X, y, cv=kf, scoring='accuracy')

        scratch_mean = np.mean(fold_scratch)
        scratch_std  = np.std(fold_scratch)
        sklearn_mean = np.mean(sk_scores)
        sklearn_std  = np.std(sk_scores)

        scratch_scores[k] = (scratch_mean, scratch_std, fold_scratch)
        sklearn_scores[k]  = (sklearn_mean, sklearn_std, sk_scores.tolist())

        diff = abs(scratch_mean - sklearn_mean)
        print(f"{k:<6} {scratch_mean:.4f} ± {scratch_std:.4f}  {sklearn_mean:.4f} ± {sklearn_std:.4f}  {diff:.6f}")

    print()
    return scratch_scores, sklearn_scores


# ─────────────────────────────────────────────
# 4. Evaluasi Best Model
# ─────────────────────────────────────────────

def full_evaluation(X, y, best_k):
    """Evaluasi mendalam dengan best K: classification report & confusion matrix."""
    from sklearn.model_selection import train_test_split

    print("=" * 60)
    print(f"EVALUASI LENGKAP DENGAN K = {best_k}")
    print("=" * 60)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scratch
    t0 = time.time()
    knn_scratch = KNNFromScratch(k=best_k)
    knn_scratch.fit(X_train, y_train)
    y_pred_scratch = knn_scratch.predict(X_test)
    t_scratch = time.time() - t0

    # Sklearn
    t0 = time.time()
    knn_sk = KNeighborsClassifier(n_neighbors=best_k)
    knn_sk.fit(X_train, y_train)
    y_pred_sk = knn_sk.predict(X_test)
    t_sklearn = time.time() - t0

    iris = load_iris()
    target_names = iris.target_names

    print("\n[KNN dari Nol]")
    print(f"Waktu Inferensi: {t_scratch:.4f} detik")
    print(f"Akurasi        : {accuracy_score(y_test, y_pred_scratch):.4f}")
    print(classification_report(y_test, y_pred_scratch, target_names=target_names))

    print("\n[Sklearn KNN]")
    print(f"Waktu Inferensi: {t_sklearn:.4f} detik")
    print(f"Akurasi        : {accuracy_score(y_test, y_pred_sk):.4f}")
    print(classification_report(y_test, y_pred_sk, target_names=target_names))

    cm_scratch = confusion_matrix(y_test, y_pred_scratch)
    cm_sklearn  = confusion_matrix(y_test, y_pred_sk)

    return cm_scratch, cm_sklearn, target_names


# ─────────────────────────────────────────────
# 5. Visualisasi
# ─────────────────────────────────────────────

def plot_results(k_values, scratch_scores, sklearn_scores, cm_scratch, cm_sklearn, target_names):
    """Buat visualisasi komprehensif hasil eksperimen."""

    fig = plt.figure(figsize=(18, 12))
    fig.suptitle("Tugas 1: KNN dari Nol vs Sklearn\nDataset: Iris", fontsize=16, fontweight='bold')
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

    # ── Plot 1: Akurasi vs K ──
    ax1 = fig.add_subplot(gs[0, :2])
    scratch_means = [scratch_scores[k][0] for k in k_values]
    sklearn_means  = [sklearn_scores[k][0]  for k in k_values]
    scratch_stds  = [scratch_scores[k][1] for k in k_values]
    sklearn_stds   = [sklearn_scores[k][1]  for k in k_values]

    ax1.errorbar(k_values, scratch_means, yerr=scratch_stds,
                 marker='o', linewidth=2, capsize=5, color='steelblue', label='KNN Scratch')
    ax1.errorbar(k_values, sklearn_means, yerr=sklearn_stds,
                 marker='s', linewidth=2, capsize=5, color='tomato', linestyle='--', label='Sklearn KNN')

    best_k = k_values[np.argmax(scratch_means)]
    ax1.axvline(x=best_k, color='green', linestyle=':', alpha=0.7, label=f'Best K={best_k}')
    ax1.set_xlabel('Nilai K', fontsize=12)
    ax1.set_ylabel('Akurasi (5-Fold CV)', fontsize=12)
    ax1.set_title('Akurasi vs Nilai K (5-Fold Cross Validation)', fontsize=13)
    ax1.legend(fontsize=10)
    ax1.set_xticks(k_values)
    ax1.set_ylim(0.88, 1.01)
    ax1.grid(True, alpha=0.3)

    # ── Plot 2: Selisih akurasi ──
    ax2 = fig.add_subplot(gs[0, 2])
    diffs = [abs(scratch_scores[k][0] - sklearn_scores[k][0]) for k in k_values]
    bars = ax2.bar(k_values, diffs, color='mediumseagreen', edgecolor='black', alpha=0.8)
    ax2.set_xlabel('Nilai K', fontsize=12)
    ax2.set_ylabel('|Selisih Akurasi|', fontsize=12)
    ax2.set_title('Selisih Akurasi\nScratch vs Sklearn', fontsize=13)
    ax2.set_xticks(k_values)
    for bar, diff in zip(bars, diffs):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.00002,
                 f'{diff:.5f}', ha='center', va='bottom', fontsize=8)
    ax2.grid(True, alpha=0.3, axis='y')

    # ── Plot 3 & 4: Confusion Matrix ──
    def plot_cm(ax, cm, title, cmap='Blues'):
        im = ax.imshow(cm, interpolation='nearest', cmap=cmap)
        plt.colorbar(im, ax=ax)
        tick_marks = np.arange(len(target_names))
        ax.set_xticks(tick_marks)
        ax.set_yticks(tick_marks)
        ax.set_xticklabels(target_names, rotation=30, ha='right', fontsize=9)
        ax.set_yticklabels(target_names, fontsize=9)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                        color='white' if cm[i, j] > cm.max()/2 else 'black', fontsize=12)
        ax.set_ylabel('True Label', fontsize=11)
        ax.set_xlabel('Predicted Label', fontsize=11)
        ax.set_title(title, fontsize=12)

    ax3 = fig.add_subplot(gs[1, 0])
    plot_cm(ax3, cm_scratch, 'Confusion Matrix\n(KNN Scratch)', cmap='Blues')

    ax4 = fig.add_subplot(gs[1, 1])
    plot_cm(ax4, cm_sklearn, 'Confusion Matrix\n(Sklearn KNN)', cmap='Oranges')

    # ── Plot 5: Box Plot per K ──
    ax5 = fig.add_subplot(gs[1, 2])
    data_box = [scratch_scores[k][2] for k in k_values]
    bp = ax5.boxplot(data_box, labels=k_values, patch_artist=True)
    colors = plt.cm.Blues(np.linspace(0.3, 0.9, len(k_values)))
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
    ax5.set_xlabel('Nilai K', fontsize=12)
    ax5.set_ylabel('Akurasi per Fold', fontsize=12)
    ax5.set_title('Distribusi Akurasi per K\n(KNN Scratch)', fontsize=12)
    ax5.grid(True, alpha=0.3, axis='y')

    plt.savefig('tugas1_hasil.png', dpi=150, bbox_inches='tight')
    print("Visualisasi disimpan ke: tugas1_hasil.png")
    plt.show()


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print("\n" + "=" * 60)
    print("  TUGAS 1: IMPLEMENTASI KNN DARI NOL")
    print("  Dataset: Iris | Cross Validation: 5-Fold")
    print("=" * 60 + "\n")

    K_VALUES = [1, 3, 5, 7, 10, 15]

    # 1. Load data
    X, y, iris = load_and_prepare_data()

    # 2. Evaluasi berbagai nilai K
    scratch_scores, sklearn_scores = evaluate_k_values(X, y, K_VALUES)

    # 3. Temukan best K
    best_k = K_VALUES[np.argmax([scratch_scores[k][0] for k in K_VALUES])]
    print(f"Best K (berdasarkan scratch CV): K = {best_k}")
    print(f"Akurasi rata-rata             : {scratch_scores[best_k][0]:.4f}\n")

    # 4. Full evaluation
    cm_scratch, cm_sklearn, target_names = full_evaluation(X, y, best_k)

    # 5. Visualisasi
    plot_results(K_VALUES, scratch_scores, sklearn_scores, cm_scratch, cm_sklearn, target_names)

    print("\n" + "=" * 60)
    print("RINGKASAN")
    print("=" * 60)
    print(f"• Dataset      : Iris (150 sampel, 4 fitur, 3 kelas)")
    print(f"• Preprocessing: StandardScaler")
    print(f"• Cross Val    : 5-Fold")
    print(f"• K terbaik    : {best_k}")
    best_scratch = scratch_scores[best_k][0]
    best_sklearn  = sklearn_scores[best_k][0]
    print(f"• Akurasi Scratch  (K={best_k}): {best_scratch:.4f}")
    print(f"• Akurasi Sklearn  (K={best_k}): {best_sklearn:.4f}")
    print(f"• Selisih          : {abs(best_scratch - best_sklearn):.6f}")
    print("=" * 60)


if __name__ == "__main__":
    main()