"""
====================================
Pakai dataset "Animals-10" dari Kaggle (sudah didownload manual).
Script ini otomatis:
  1. Ekstrak ZIP
  2. Pilih 5 kelas terbaik
  3. Ambil 100 gambar per kelas
  4. Split 80 train / 20 test
  5. Resize semua ke 128x128

CARA PAKAI:
  1. Download dari: https://www.kaggle.com/datasets/alessiocorrado99/animals10
  2. Taruh file ZIP di folder yang sama dengan script ini
  3. Jalankan: python download_dataset.py
"""

import os
import shutil
import zipfile
import random
from pathlib import Path
from PIL import Image

# ─────────────────────────────────────────────
# KONFIGURASI
# ─────────────────────────────────────────────

ZIP_NAME        = "archive.zip"       # nama file ZIP dari Kaggle
BASE_DIR        = "./dataset"
EXTRACT_DIR     = "./dataset/raw_kaggle"
IMAGES_PER_CLASS = 100
TRAIN_COUNT      = 80
TEST_COUNT       = 20
IMG_SIZE         = (128, 128)
SEED             = 42

# 5 kelas yang dipilih dari Animals-10
SELECTED_CLASSES = {
    "cat"      : ["gatto"],
    "dog"      : ["cane"],
    "elephant" : ["elefante"],
    "horse"    : ["cavallo"],
    "chicken"  : ["gallina"],
}

random.seed(SEED)


# ─────────────────────────────────────────────
# FUNGSI
# ─────────────────────────────────────────────

def find_zip():
    """Cari file ZIP di folder saat ini."""
    # Cek nama langsung
    if os.path.exists(ZIP_NAME):
        return ZIP_NAME
    # Cari file zip apapun
    zips = list(Path(".").glob("*.zip"))
    if zips:
        print(f"  Ditemukan ZIP: {zips[0]}")
        return str(zips[0])
    return None


def extract_zip(zip_path, extract_dir):
    """Ekstrak ZIP ke folder."""
    print(f" Mengekstrak {zip_path}...")
    os.makedirs(extract_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path, 'r') as z:
        z.extractall(extract_dir)
    print(f"   Ekstrak selesai → {extract_dir}\n")


def find_class_folders(extract_dir, class_map):
    """
    Cari folder untuk tiap kelas.
    Animals-10 pakai nama Italia, jadi kita mapping ke nama Inggris.
    """
    found = {}
    all_dirs = [d for d in Path(extract_dir).rglob("*") if d.is_dir()]

    for eng_name, italian_names in class_map.items():
        for d in all_dirs:
            if d.name.lower() in [n.lower() for n in italian_names]:
                found[eng_name] = d
                print(f"   Ditemukan: '{eng_name}' → {d}")
                break
        if eng_name not in found:
            print(f"   Tidak ditemukan: '{eng_name}' (dicari: {italian_names})")

    return found


def process_class(eng_name, source_dir, train_dir, test_dir):
    """Ambil 100 gambar, resize, split ke train/test."""
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir,  exist_ok=True)

    # Kumpulkan semua file gambar
    exts = ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]
    all_files = []
    for ext in exts:
        all_files.extend(list(Path(source_dir).glob(ext)))

    if len(all_files) < IMAGES_PER_CLASS:
        print(f"  {eng_name}: hanya ada {len(all_files)} gambar (butuh {IMAGES_PER_CLASS})")
        selected = all_files
    else:
        selected = random.sample(all_files, IMAGES_PER_CLASS)

    # Proses dan simpan
    train_saved = test_saved = 0
    for i, fpath in enumerate(selected):
        try:
            img = Image.open(fpath).convert("RGB")
            img = img.resize(IMG_SIZE, Image.LANCZOS)

            if i < TRAIN_COUNT:
                save_path = os.path.join(train_dir, f"{eng_name}_{i+1:03d}.jpg")
                img.save(save_path, "JPEG", quality=90)
                train_saved += 1
            else:
                j = i - TRAIN_COUNT
                save_path = os.path.join(test_dir, f"{eng_name}_{j+1:03d}.jpg")
                img.save(save_path, "JPEG", quality=90)
                test_saved += 1
        except Exception as e:
            print(f"    Skip {fpath.name}: {e}")

    status = "" if train_saved >= TRAIN_COUNT else ""
    print(f"  {status} {eng_name:<12} → train: {train_saved} | test: {test_saved}")
    return train_saved, test_saved


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print("=" * 55)
    print("  PERSIAPAN DATASET — Animals-10 (Kaggle)")
    print("  5 Kelas × 100 Gambar")
    print("=" * 55 + "\n")

    # ── Cek ZIP ──
    zip_path = find_zip()
    if not zip_path:
        print("File ZIP tidak ditemukan!")
        print("\nCara download:")
        print("  1. Buka: https://www.kaggle.com/datasets/alessiocorrado99/animals10")
        print("  2. Klik tombol Download (kanan atas)")
        print("  3. Taruh file archive.zip di folder yang sama dengan script ini")
        print("  4. Jalankan lagi: python download_dataset.py")
        return

    # ── Ekstrak ──
    extract_zip(zip_path, EXTRACT_DIR)

    # ── Cari folder kelas ──
    print("Mencari folder kelas...")
    class_folders = find_class_folders(EXTRACT_DIR, SELECTED_CLASSES)
    print()

    if len(class_folders) < 3:
        print("Terlalu sedikit kelas ditemukan. Cek struktur folder hasil ekstrak:")
        for d in Path(EXTRACT_DIR).rglob("*"):
            if d.is_dir():
                print(f"   {d}")
        return

    # ── Proses tiap kelas ──
    print("─" * 55)
    print("Memproses gambar → train/ dan test/...")
    print("─" * 55)

    grand_train = grand_test = 0
    for eng_name, source_dir in class_folders.items():
        train_dir = os.path.join(BASE_DIR, "train", eng_name)
        test_dir  = os.path.join(BASE_DIR, "test",  eng_name)
        n_tr, n_te = process_class(eng_name, source_dir, train_dir, test_dir)
        grand_train += n_tr
        grand_test  += n_te

    # ── Summary ──
    print("\n" + "=" * 55)
    print("DATASET SIAP!")
    print(f"   Kelas       : {len(class_folders)}")
    print(f"   Total train : {grand_train} gambar")
    print(f"   Total test  : {grand_test} gambar")
    print(f"   Grand total : {grand_train + grand_test} gambar")
    print(f"\nLokasi: {os.path.abspath(BASE_DIR)}")
    print("\nSekarang jalankan:")
    print("   python tugas3_transfer_learning.py")


if __name__ == "__main__":
    main()