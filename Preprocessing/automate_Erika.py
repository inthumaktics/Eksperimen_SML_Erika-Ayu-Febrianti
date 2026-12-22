"""
Automated preprocessing dataset transaksi nasabah.
Struktur folder:
EKSPERIMEN_SML_ERIKA-AYU-.../
├── Preprocessing/
│   ├── automate_Erika.py
│   ├── data_clustering_preprocessing.csv
│   └── Eksperimen_Erika_Ayu_Febrianti.ipynb
└── data_clustering_inverse.csv
"""

from pathlib import Path
import argparse
import pandas as pd
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DEFAULT_INPUT = PROJECT_DIR / "data_clustering_inverse.csv"
DEFAULT_OUTPUT = SCRIPT_DIR / "data_clustering_preprocessing.csv"

DROP_COLS = ["LoginAttempts", "CustomerAge_Category", "Location"]
CATEGORICAL_COLS = ["TransactionType", "Channel", "CustomerOccupation"]
NUMERIC_COLS = [
    "TransactionAmount",
    "CustomerAge",
    "TransactionDuration",
    "AccountBalance",
]
TARGET_COL = "Target"


def preprocess_data(input_path=DEFAULT_INPUT, output_path=DEFAULT_OUTPUT):
    """Preprocess dataset mentah dan simpan dataset siap digunakan."""
    input_file = Path(input_path).expanduser().resolve()
    output_file = Path(output_path).expanduser().resolve()

    if not input_file.is_file():
        raise FileNotFoundError(
            f"Dataset input tidak ditemukan: {input_file}\n"
            "Pastikan data_clustering_inverse.csv berada satu tingkat "
            "di atas folder Preprocessing."
        )

    df = pd.read_csv(input_file)
    required_cols = DROP_COLS + CATEGORICAL_COLS + NUMERIC_COLS + [TARGET_COL]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(
            "Kolom berikut tidak ditemukan pada dataset: " + ", ".join(missing_cols)
        )

    # 1. Hapus data duplikat dan baris yang memiliki missing value.
    df_clean = df.drop_duplicates().dropna().copy()

    # 2. Hapus kolom yang tidak digunakan sebagai fitur.
    df_clean = df_clean.drop(columns=DROP_COLS)

    # 3. One-hot encoding fitur kategorikal.
    df_encoded = pd.get_dummies(df_clean, columns=CATEGORICAL_COLS, dtype=int)

    # 4. Standarisasi fitur numerik, sama seperti notebook eksperimen.
    scaler = StandardScaler()
    df_processed = df_encoded.copy()
    df_processed[NUMERIC_COLS] = scaler.fit_transform(df_encoded[NUMERIC_COLS])
    df_processed = df_processed.reset_index(drop=True)

    # 5. Simpan hasil preprocessing di folder Preprocessing.
    output_file.parent.mkdir(parents=True, exist_ok=True)
    df_processed.to_csv(output_file, index=False)

    print("=" * 55)
    print("PREPROCESSING BERHASIL")
    print("=" * 55)
    print(f"Dataset mentah       : {input_file}")
    print(f"Ukuran data awal     : {df.shape}")
    print(f"Ukuran setelah proses: {df_processed.shape}")
    print(f"Jumlah missing value : {df_processed.isnull().sum().sum()}")
    print(f"Dataset tersimpan    : {output_file}")
    return df_processed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Automated preprocessing dataset transaksi nasabah")
    parser.add_argument("--input", default=str(DEFAULT_INPUT), help="Lokasi dataset mentah")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Lokasi dataset hasil preprocessing")
    args = parser.parse_args()
    preprocess_data(args.input, args.output)
