"""SPEC 00 Bước 1 — embedding cho retrieval.

Model: sentence-transformers/all-MiniLM-L6-v2 (384 chiều, chuẩn hoá L2).
⚠ model này CHƯA được chốt trong model/MODEL.md §2 — xem báo cáo Bước 1.

Xuất: data/embeddings.npy (float32, đã chuẩn hoá L2)
"""
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
OUT = "data/embeddings.npy"


def main():
    df = pd.read_parquet("data/working_set.parquet")
    print(f"Encode {len(df):,} corpus bang {MODEL}")

    m = SentenceTransformer(MODEL, device="cpu")
    m.max_seq_length = 256

    emb = m.encode(df.corpus.tolist(), batch_size=64, convert_to_numpy=True,
                   normalize_embeddings=True, show_progress_bar=False)
    emb = emb.astype(np.float32)
    np.save(OUT, emb)
    print(f"Da ghi {OUT}: shape={emb.shape} dtype={emb.dtype}")
    print(f"  norm trung binh = {np.linalg.norm(emb, axis=1).mean():.4f} (ky vong 1.0)")


if __name__ == "__main__":
    main()
