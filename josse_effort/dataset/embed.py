"""Embed issue texts with sentence-transformers/all-MiniLM-L6-v2.

Writes data/embeddings.npy (float32, 384 dimensions, L2-normalised).
"""
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
OUT = "data/embeddings.npy"


def main():
    df = pd.read_parquet("data/working_set.parquet")
    print(f"Encoding {len(df):,} texts with {MODEL}")

    m = SentenceTransformer(MODEL, device="cpu")
    m.max_seq_length = 256

    emb = m.encode(df.corpus.tolist(), batch_size=64, convert_to_numpy=True,
                   normalize_embeddings=True, show_progress_bar=False)
    emb = emb.astype(np.float32)
    np.save(OUT, emb)
    print(f"Wrote {OUT}: shape={emb.shape} dtype={emb.dtype}")
    print(f"  mean norm = {np.linalg.norm(emb, axis=1).mean():.4f} (expected 1.0)")


if __name__ == "__main__":
    main()
