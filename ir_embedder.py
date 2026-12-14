import sqlite3
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

def build_vector_db():
    print("Loading Transformer Model (all-MiniLM-L6-v2)...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    print("Connecting to SQLite at /workspace/arxiv_papers.db...")
    conn = sqlite3.connect("/tmp/arxiv_papers.db")
    c = conn.cursor()
    
    dimension = 384
    index = faiss.IndexIDMap(faiss.IndexFlatIP(dimension))
    
    # 1. Get the total count for the progress bar
    print("Calculating total papers...")
    c.execute("SELECT COUNT(*) FROM papers")
    total_papers = c.fetchone()[0]
    print(f"Found {total_papers} papers. Ready for blastoff!")
    
    c.execute("SELECT rowid, title, abstract FROM papers")
    
    # 2. Increased batch size for the H200 GPU
    batch_size = 50000
    texts_batch = []
    ids_batch = []
    
    # 3. Setup the live progress bar
    pbar = tqdm(total=total_papers, desc="Embedding Papers", unit="papers")
    
    while True:
        rows = c.fetchmany(batch_size)
        if not rows:
            break
            
        for row in rows:
            rowid, title, abstract = row
            texts_batch.append(f"{title}. {abstract}")
            ids_batch.append(rowid)
            
        embeddings = model.encode(texts_batch, normalize_embeddings=True, show_progress_bar=False)
        index.add_with_ids(np.array(embeddings, dtype=np.float32), np.array(ids_batch, dtype=np.int64))
        
        # Update progress bar by the exact number of rows processed in this batch
        pbar.update(len(rows))
        
        texts_batch = []
        ids_batch = []

    pbar.close()
    
    print(f"\nSuccess! Indexed {index.ntotal} vectors.")
    
    # 4. Save to the current working directory (e.g., /tmp/) to avoid read-only errors
    save_path = "/tmp/arxiv.faiss"
    faiss.write_index(index, save_path)
    print(f"Saved to {save_path}! Download this file to your laptop.")

if __name__ == "__main__":
    build_vector_db()
