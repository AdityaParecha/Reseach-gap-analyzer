import sqlite3
import json
import os
from typing import List, Dict

# Map arXiv subcategories to consolidated domains
CATEGORY_MAP = {
    'cs': 'Computer Science',
    'math': 'Mathematics',
    'physics': 'Physics',
    'astro-ph': 'Astrophysics',
    'cond-mat': 'Condensed Matter',
    'q-bio': 'Quantitative Biology',
    'q-fin': 'Quantitative Finance',
    'stat': 'Statistics',
    'econ': 'Economics',
    'eess': 'Electrical Engineering and Systems Science'
}

def consolidate_category(arxiv_category_string: str) -> str:
    # arXiv categories are space separated (e.g., "cs.LG stat.ML")
    primary = arxiv_category_string.split(' ')[0]
    prefix = primary.split('.')[0]
    return CATEGORY_MAP.get(prefix, 'Other')

def init_db(db_path="arxiv_papers.db"):
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    
    # Standard table for metadata
    c.execute('''
        CREATE TABLE IF NOT EXISTS papers (
            id TEXT PRIMARY KEY,
            title TEXT,
            abstract TEXT,
            domain TEXT,
            year INTEGER
        )
    ''')
    
    # FTS5 Virtual Table for ultra-fast full-text search across 3M papers
    c.execute('''
        CREATE VIRTUAL TABLE IF NOT EXISTS papers_fts USING fts5(
            title, abstract, domain, 
            content=papers, content_rowid=rowid
        )
    ''')
    
    # Triggers to keep FTS table synced with main table
    c.execute('''
        CREATE TRIGGER IF NOT EXISTS papers_ai AFTER INSERT ON papers BEGIN
            INSERT INTO papers_fts(rowid, title, abstract, domain) 
            VALUES (new.rowid, new.title, new.abstract, new.domain);
        END;
    ''')
    
    conn.commit()
    return conn

def ingest_data(json_file_path: str, db_path="arxiv_papers.db"):
    conn = init_db(db_path)
    c = conn.cursor()
    
    batch_size = 10000
    batch = []
    
    print("Starting ingestion...")
    with open(json_file_path, 'r') as f:
        for line in f:
            paper = json.loads(line)
            domain = consolidate_category(paper['categories'])
            
            # Extract year from versions or fallback to 0
            year = 0
            try:
                year = int(paper['versions'][0]['created'].split(' ')[3])
            except:
                pass

            batch.append((
                paper['id'], 
                paper['title'].replace('\n', ' '), 
                paper['abstract'].replace('\n', ' '), 
                domain, 
                year
            ))
            
            if len(batch) >= batch_size:
                c.executemany('INSERT OR IGNORE INTO papers VALUES (?, ?, ?, ?, ?)', batch)
                conn.commit()
                batch = []
                print(f"Inserted batch of {batch_size}")
                
    if batch:
        c.executemany('INSERT OR IGNORE INTO papers VALUES (?, ?, ?, ?, ?)', batch)
        conn.commit()
    print("Ingestion complete!")

if __name__ == "__main__":
    # Point this to your downloaded arxiv dataset
    ingest_data(r"C:\coding\IR\ARXIV\arxiv-metadata-oai-snapshot.json")
    pass