import os
import warnings

# Temporarily bypass SSL verification for HuggingFace downloads
os.environ['CURL_CA_BUNDLE'] = ''
os.environ['REQUESTS_CA_BUNDLE'] = ''
warnings.filterwarnings('ignore', message='Unverified HTTPS request')


import sqlite3
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from datetime import datetime

class SemanticGapAnalyzer:
    def __init__(self, db_path="arxiv_papers.db", faiss_path="arxiv.faiss"):
        self.db_path = db_path
        self.current_year = datetime.now().year
        
        # Load the lightweight model into laptop RAM
        print("Loading local semantic model...")
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Load the vector index you generated on the DGX
        print("Loading FAISS vector index...")
        self.index = faiss.read_index(faiss_path)

    def get_connection(self):
        return sqlite3.connect(self.db_path)

    def get_semantic_rowids(self, query: str, top_k: int = 2000):
        """Converts user query to a vector and finds the closest matching paper IDs."""
        query_vector = self.model.encode([query], normalize_embeddings=True)
        distances, indices = self.index.search(np.array(query_vector, dtype=np.float32), top_k)
        # Return the actual SQLite rowids, filtering out any -1 errors
        return [int(idx) for idx in indices[0] if idx != -1]

    def get_topic_overview(self, topic: str, domain: str, limit: int = 5):
        rowids = self.get_semantic_rowids(topic, top_k=limit*2)
        if not rowids: return {"total_papers_found": 0, "top_papers": []}
        
        conn = self.get_connection()
        c = conn.cursor()
        domain_query = "" if domain == "All" else f" AND domain = '{domain}'"
        
        # Fetch the exact rows retrieved by FAISS
        format_strings = ','.join(['?'] * len(rowids))
        c.execute(f"""
            SELECT id, title, abstract, year 
            FROM papers 
            WHERE rowid IN ({format_strings}) {domain_query}
            LIMIT ?
        """, tuple(rowids) + (limit,))
        
        papers = [{"id": row[0], "title": row[1], "abstract": row[2], "year": row[3]} for row in c.fetchall()]
        return {"total_papers_found": len(papers), "top_papers": papers}

    def search_gap_evidence(self, rowids: list, gap_keywords: str, domain: str, limit: int = 5):
        """Takes the semantically relevant papers and searches them for specific gap language."""
        if not rowids: return []
        conn = self.get_connection()
        c = conn.cursor()
        
        # Fixed the domain alias to p.domain
        domain_query = "" if domain == "All" else f" AND p.domain = '{domain}'"
        format_strings = ','.join(['?'] * len(rowids))
        
        # Added the ORDER BY p.year DESC to prioritize the newest papers
        c.execute(f"""
            SELECT p.id, p.title, p.abstract 
            FROM papers p
            JOIN papers_fts f ON p.rowid = f.rowid
            WHERE p.rowid IN ({format_strings}) 
            AND papers_fts MATCH ? {domain_query}
            ORDER BY p.year DESC, rank
            LIMIT ?
        """, tuple(rowids) + (gap_keywords, limit))
        
        return [{"id": row[0], "title": row[1], "abstract": row[2]} for row in c.fetchall()]

    def get_trend_data(self, rowids: list, domain: str):
        if not rowids: return {"labels": [], "data": []}
        conn = self.get_connection()
        c = conn.cursor()
        domain_query = "" if domain == "All" else f" AND domain = '{domain}'"
        format_strings = ','.join(['?'] * len(rowids))
        
        c.execute(f"""
            SELECT year, COUNT(id) FROM papers 
            WHERE rowid IN ({format_strings}) {domain_query}
            GROUP BY year
        """, tuple(rowids))
        
        trends = {year: 0 for year in range(self.current_year - 5, self.current_year + 1)}
        for row in c.fetchall():
            if row[0] in trends: trends[row[0]] = row[1]
        return {"labels": list(trends.keys()), "data": list(trends.values())}

    def find_methodological_gaps(self, rowids: list, domain: str):
        query = '"future work" OR "missing" OR "limitation" OR "remains to be"'
        papers = self.search_gap_evidence(rowids, query, domain, limit=10)
        return {
            "gap_type": "Methodological",
            "description": "Missing approaches explicitly cited as future work in recent literature.",
            "evidence": f"Found {len(papers)} semantically related papers explicitly stating methodological limitations.",
            "related_papers": papers[:3],
            "trends": self.get_trend_data([p['id'] for p in papers], domain)
        }

    def find_contradictions(self, rowids: list, domain: str):
        query = '"conflict" OR "contradict" OR "unresolved" OR "debate"'
        papers = self.search_gap_evidence(rowids, query, domain, limit=10)
        return {
            "gap_type": "Contradictions / Unresolved",
            "description": "Areas with conflicting findings or open problems.",
            "evidence": f"Found {len(papers)} semantically related papers discussing ongoing debates.",
            "related_papers": papers[:3],
            "trends": self.get_trend_data([p['id'] for p in papers], domain)
        }
        
    def analyze_topics_tf_idf(self, rowids: list, domain: str):
        if not rowids: return None, None
        conn = self.get_connection()
        c = conn.cursor()
        recent_year = self.current_year - 2
        domain_query = "" if domain == "All" else f" AND domain = '{domain}'"
        
        format_strings = ','.join(['?'] * len(rowids))
        c.execute(f"""
            SELECT abstract, year FROM papers 
            WHERE rowid IN ({format_strings}) {domain_query}
        """, tuple(rowids))
        
        data = c.fetchall()
        recent_docs = [row[0] for row in data if row[1] >= recent_year]
        older_docs = [row[0] for row in data if row[1] < recent_year]

        academic_stopwords = list(TfidfVectorizer(stop_words='english').get_stop_words()) + [
            'paper', 'propose', 'proposed', 'results', 'show', 'based', 'using', 'method', 'model'
        ]

        vectorizer = TfidfVectorizer(stop_words=academic_stopwords, max_features=100, ngram_range=(2, 3))
        emerging_gaps, underexplored_gaps = None, None
        
        if recent_docs:
            try:
                X_recent = vectorizer.fit_transform(recent_docs)
                scores = zip(vectorizer.get_feature_names_out(), X_recent.sum(axis=0).tolist()[0])
                emerging_topic = sorted(scores, key=lambda x: x[1], reverse=True)[0][0]
                emerging_gaps = {
                    "gap_type": "Emerging Area",
                    "description": f"Rapid growth identified in subtopic: '{emerging_topic}'.",
                    "evidence": "Topic represents highest localized TF-IDF density in recent semantic cluster.",
                    "related_papers": self.search_gap_evidence(rowids, f'"{emerging_topic}"', domain, limit=3),
                    "trends": self.get_trend_data(rowids, domain)
                }
            except ValueError: pass

        return emerging_gaps, underexplored_gaps

    def get_all_gaps(self, topic: str, domain: str):
        # 1. Fetch the 2000 most relevant papers using Vector Math
        semantic_rowids = self.get_semantic_rowids(topic)
        
        # 2. Filter those specific papers for gaps
        methodological = self.find_methodological_gaps(semantic_rowids, domain)
        contradictions = self.find_contradictions(semantic_rowids, domain)
        emerging, underexplored = self.analyze_topics_tf_idf(semantic_rowids, domain)
        
        return [gap for gap in [underexplored, methodological, contradictions, emerging] if gap and gap.get('related_papers')]