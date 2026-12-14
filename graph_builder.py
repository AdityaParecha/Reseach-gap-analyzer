import sqlite3
import networkx as nx
from pyvis.network import Network
from sklearn.feature_extraction.text import TfidfVectorizer

class KnowledgeGraphBuilder:
    def __init__(self, db_path="arxiv_papers.db"):
        self.db_path = db_path

    def extract_top_keywords(self, texts, top_n=3):
        """Extracts the core concepts from abstracts to use as connecting nodes."""
        try:
            vectorizer = TfidfVectorizer(stop_words='english', max_features=20, ngram_range=(1, 2))
            X = vectorizer.fit_transform(texts)
            scores = zip(vectorizer.get_feature_names_out(), X.sum(axis=0).tolist()[0])
            sorted_scores = sorted(scores, key=lambda x: x[1], reverse=True)
            return [word[0] for word in sorted_scores[:top_n]]
        except:
            return []

    def build_concept_graph(self, papers, output_file="static/graph.html"):
        """Builds an interactive Knowledge Graph from a list of paper dictionaries."""
        if not papers:
            return None

        # Initialize NetworkX Graph
        G = nx.Graph()

        # We will collect abstracts to find shared concepts
        abstracts = []
        for p in papers:
            abstracts.append(p['abstract'])
            
            # Add the Paper Node (Blue)
            G.add_node(p['id'], label=p['id'], title=p['title'], color="#3b82f6", shape="dot", size=25)

        # Extract shared concepts across these specific papers
        shared_concepts = self.extract_top_keywords(abstracts, top_n=5)

        # Add Concept Nodes (Emerald Green)
        for concept in shared_concepts:
            G.add_node(concept, label=concept, title="Emerging Concept", color="#10b981", shape="triangle", size=30)

        # Connect Papers to Concepts if the concept is in their abstract
        for p in papers:
            abstract_lower = p['abstract'].lower()
            for concept in shared_concepts:
                if concept in abstract_lower:
                    G.add_edge(p['id'], concept, color="#94a3b8")

        # Generate the Interactive HTML using PyVis
        # Using a CDN for the library so it loads perfectly in your FastAPI app
        net = Network(height="500px", width="100%", bgcolor="#0f172a", font_color="white", cdn_resources='remote')
        net.from_nx(G)
        
        # Add physics to make it bouncy and interactive
        net.repulsion(node_distance=150, spring_length=200)
        net.write_html(output_file)
        
        return output_file