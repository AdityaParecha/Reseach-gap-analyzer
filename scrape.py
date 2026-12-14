import os
import time
import requests
import sqlite3
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta

# ---------------------------
# CONFIGURATION
# ---------------------------
DB_PATH = "arxiv_papers.db"
BASE_OAI_URL = "http://export.arxiv.org/oai2"

# Map arXiv subcategories to our consolidated domains
CATEGORY_MAP = {
    'cs': 'Computer Science', 'math': 'Mathematics', 'physics': 'Physics',
    'astro-ph': 'Astrophysics', 'cond-mat': 'Condensed Matter', 
    'q-bio': 'Quantitative Biology', 'q-fin': 'Quantitative Finance',
    'stat': 'Statistics', 'econ': 'Economics', 'eess': 'Electrical Engineering'
}

# XML Namespaces required for parsing OAI-PMH
NAMESPACES = {
    'oai': 'http://www.openarchives.org/OAI/2.0/',
    'arxiv': 'http://arxiv.org/OAI/arXiv/'
}

def consolidate_category(arxiv_category_string: str) -> str:
    if not arxiv_category_string:
        return 'Other'
    prefix = arxiv_category_string.split(' ')[0].split('.')[0]
    return CATEGORY_MAP.get(prefix, 'Other')


# ---------------------------
# DB STATE MANAGEMENT
# ---------------------------
def get_last_sync_date(conn):
    """Fetches the last sync date directly from a tracking table inside the DB."""
    c = conn.cursor()
    c.execute('CREATE TABLE IF NOT EXISTS sync_history (last_sync DATE)')
    c.execute('SELECT last_sync FROM sync_history ORDER BY rowid DESC LIMIT 1')
    row = c.fetchone()
    
    if row:
        return row[0]
    # Default to 7 days ago if this is the very first run
    return (datetime.now() - timedelta(days=7)).strftime("%Y-%m-%d")

def save_sync_date(conn, date_str):
    """Saves the new sync date into the DB."""
    c = conn.cursor()
    c.execute('INSERT INTO sync_history (last_sync) VALUES (?)', (date_str,))
    conn.commit()


# ---------------------------
# DATABASE UPDATER
# ---------------------------
def update_database(conn, papers_batch):
    """Inserts new papers into both the main table and the FTS5 search index."""
    if not papers_batch:
        return 0

    c = conn.cursor()
    inserted_count = 0

    for paper in papers_batch:
        # 1. Insert into main table (IGNORE if it already exists to prevent duplicates)
        c.execute('''
            INSERT OR IGNORE INTO papers (id, title, abstract, domain, year) 
            VALUES (?, ?, ?, ?, ?)
        ''', (paper['id'], paper['title'], paper['abstract'], paper['domain'], paper['year']))
        
        # 2. If a new row was actually inserted, add it to the search index
        if c.rowcount > 0:
            rowid = c.lastrowid
            c.execute('''
                INSERT INTO papers_fts (rowid, title, abstract, domain) 
                VALUES (?, ?, ?, ?)
            ''', (rowid, paper['title'], paper['abstract'], paper['domain']))
            inserted_count += 1

    conn.commit()
    return inserted_count


# ---------------------------
# VERIFICATION RECEIPT
# ---------------------------
def verify_insertions(conn, limit=3):
    """Fetches the most recently added rows to verify data quality."""
    print("\n🧐 VERIFICATION: Checking what was actually inserted...")
    c = conn.cursor()
    # Pull the highest rowids (the absolute newest entries)
    c.execute('''
        SELECT id, domain, title 
        FROM papers 
        ORDER BY rowid DESC LIMIT ?
    ''', (limit,))
    
    rows = c.fetchall()
    if not rows:
        print("⚠️ No new papers found in DB.")
        return
        
    for row in rows:
        print(f"[{row[1]}] {row[0]} | {row[2][:80]}...")


# ---------------------------
# OAI-PMH HARVESTER MAIN LOOP
# ---------------------------
def fetch_updates():
    # Open a single DB connection for the entire sync process
    conn = sqlite3.connect(DB_PATH)
    
    start_date = get_last_sync_date(conn)
    today = datetime.now().strftime("%Y-%m-%d")
    
    print(f"\n🚀 Starting Advanced Sync: {start_date} to {today}")
    
    # Initial API request parameters
    params = {
        'verb': 'ListRecords',
        'metadataPrefix': 'arXiv',
        'from': start_date
    }
    
    total_inserted = 0
    
    while True:
        print("Fetching batch from arXiv OAI-PMH...")
        response = requests.get(BASE_OAI_URL, params=params)
        
        # arXiv requires waiting if you hit rate limits (usually a 503 with a Retry-After header)
        if response.status_code == 503:
            wait_time = int(response.headers.get("Retry-After", 10))
            print(f"Rate limited by arXiv. Waiting {wait_time} seconds...")
            time.sleep(wait_time)
            continue
            
        if response.status_code != 200:
            print(f"❌ Failed to fetch data: HTTP {response.status_code}")
            break

        # Parse the XML Response
        root = ET.fromstring(response.content)
        error = root.find('oai:error', NAMESPACES)
        if error is not None:
            if error.attrib.get('code') == 'noRecordsMatch':
                print("No new records found for this date range.")
            else:
                print(f"❌ API Error: {error.text}")
            break

        # Extract Papers
        batch = []
        for record in root.findall('.//oai:record', NAMESPACES):
            header = record.find('oai:header', NAMESPACES)
            metadata = record.find('oai:metadata/arxiv:arXiv', NAMESPACES)
            
            # Skip deleted records or records missing metadata
            if header.attrib.get('status') == 'deleted' or metadata is None:
                continue

            paper_id = metadata.find('arxiv:id', NAMESPACES).text
            title = metadata.find('arxiv:title', NAMESPACES).text.replace('\n', ' ').strip()
            abstract = metadata.find('arxiv:abstract', NAMESPACES).text.replace('\n', ' ').strip()
            categories = metadata.find('arxiv:categories', NAMESPACES).text
            
            # Extract year from the first created date
            created_text = metadata.find('arxiv:created', NAMESPACES).text
            year = int(created_text.split('-')[0]) if created_text else datetime.now().year

            batch.append({
                "id": paper_id,
                "title": title,
                "abstract": abstract,
                "domain": consolidate_category(categories),
                "year": year
            })

        # Inject into Database
        inserted = update_database(conn, batch)
        total_inserted += inserted
        print(f"✅ Processed {len(batch)} records | Inserted {inserted} NEW papers into local DB.")

        # Check for Pagination (Resumption Token)
        resumption_token = root.find('.//oai:resumptionToken', NAMESPACES)
        if resumption_token is not None and resumption_token.text:
            token = resumption_token.text
            # If there is a token, the API requires us to drop all other params and only send the token
            params = {'verb': 'ListRecords', 'resumptionToken': token}
            
            # arXiv strictly requires a ~10 second delay between resumption requests
            print("Pagination token found. Waiting 10 seconds before next batch...")
            time.sleep(10)
        else:
            break # No more pages

    # 1. Update the tracking table so it knows where to start next time
    save_sync_date(conn, today)
    
    # 2. Print verification receipt
    verify_insertions(conn)
    
    # Close connection
    conn.close()
    
    print(f"\n🎯 SYNC COMPLETE! Total new papers added to search engine: {total_inserted}\n")

if __name__ == "__main__":
    fetch_updates()