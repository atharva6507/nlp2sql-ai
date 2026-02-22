import json
import sqlite3
import requests
import time
import pandas as pd
import os

# --- Configuration ---
OLLAMA_URL = "http://localhost:11434/api/generate"
# List of models you pulled earlier
MODELS = ["sqlcoder:7b", "llama3.1:8b", "deepseek-coder:6.7b", "phi3:mini", "codellama:7b"]
DEV_JSON_PATH = "spider_data/dev.json"
DATABASE_DIR = "spider_data/database"
OUTPUT_FILE = "master_research_results.csv"

def get_schema(db_id):
    """Extracts CREATE TABLE strings directly from the SQLite file."""
    db_path = os.path.join(DATABASE_DIR, db_id, f"{db_id}.sqlite")
    if not os.path.exists(db_path): return ""
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT sql FROM sqlite_master WHERE type='table';")
        schema = "\n".join([row[0] for row in cursor.fetchall() if row[0]])
        conn.close()
        return schema
    except Exception: return ""

def execute_and_compare(db_id, gold_sql, predicted_sql):
    """Runs both SQL queries and compares the actual data results."""
    db_path = os.path.join(DATABASE_DIR, db_id, f"{db_id}.sqlite")
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Execute Gold SQL
        cursor.execute(gold_sql)
        gold_results = cursor.fetchall()
        
        # Execute AI Predicted SQL
        cursor.execute(predicted_sql)
        predicted_results = cursor.fetchall()
        
        conn.close()
        return 1 if gold_results == predicted_results else 0, "Success"
    except Exception as e:
        return 0, str(e)

def ask_ollama(model, prompt):
    payload = {"model": model, "prompt": prompt, "stream": False, "options": {"temperature": 0}}
    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=60)
        return response.json().get('response', '').strip()
    except: return "ERROR: Connection Failed"

def run_full_research(limit=25): # Start with a small limit like 50 to test
    with open(DEV_JSON_PATH, 'r') as f:
        dev_data = json.load(f)

    all_results = []
    
    for model in MODELS:
        print(f"\n>>> STARTING EVALUATION FOR: {model}")
        for i, entry in enumerate(dev_data[:limit]):
            db_id = entry['db_id']
            question = entry['question']
            gold_sql = entry['query']
            schema = get_schema(db_id)
            
            prompt = f"### Schema:\n{schema}\n### Question: {question}\n### Response (SQL only):"
            
            # Measure Latency
            start_time = time.time()
            predicted_sql = ask_ollama(model, prompt)
            latency = time.time() - start_time
            
            # Measure Execution Accuracy
            is_correct, error_msg = execute_and_compare(db_id, gold_sql, predicted_sql)
            syntax_valid = 1 if "Syntax Error" not in error_msg else 0

            all_results.append({
                "Model": model,
                "DB": db_id,
                "Question": question,
                "Gold_SQL": gold_sql,
                "Predicted_SQL": predicted_sql,
                "Correct": is_correct,
                "Syntax_Valid": syntax_valid,
                "Latency": round(latency, 2),
                "Error": error_msg if is_correct == 0 else ""
            })
            print(f"  [{i+1}/{limit}] Score: {is_correct} | Time: {round(latency, 1)}s")

    # Save everything to one CSV
    pd.DataFrame(all_results).to_csv(OUTPUT_FILE, index=False)
    print(f"\nRESEARCH COMPLETE. File saved: {OUTPUT_FILE}")

if __name__ == "__main__":
    run_full_research(limit=25) # Recommended: test with 25 queries first