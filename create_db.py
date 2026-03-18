import os
import json
import faiss
import numpy as np
from google import genai

# --- 1. Configuration ---
# Replace with your actual API key
os.environ["GOOGLE_API_KEY"] = "AIzaSyBugbI3XBIXuuLwHu9x_nKDG4WK8Z8Q1-E"
client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])

# --- 2. Custom Stock Knowledge ---
stock_reports = [
    {"text": "NVIDIA (NVDA) reported record Q3 revenue driven by massive data center demand for their new Blackwell AI chips.", "ticker": "NVDA", "category": "Earnings"},
    {"text": "Apple (AAPL) faced a slight dip in stock price after reports of delayed shipments for the iPhone 16 Pro models in Asian markets.", "ticker": "AAPL", "category": "Supply Chain"},
    {"text": "A major Wall Street analyst upgraded NVIDIA (NVDA) to a 'Strong Buy', citing a 3-year moat against competitors in the AI hardware space.", "ticker": "NVDA", "category": "Analyst Rating"},
    {"text": "Tesla (TSLA) announced plans to break ground on a new Gigafactory in India by Q2 of next year.", "ticker": "TSLA", "category": "Expansion"},
    {"text": "Microsoft (MSFT) saw a 12% stock surge after integrating its new 'Copilot+' features directly into enterprise Windows environments.", "ticker": "MSFT", "category": "Product Launch"},
    {"text": "Amazon (AMZN) beat quarterly earnings expectations primarily due to aggressive cost-cutting in their logistics division and strong AWS growth.", "ticker": "AMZN", "category": "Earnings"}
]

# --- 3. Generate Embeddings ---
print(f"Embedding {len(stock_reports)} stock reports... please wait.")
embeddings_list = []

for report in stock_reports:
    response = client.models.embed_content(
        model="gemini-embedding-001", 
        contents=report["text"],
    )
    embeddings_list.append(response.embeddings[0].values)

# FAISS requires the embeddings to be in a specific format: a numpy array of 'float32'
embedding_matrix = np.array(embeddings_list).astype('float32')

# --- 4. Build and Save the FAISS Index ---
print("Building FAISS index...")
# Get the dimension size (usually 768 for Gemini)
dimension = embedding_matrix.shape[1] 

# Create an L2 distance index (standard Euclidean distance)
index = faiss.IndexFlatL2(dimension)
index.add(embedding_matrix) # Add the vectors

# Save the math index to disk
faiss.write_index(index, "stock_vectors.index")

# --- 5. Save the Raw Text Data ---
# We must save the text so we know what document corresponds to vector #0, #1, etc.
with open("stock_metadata.json", "w") as f:
    json.dump(stock_reports, f)

print("✅ Database successfully created! Saved 'stock_vectors.index' and 'stock_metadata.json'.")