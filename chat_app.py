import os
import json
import faiss
import numpy as np
from google import genai

# --- 1. Configuration ---
# Replace with your actual API key
os.environ["GOOGLE_API_KEY"] = "AIzaSyBugbI3XBIXuuLwHu9x_nKDG4WK8Z8Q1-E"
client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])

# --- 2. Load Database and Text ---
print("Loading FAISS database and metadata...")
# Load the math vectors
try:
    index = faiss.read_index("stock_vectors.index")
    # Load the text dictionaries
    with open("stock_metadata.json", "r") as f:
        stock_reports = json.load(f)
    print(f"✅ Successfully loaded {index.ntotal} documents.")
    print("="*40)
except FileNotFoundError:
    print("Error: Database files not found. Please run create_db.py first!")
    exit()

# --- 3. The Interactive Chat Loop ---
while True:
    user_question = input("\nAsk a question about the market (or type 'quit' to exit):\n> ")
    
    if user_question.lower() in ['quit', 'exit', 'q']:
        print("Closing the terminal. Have a great day!")
        break

    # Embed the user's question
    question_response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=user_question,
    )
    
    # Format the query embedding exactly how FAISS expects it
    query_vector = np.array([question_response.embeddings[0].values]).astype('float32')

    # Search FAISS (k=3 means fetch the top 3 closest vectors)
    distances, indices = index.search(query_vector, k=3)

    # Reconstruct the context using the matching indices from the JSON file
    retrieved_texts = []
    for idx in indices[0]:
        if idx != -1: # FAISS returns -1 if it can't find enough documents
            retrieved_texts.append(stock_reports[idx]["text"])
            
    retrieved_context = "\n".join(retrieved_texts)

    # Generate the answer
    prompt = f"""
    You are a professional financial analyst AI. Answer the user's question based strictly on the provided stock reports. 
    If the answer cannot be found in the context, say "I do not have enough data to answer that based on my current reports."

    <context>
    {retrieved_context}
    </context>

    Question: {user_question}
    """

    final_response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=prompt
    )

    print(f"\n--- ANALYSIS ---")
    print(final_response.text)
    print("-" * 40)