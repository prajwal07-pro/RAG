import os
import json
import faiss
import numpy as np
from google import genai

# --- 1. Configuration ---
# REPLACE THIS WITH YOUR ACTUAL API KEY
os.environ["GOOGLE_API_KEY"] = "AIzaSyBugbI3XBIXuuLwHu9x_nKDG4WK8Z8Q1-E"
client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])

# --- 2. Load Both Databases ---
print("Loading HR and TECH databases...")
try:
    index_hr = faiss.read_index("index_A_HR.index")
    with open("metadata_A_HR.json", "r") as f:
        meta_hr = json.load(f)
        
    index_tech = faiss.read_index("index_B_TECH.index")
    with open("metadata_B_TECH.json", "r") as f:
        meta_tech = json.load(f)
        
    print("✅ Databases loaded successfully.\n" + "="*40)
except FileNotFoundError:
    print("Error: Missing .index or .json files. Run your build script first!")
    exit()

# --- 3. The Interactive Chat Loop ---
while True:
    user_question = input("\nAsk an HR or Tech question (or 'quit'):\n> ")
    
    if user_question.lower() in ['quit', 'exit', 'q']:
        break

    # 1. Embed the user's question
    question_response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=user_question,
    )
    query_vector = np.array([question_response.embeddings[0].values]).astype('float32')

    # 2. Search BOTH indexes (k=2 to get top 2 results)
    dist_hr, idx_hr = index_hr.search(query_vector, k=2)
    dist_tech, idx_tech = index_tech.search(query_vector, k=2)

    # 3. Compare the best (lowest) L2 distance to find the most relevant database
    best_hr_score = dist_hr[0][0]
    best_tech_score = dist_tech[0][0]

    retrieved_texts = []
    
    if best_hr_score < best_tech_score:
        print("\n[System: Automatically routed to HR Knowledge Base]")
        for i in idx_hr[0]:
            if i != -1: retrieved_texts.append(meta_hr[i]["text"])
    else:
        print("\n[System: Automatically routed to TECH Knowledge Base]")
        for i in idx_tech[0]:
            if i != -1: retrieved_texts.append(meta_tech[i]["text"])

    retrieved_context = "\n".join(retrieved_texts)

    # 4. Generate the final answer
    prompt = f"""
    Answer the user's question based strictly on the provided context. 
    If the answer cannot be found in the context, say "I do not have enough data."

    <context>
    {retrieved_context}
    </context>

    Question: {user_question}
    """

    final_response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=prompt
    )

    print(f"\n--- ANSWER ---")
    print(final_response.text)
    print("-" * 40)