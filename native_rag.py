import os
import chromadb
from google import genai

# --- 1. Configuration ---
# Replace with your actual API key
os.environ["GOOGLE_API_KEY"] = "AIzaSyBugbI3XBIXuuLwHu9x_nKDG4WK8Z8Q1-E"
client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])

# --- 2. Expanded Custom Stock Knowledge ---
stock_reports = [
    {"text": "NVIDIA (NVDA) reported record Q3 revenue driven by massive data center demand for their new Blackwell AI chips.", "ticker": "NVDA", "category": "Earnings"},
    {"text": "Apple (AAPL) faced a slight dip in stock price after reports of delayed shipments for the iPhone 16 Pro models in Asian markets.", "ticker": "AAPL", "category": "Supply Chain"},
    {"text": "A major Wall Street analyst upgraded NVIDIA (NVDA) to a 'Strong Buy', citing a 3-year moat against competitors in the AI hardware space.", "ticker": "NVDA", "category": "Analyst Rating"},
    {"text": "Tesla (TSLA) announced plans to break ground on a new Gigafactory in India by Q2 of next year.", "ticker": "TSLA", "category": "Expansion"},
    {"text": "Microsoft (MSFT) saw a 12% stock surge after integrating its new 'Copilot+' features directly into enterprise Windows environments.", "ticker": "MSFT", "category": "Product Launch"},
    {"text": "Amazon (AMZN) beat quarterly earnings expectations primarily due to aggressive cost-cutting in their logistics division and strong AWS growth.", "ticker": "AMZN", "category": "Earnings"},
    {"text": "Tesla (TSLA) faced regulatory headwinds in Europe regarding the autopilot features of the Model Y.", "ticker": "TSLA", "category": "Regulation"},
    {"text": "Apple (AAPL) CEO Tim Cook teased a massive new investment in augmented reality hardware during a recent shareholder meeting.", "ticker": "AAPL", "category": "Leadership"}
]

# --- 3. Vector Database Setup ---
print("Initializing ChromaDB for Stocks...")
chroma_client = chromadb.Client()

try:
    chroma_client.delete_collection("stock_database")
except:
    pass
    
collection = chroma_client.create_collection(name="stock_database")

# --- 4. Generate Embeddings & Store Data ---
print(f"Embedding {len(stock_reports)} stock reports... please wait.\n")
for i, report in enumerate(stock_reports):
    response = client.models.embed_content(
        model="gemini-embedding-001", 
        contents=report["text"],
    )
    
    collection.add(
        ids=[f"doc_{i}"],
        embeddings=[response.embeddings[0].values],
        documents=[report["text"]],
        metadatas=[{"ticker": report["ticker"], "category": report["category"]}] 
    )

print("✅ Database ready!\n" + "="*40)

# --- 5. The Interactive RAG Chat Loop ---
while True:
    # 1. Get user input
    user_question = input("\nAsk a question about the market (or type 'quit' to exit):\n> ")
    
    # 2. Check for exit command
    if user_question.lower() in ['quit', 'exit', 'q']:
        print("Closing the terminal. Have a great day!")
        break

    # 3. Embed the user's question
    print("Searching database...")
    question_embedding_response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=user_question,
    )

    # 4. Search the database (pulling the top 3 most relevant facts)
    results = collection.query(
        query_embeddings=[question_embedding_response.embeddings[0].values],
        n_results=3 
    )

    retrieved_context = "\n".join(results['documents'][0])

    # 5. Ask the LLM to generate the answer
    print("Generating analysis...")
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

    # 6. Print the result and loop back!
    print(f"\n--- ANALYSIS ---")
    print(final_response.text)
    print("-" * 40)