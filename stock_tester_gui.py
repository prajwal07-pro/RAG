import faiss
import numpy as np
import nltk
from sentence_transformers import SentenceTransformer
from nltk.corpus import wordnet, stopwords
from nltk.tokenize import word_tokenize

# --- 1. Load the Actual Database ---
# Replace 'all-MiniLM-L6-v2' with whatever model you used to create the index
model = SentenceTransformer('all-MiniLM-L6-v2')
index = faiss.read_index("stock_vectors.index")

# Mapping: FAISS returns an integer ID. We need to know what that ID represents.
# If you have a metadata file, load it here.
id_to_stock = {0: "Tesla Q3 Earnings", 1: "Apple Stock Price", 2: "NVIDIA Revenue"} 

# --- 2. The NLTK Adversarial Agent ---
class VectorAccuracyAgent:
    def __init__(self, faiss_index, embedding_model, mapping):
        self.index = faiss_index
        self.model = embedding_model
        self.mapping = mapping
        self.stop_words = set(stopwords.words('english'))

    def get_variation(self, text, mode):
        words = word_tokenize(text)
        if mode == "synonym":
            new_words = []
            for word, tag in nltk.pos_tag(words):
                syns = wordnet.synsets(word)
                if syns and (tag.startswith('N') or tag.startswith('J')):
                    new_words.append(syns[0].lemmas()[0].name().replace('_', ' '))
                else:
                    new_words.append(word)
            return " ".join(new_words)
        return text

    def test_query(self, query, expected_id):
        # 1. Vectorize the "tricked" query
        query_vector = self.model.encode([query]).astype('float32')
        
        # 2. Search the .index file (top 3 results)
        distances, indices = self.index.search(query_vector, k=3)
        
        # 3. Check if expected ID is in the results
        top_hit_id = indices[0][0]
        passed = (top_hit_id == expected_id)
        
        return {
            "query": query,
            "top_hit": self.mapping.get(top_hit_id, "Unknown"),
            "confidence": float(distances[0][0]),
            "passed": passed
        }

# --- 3. Running the Accuracy Check ---
agent = VectorAccuracyAgent(index, model, id_to_stock)

# Ground Truth: { "Query that should work": "ID in your index" }
test_suite = [
    ("How much did Tesla make in Q3?", 0),
    ("Apple share value today", 1)
]

print(f"{'TEST TYPE':<20} | {'QUERY':<40} | {'RESULT'}")
print("-" * 80)

for original_query, target_id in test_suite:
    # Test Baseline
    res = agent.test_query(original_query, target_id)
    print(f"{'Baseline':<20} | {res['query'][:40]:<40} | {'✅' if res['passed'] else '❌'}")
    
    # Test Tricked (Synonym)
    tricked = agent.get_variation(original_query, "synonym")
    res = agent.test_query(tricked, target_id)
    print(f"{'Synonym Swap':<20} | {res['query'][:40]:<40} | {'✅' if res['passed'] else '❌'}")