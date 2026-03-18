import nltk
from nltk.corpus import wordnet, stopwords
from nltk.tokenize import word_tokenize
import random

# Download required NLTK data (run once)
nltk.download('punkt')
nltk.download('wordnet')
nltk.download('punkt_tab')  # <--- Add this new line here
nltk.download('stopwords')
nltk.download('averaged_perceptron_tagger')
nltk.download('averaged_perceptron_tagger_eng') # <--- Add this new line here


class IndexTestingAgent:
    def __init__(self, db_query_function):
        """
        Initializes the agent.
        :param db_query_function: A callback function that takes a query string 
                                  and returns the top matches from your index.
        """
        self.db_query_function = db_query_function
        self.stop_words = set(stopwords.words('english'))

    def trick_synonym_swap(self, text):
        """Replaces nouns and adjectives with synonyms to test semantic search."""
        words = word_tokenize(text)
        tagged_words = nltk.pos_tag(words)
        new_words = []
        
        for word, tag in tagged_words:
            # Target Nouns (NN) and Adjectives (JJ)
            if tag.startswith('NN') or tag.startswith('JJ'):
                synonyms = wordnet.synsets(word)
                if synonyms:
                    # Pick the first lemma of the first synonym
                    lemmas = synonyms[0].lemmas()
                    if lemmas:
                        synonym = lemmas[0].name().replace('_', ' ')
                        new_words.append(synonym)
                        continue
            new_words.append(word)
        return " ".join(new_words)

    def trick_stopword_flood(self, text):
        """Injects random stopwords to simulate a highly conversational, noisy query."""
        words = word_tokenize(text)
        noise = random.sample(list(self.stop_words), min(5, len(self.stop_words)))
        # Mix the original words with noise
        flooded = words + noise
        random.shuffle(flooded)
        return " ".join(flooded)

    def trick_keyword_drop(self, text):
        """Removes random non-stopwords to test fragmented queries."""
        words = word_tokenize(text)
        keywords = [w for w in words if w.lower() not in self.stop_words]
        
        if not keywords: return text
        
        # Drop a random keyword
        drop_word = random.choice(keywords)
        return " ".join([w for w in words if w != drop_word])

    def run_test_loop(self, test_cases):
        """
        Executes the loop-based testing.
        :param test_cases: A list of dicts [{'query': '...', 'expected_id': '...'}]
        """
        results_log = []

        for case in test_cases:
            seed_query = case['query']
            expected_doc_id = case['expected_id']
            
            print(f"\n--- Testing Seed: '{seed_query}' ---")
            
            # Generate the tricked variations
            variations = {
                "Baseline": seed_query,
                "Synonym Swapped": self.trick_synonym_swap(seed_query),
                "Stopword Flooded": self.trick_stopword_flood(seed_query),
                "Keyword Dropped": self.trick_keyword_drop(seed_query)
            }

            for trick_name, tricked_query in variations.items():
                print(f"  [{trick_name}] -> {tricked_query}")
                
                # Ping your actual database here
                retrieved_docs = self.db_query_function(tricked_query)
                
                # Evaluate: Did the top results contain our expected document?
                passed = expected_doc_id in retrieved_docs
                
                results_log.append({
                    "seed": seed_query,
                    "trick_type": trick_name,
                    "query_used": tricked_query,
                    "passed": passed
                })
                
                status = "✅ PASS" if passed else "❌ FAIL"
                print(f"      Result: {status}")

        return results_log

# ==========================================
# Example Usage
# ==========================================

# 1. Mock Database Query Function
# Replace this with your actual connection (Pinecone, ChromaDB, Elasticsearch, etc.)
def mock_index_query(query_string):
    # Simulating a fragile keyword search that fails on synonyms
    if "financial report" in query_string.lower():
        return ["doc_123"]
    return ["doc_999", "doc_000"]

# 2. Define your ground truth test cases
test_suite = [
    {"query": "Where is the 2023 financial report?", "expected_id": "doc_123"}
]

# 3. Initialize and run the agent
agent = IndexTestingAgent(db_query_function=mock_index_query)
logs = agent.run_test_loop(test_suite)