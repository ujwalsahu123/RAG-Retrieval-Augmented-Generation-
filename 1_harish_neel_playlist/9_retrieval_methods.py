# Retrieval Methods after creating a Vector DB


from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
load_dotenv()




# Setup Chroma DB for making Vector Store object . and OpenAIEmbeddings for embedding the Query.
persistent_directory = "db/chroma_db"
embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

db = Chroma(
    persist_directory=persistent_directory,
    embedding_function=embedding_model,
    collection_metadata={"hnsw:space": "cosine"}
)


# Query to test
query = "How much did Microsoft pay to acquire GitHub?"
# query = "How do you plant tomatoes in a garden?"
print(f"Query: {query}\n")






# There are 3 Search Types of retrieval methods:
# 1) search_type = "similarity"                     # default
# 2) search_type = "similarity_score_threshold"     # threshold based
# 3) search_type = "mmr"                            # diversity based






# ──────────────────────────────────────────────────────────────────
# METHOD 1: Basic Similarity Search
# Returns the top k most similar documents
# ──────────────────────────────────────────────────────────────────

print("=== METHOD 1: Similarity Search (k=3) ===")

retriever = db.as_retriever(
    search_type="similarity",   # default method
    search_kwargs=
    {"k": 3}
    )

# we can also do like this, search_type will be similarity by default.
# retriever = db.as_retriever(search_kwargs={"k": 3})

docs = retriever.invoke(query)
print(f"Retrieved {len(docs)} documents:\n")

for i, doc in enumerate(docs, 1):
    print(f"Document {i}:")
    print(f"{doc.page_content}\n")

print("-" * 60)







# ──────────────────────────────────────────────────────────────────
# METHOD 2: Similarity with Score Threshold
# After Selecting Top K, it Only returns documents above a certain similarity score (aka threshold)
# ──────────────────────────────────────────────────────────────────

print("\n=== METHOD 2: Similarity with Score Threshold ===")
retriever = db.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={
        "k": 3,
        "score_threshold": 0.3  # Only return docs with similarity >= 0.3   
    }
)
# Recommended : 0.3


docs = retriever.invoke(query)
print(f"Retrieved {len(docs)} documents (threshold: 0.3):\n")

for i, doc in enumerate(docs, 1):
    print(f"Document {i}:")
    print(f"{doc.page_content}\n")

print("-" * 60)








# ──────────────────────────────────────────────────────────────────
# METHOD 3: Maximum Marginal Relevance (MMR)
# Balances relevance and diversity - avoids redundant results
# ──────────────────────────────────────────────────────────────────

# Problem: Multiple Chunks Can be similar to each other. in that case we get the same information multiple times.

# query : " What is Python "
# select top 3 chunks.
# Chunk 1: Python is a programming language.
# Chunk 2: Python is a General purpose programming language.
# Chunk 3: Python is a Multi-paradigm programming language that emphasizes code readability.

# thus We missed other important chunks like:
# Chunk: Python was created by Guido van Rossum and first released in 1991.

# so MMR solves this by selecting Diverse Chunks

# it works in 2 steps:
# 1) Fetch a larger pool of candidates (fetch_k) (these are the top K similar chunks)
# 2) Among those relevent chunks, it picks the most diverse ones (so it avoids redundancy) 
# it iteratively selects chunks that are both relevant and different from the already selected ones (λ controls the relevance-diversity trade-off)
# then it returns the final top K results that are both relevant and diverse.
# and So the top K chunks can be any chunk from the fetch_k pool (can be the 1st, 5th, and 8th chunk if k = 3)

print("\n=== METHOD 3: Maximum Marginal Relevance (MMR) ===")
retriever = db.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 3,           # Final number chunks to return
        "fetch_k": 10,    # Initial pool of Top K similar chunks to consider for MMR
        "lambda_mult": 0.5  # 0=max diversity, 1=max relevance
    }
)

# User MMR:
# 1) Your documents might have overlapping content
# 2) You want a "well-rounded" answer covering different aspects 
# 3) You're doing research and want diverse perspectives

# Dont use MMR:
# 1) You want the absolute most relevant results
# 2) your chunks are already quite diverse
# 3) speed is critical (MMR is slower)


docs = retriever.invoke(query)
print(f"Retrieved {len(docs)} documents (λ=0.5):\n")

for i, doc in enumerate(docs, 1):
    print(f"Document {i}:")
    print(f"{doc.page_content}\n")

print("=" * 60)
print("Done! Try different queries or parameters to see the differences.")



# =====================================
# filter chunks based on metadata
# =====================================

# Example multiple users in a single Vector Store then we can filter the chunks. 
# and the Similarity Search will only be performed on the filtered chunks.
# filter works with all the retrieval methods (similarity, mmr, threshold)

retriever = db.as_retriever(
    search_kwargs={
        "k": 3,
        "filter": {"user_id": "user_1"}   # ← FILTER HERE
    }
)





# --------------------summary --------------------
# retriever = db.as_retriever(
#     search_type="similarity",   # similarity(default) | similarity_score_threshold | mmr
#     search_kwargs={
#         "k": 3,                    # number of final results
#         "filter": {...},           # metadata filter
#         "score_threshold": 0.3     # threshold search
#         "fetch_k": 10,             # initial pool
#         "lambda_mult": 0.5,        # mmr diversity
#     }
# )





# Filtering
# -----------------------------------------------------------------------------

# what is better -> 
# 1) creating a separate vector db for each user and then accessing only that vector db as per the userid.
# 2) creating a universal vector db haivng chunks of all users and then using filter to retrieve the chunks of a particular user.
# and imp note - each users data should be isolated. So that for a particular users only his data should be retrieved.

# Two Approaches :

## 1. Separate Vector DB per User
## Pros :
# Strong isolation (no data leakage risk)
# Simple mental model
# Easy creation/deletion/etc (delete whole DB)
## Cons:
# Not Scalable since -> 
# More users = more DBs to manage
# Connection overhead > Each DB needs: connection, memory, handles (1000 DBs → 1000 connections → heavy)
# Index overhead (BIG ONE) > Each DB builds its own ANN index (HNSW etc.) 👉 You are duplicating index structures, not just data.
# Poor resource utilization > User A → 10 chunks → tiny DB , User B → 8 chunks → tiny DB 👉 Thousands of tiny inefficient DBs . Vector DBs are optimized for large datasets, not tiny ones.
# Management nightmare > backups, scaling, updates, monitoring
# even tho 1000 users having seperate vector db of 10 chunks each -> 10 mb . and a single vector db having 1000 users with 10 chunks each = 10 mb. space is same but the management and performance will be different.

## 2. Single Universal Vector DB with Metadata Filtering
## Pros:
# Scalable (millions of users)
# Efficient infra usage
# Easier management
# Industry standard
# it is Same Speed as approach_1. (Dont think that it goes through all chunks of multiple users in the vector db and then checks the metadata of each and then select the relevant chunks. No, it uses the metadata indexing directly . ex:- db[user_id] → O(1) time complexity to directly access the relevant chunks of that user. )
## Cons:
# Slightly more complex mental model (need to understand metadata filtering)
# Potential for misconfiguration (if filter is wrong, you might get wrong data)
# Data leakage risk if not properly filtered (but this is a risk in any shared system, just be careful with filters)

