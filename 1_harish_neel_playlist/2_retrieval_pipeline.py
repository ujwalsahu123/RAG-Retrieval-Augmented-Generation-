from langchain_chroma import Chroma  # import the vector store library
from langchain_openai import OpenAIEmbeddings # embedding for query embedding
from dotenv import load_dotenv 

load_dotenv()

persistent_directory = "db/chroma_db"




# Load embeddings and vector store (we need to use the same embedding model as we used for storing the chunks)
embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

# Making a vector store using existing vectordb
db = Chroma(
    persist_directory=persistent_directory, # path of vector db
    embedding_function=embedding_model, # same embedding model
    collection_metadata={"hnsw:space": "cosine"}  # similarity search for retrieval 
)


# Search for relevant documents----------------

# Query
query = "How much did Microsoft pay to acquire GitHub?"

# Make the Retriever Object.
retriever = db.as_retriever(search_kwargs={"k": 5})  # this will get the top 5 of the most similar chunks to the query.

# SYNTAX
# retriever = db.as_retriever(
#     search_type="similarity_score_threshold",   # 
#     search_kwargs={
#         "k": 5,
#         "score_threshold": 0.3  # Only return chunks with cosine similarity ≥ 0.3 . (threshold is important, since if there are only 3 relevent chunks to query , then in top 5 only top 3 are valid ... so in this case threshold is imp )
#       }
# )

# Retrieve the chunks using the Retriever object we made
relevant_docs = retriever.invoke(query)



print(f"User Query: {query}")
# Display results
print("--- Context ---")
for i, doc in enumerate(relevant_docs, 1):
    print(f"Document {i}:\n{doc.page_content}\n")






# --------------------  COSINE SIMILARIY -----------------------

# 1. WHAT IS COSINE SIMILARITY?
# --------------------------------
# Cosine similarity measures how similar two vectors are
# based on the ANGLE between them (not their magnitude).

# → Used to compare:
#     query_embedding  vs  chunk_embedding


# 2. FORMULA
# -------------
# cos_sim(A, B) = (A · B) / (||A|| * ||B||)

# Where:
#     A · B      = dot product of vectors
#     ||A||      = magnitude (length) of vector A
#     ||B||      = magnitude (length) of vector B


# 3. TERMS EXPLAINED
# ---------------------
# Dot Product:
#     A · B = (a1*b1 + a2*b2 + a3*b3 + ...)

# Magnitude:
#     ||A|| = sqrt(a1² + a2² + a3² + ...)

# Final Value Range:
#     cos_sim ∈ [-1, 1]

#     +1 → exactly same direction (very similar)
#      0 → perpendicular (unrelated)
#     -1 → opposite direction


# 4. INTUITION
# ---------------
# We only care about "direction" (semantic meaning),
# NOT "size" of the vector.

# Example:
#     "cat" and "kitten" → similar direction → high similarity
#     "cat" and "car"    → different direction → low similarity


# KEY INSIGHT (Cosine Similarity in Modern Systems):


# In modern embedding models: vectors are NORMALIZED, Thus Magnitude becomes 1

# Meaning:
#     ||A|| = 1  and  ||B|| = 1

# So formula simplifies:

#     cos_sim(A, B) = A · B   # dot product of the two vectors.

# one vector will be the query embedding vector and the other will be the chunk embedding vector. 
# and this will be done for all the chunks in the vector store and then the top k chunks with the highest cosine similarity will be returned as the relevant documents.