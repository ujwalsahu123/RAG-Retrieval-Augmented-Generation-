# So after Multiple Query Retrieval, we have multiple lists of retrieved chunks for each query variation, and there can be a lot of chunks across all those lists, and there can be duplicates also because some chunks might be relevant to multiple queries.
# So for duplicate chunks we can extract all the unique chunks only. so that all chunks are unique and no dublicate chunks in the list.
# but still there will be a lot of unique chunks and we dont want to send all those chunks to the LLM , and we cannot randomly send some chunks to llm, since there is are Multiple Ranked lists for top k chunks, and not a single ranked list, since all chunks were extracted from different query variations, so we dont know which chunks are more relevant and which chunks are less relevant, and if we randomly select some chunks then we might end up sending less relevant chunks to the LLM and miss out on the more relevant chunks,
# so to solve this we have RRF (Reciprocal Rank Fusion) method, which is a way to COMBINE MULTIPLE RANKED LISTS of chunks into a SINGLE RANKED LIST by giving each chunk a score based on its positions across all the lists.

# RRF (Reciprocal Rank Fusion) is a method that combines multiple ranked chunk lists by giving each chunk a score based on its positions across all lists.


# Formula : -----------
# RRF_score = sumation(1 / (k + rank_position)) 

# k -> constant (typically 60) to control the influence of rank position

# rank_position -> the position of the chunk in each retrieval list
# basically for each query we get top 5 chunks (doc2 , doc5, doc3, doc17, doc8) -> so doc2 is rank position will be 1, doc5 is rank position will be 2 ...  . then for other query we get (doc3, doc9, doc2, doc12, doc20) -> so doc3 is rank 1, ....
# for frist position 1/1 = 1, for second position 1/2 = 0.5, for third position 1/3 = 0.33, and so on.



# RRF Example: ( k = 0 for simplicity) : ------------

# 1) We have Multi Query Retrieval chunks
# 
# all_retrieval_results = [
#     [Doc2, Doc1, Doc6, Doc7, Doc3],  ← Query 1 results  
#     [Doc8, Doc2, Doc4, Doc1, Doc3] ← Query 2 results
# ]

# 2) Now we Give Scores to Each Document Chunk Based on its Positions in the Retrieved Lists
# 
# [
#     [Doc2 (1/1 = 1), Doc1 (1/2 = 0.5), Doc6 (1/3 = 0.33), Doc7 (1/4 = 0.25), Doc3 (1/5 = 0.2)],  ← Query 1 results
#     [Doc8 (1/1 = 1), Doc2 (1/2 = 0.5), Doc4 (1/3 = 0.33), Doc1 (1/4 = 0.25), Doc3 (1/5 = 0.2)] ← Query 2 results
# ]

# 3) Now Make A list of Unique Chunks and Add all the Scores 
# 
# Doc1 -> 0.5 (from query 1) + 0.25 (from query 2) = 0.75
# Doc2 -> 1 (from query 1) + 0.5 (from query 2) = 1.5
# Doc3 -> 0.2 (from query 1) + 0.2 (from query 2) = 0.4
# Doc4 -> 0.33 (from query 2) = 0.33
# Doc6 -> 0.33 (from query 1) = 0.33
# Doc7 -> 0.25 (from query 1) = 0.25
# Doc8 -> 1 (from query 2) = 1

# 4) Now we Sort the Unique Chunks Based on their RRF Scores 
# Doc2 -> 1.5
# Doc8 -> 1
# Doc1 -> 0.75
# Doc3 -> 0.4
# Doc4 -> 0.33
# Doc6 -> 0.33
# Doc7 -> 0.25

# 5) Now we Take Top N Chunks to Send to the LLM for Final Answer Generation
# K = 3
# Final Chunks to send to LLM -> [Doc2, Doc8, Doc1]




# --------------------
# Problem with k = 0 is that it gives too much weight to the top positions, so we use k = 60 to reduce the influence of rank position and make it more balanced, so that even chunks that are not in the top positions can still get a decent score if they appear in multiple lists.
# example first position (1/1 = 1) , second position (1/2 = 0.5) ... so u can see that the second chunk is getting half the score of the first chunk, which is a big drop, soo thus shows that the top position is getting too much weight, and the lower positions are getting very low scores, 
# so to solve this we can use k = 60, so the formula becomes 1/(60 + rank_position), so for first position it will be 1/(60+1) = 0.0164, for second position it will be 1/(60+2) = 0.0161 
# so using this way the lower positions get fair scores ... and if a chunk appears in multiple lists at lower positions then it can still get a decent score and can be ranked higher than a chunk that appears in only one list at the top position, which is more balanced and better for our use case.
 

# Therefore in Step 2
# 
# [
#     [Doc2 (1/(60+1) = 0.0164), Doc1 (1/(60+2) = 0.0161), Doc6 (1/(60+3) = 0.0161), Doc7 (1/(60+4) = 0.0161), Doc3 (1/(60+5) = 0.0161)],  ← Query 1 results
#     [Doc8 (1/(60+1) = 0.0164), Doc2 (1/(60+2) = 0.0161), Doc4 (1/(60+3) = 0.0161), Doc1 (1/(60+4) = 0.0161), Doc3 (1/(60+5) = 0.0161)] ← Query 2 results
# ]

# Sum and Sort Unique Chunks Based on RRF Scores
# Doc2 -> 1/(60+1) + 1/(60+2) = 0.0164 + 0.0161 = 0.0325 
# Doc8 -> 1/(60+1) = 0.0164 
# Doc1 -> 1/(60+2) + 1/(60+4) = 0.0161 + 0.0159 = 0.0320 
# Doc3 -> 1/(60+5) + 1/(60+5) = 0.0161 + 0.0161 = 0.0322 
# Doc4 -> 1/(60+3) = 0.0161 
# Doc6 -> 1/(60+3) = 0.0161 
# Doc7 -> 1/(60+4) = 0.0161 




# Thus the RRF Score Formula is: ------------
# RRF_score = Σ (1 / (k + rank)) . # (Sum of Scores of a chunks across all queries, where a score is = 1 / (k + rank_position) . and we do this for each unique Chunk)
# Where k is 60




#----------------------------------
# Full Multi-Query Retrieval + RRF :-

# Step 1: Generate Multiple Query Variations from the Original user query using LLM (we can also give chathistory and tools to the LLM to make better query variations)
# Step 2: Retrieve relevant (top k, threshold, MMR, filtered, ...) documents for Each query variation and store all.
# Step 3: Apply Reciprocal Rank Fusion (RRF) to combine all and re-rank all the retrieved documents based on their positions across all query variations.
# Step 4: Take top N documents from the RRF output to send to the LLM for final answer generation.






from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from dotenv import load_dotenv
from pydantic import BaseModel
from typing import List
from collections import defaultdict

load_dotenv()

# Make Vector Store 
persistent_directory = "db/chroma_db"
embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")
db = Chroma(
    persist_directory=persistent_directory,
    embedding_function=embedding_model,
    collection_metadata={"hnsw:space": "cosine"}
)


# Make Chat Model object
llm = ChatOpenAI(model="gpt-4o", temperature=0)


# Pydantic model for structured output
class QueryVariations(BaseModel):
    queries: List[str]


# Original query
original_query = "How does Tesla make money?"
print(f"Original Query: {original_query}\n")



# ──────────────────────────────────────────────────────────────────
# Step 1: Generate Multiple Query Variations
# ──────────────────────────────────────────────────────────────────


#### use the chat model object to make a new llm object using .with_structured_output() that can return structured output in the format defined by the QueryVariations pydantic model.
# so the llm directly gives the answer in this format without us having to do any manual parsing of the response.
llm_with_tools = llm.with_structured_output(QueryVariations)



prompt = f"""Generate 3 different variations of this query that would help retrieve relevant documents:

Original query: {original_query}

Return 3 alternative queries that rephrase or approach the same question from different angles."""


# Invoke the chat model with prompt
response = llm_with_tools.invoke(prompt)



#### When invoking the chatmodel using the .with_structured_output() method, the response will be automatically parsed into an instance of the QueryVariations pydantic model, which means we can directly access the list of query variations using the .queries attribute.
# and no need to do any manual work like tell the model to return in .json format and then parse the json and extract the queries list, etc ... all that is handled by the .with_structured_output() method and the pydantic model we defined.
query_variations = response.queries


print("Generated Query Variations:")
for i, variation in enumerate(query_variations, 1):
    print(f"{i}. {variation}")

print("\n" + "="*60)





# ──────────────────────────────────────────────────────────────────
# Step 2: Search with Each Query Variation & Store Results
# ──────────────────────────────────────────────────────────────────

# Now we use Multiple Queries and Get Relevant Documents for Each Query Variation, and Store all those results


# Make retriever object from the vector store
retriever = db.as_retriever(search_kwargs={"k": 5})  # Get more docs for better RRF
all_retrieval_results = []  # Store all results for RRF


# Iterate over each query variation, retrieve documents, and store it
for i, query in enumerate(query_variations, 1):
    print(f"\n=== RESULTS FOR QUERY {i}: {query} ===")
    
    docs = retriever.invoke(query)
    all_retrieval_results.append(docs)  # Store for RRF calculation
    
    print(f"Retrieved {len(docs)} documents:\n")
    
    for j, doc in enumerate(docs, 1):
        print(f"Document {j}:")
        print(f"{doc.page_content[:150]}...\n")
    
    print("-" * 50)


print("\n" + "="*60)
print("Multi-Query Retrieval Complete!")





# ──────────────────────────────────────────────────────────────────
# Step 3: Apply Reciprocal Rank Fusion (RRF)
# ──────────────────────────────────────────────────────────────────

def reciprocal_rank_fusion(chunk_lists, k=60, verbose=True):

    if verbose:
        print("\n" + "="*60)
        print("APPLYING RECIPROCAL RANK FUSION")
        print("="*60)
        print(f"\nUsing k={k}")
        print("Calculating RRF scores...\n")
    
    # Data structures for RRF calculation
    rrf_scores = defaultdict(float)  # Will store: {chunk_content: rrf_score}
    all_unique_chunks = {}  # Will store: {chunk_content: actual_chunk_object}
    
    # track chunk IDs
    chunk_id_map = {} # check if that chunk is already present in the map or not, if not then add it to the map, and put the score. if yes then update the score. So this keeps track of unique chunks and avoid duplicates in the final list.
    chunk_counter = 1
    
    # Go through each retrieval result
    for query_idx, chunks in enumerate(chunk_lists, 1):
        if verbose:
            print(f"Processing Query {query_idx} results:")
        
        # Go through each chunk in this query's results
        for position, chunk in enumerate(chunks, 1):  # position is 1-indexed
            # Use chunk content as unique identifier
            chunk_content = chunk.page_content
            
            # Assign a simple ID if we haven't seen this chunk before
            if chunk_content not in chunk_id_map:
                chunk_id_map[chunk_content] = f"Chunk_{chunk_counter}"
                chunk_counter += 1
            
            chunk_id = chunk_id_map[chunk_content]
            
            # Store the chunk object (in case we haven't seen it before)
            all_unique_chunks[chunk_content] = chunk
            
            # Calculate position score: 1/(k + position)
            position_score = 1 / (k + position)
            
            # Add to RRF score
            rrf_scores[chunk_content] += position_score
            
            if verbose:
                print(f"  Position {position}: {chunk_id} +{position_score:.4f} (running total: {rrf_scores[chunk_content]:.4f})")
                print(f"    Preview: {chunk_content[:80]}...")
        
        if verbose:
            print()
    
    # Sort chunks by RRF score (highest first)
    sorted_chunks = sorted(
        [(all_unique_chunks[chunk_content], score) for chunk_content, score in rrf_scores.items()],
        key=lambda x: x[1],  # Sort by RRF score
        reverse=True  # Highest scores first
    )
    
    if verbose:
        print(f"✅ RRF Complete! Processed {len(sorted_chunks)} unique chunks from {len(chunk_lists)} queries.")
    
    return sorted_chunks

# Apply RRF to our retrieval results
fused_results = reciprocal_rank_fusion(all_retrieval_results, k=60, verbose=True)   # verbose=True to see detailed scoring and ranking process

# now the fused_results is a list of tuples (chunk_object, rrf_score) sorted by rrf_score in descending order, so the most relevant chunks according to RRF will be at the top of the list.
# ex : [(Chunk_object1, 0.0325), (Chunk_object2, 0.0320), (Chunk_object3, 0.0322), ...]


# output:
# ✅ RRF Complete! Processed 23 unique chunks from 3 queries.




# ──────────────────────────────────────────────────────────────────
# Step 4: Take top N documents from the RRF output to send to the LLM for final answer generation.
# ──────────────────────────────────────────────────────────────────

# We are Displaying Final Fused Results

print("\n" + "="*60)
print("FINAL RRF RANKING")
print("="*60)

print(f"\nTop {min(3, len(fused_results))} documents after RRF fusion:\n")

for rank, (doc, rrf_score) in enumerate(fused_results[:10], 1):
    print(f"🏆 RANK {rank} (RRF Score: {rrf_score:.4f})")
    print(f"{doc.page_content[:200]}...")
    print("-" * 50)

print(f"\n✅ RRF Complete! Fused {len(fused_results)} unique documents from {len(query_variations)} query variations.")
print("\n💡 Key benefits:")
print("   • Documents appearing in multiple queries get boosted scores")
print("   • Higher positions contribute more to the final score") 
print("   • Balanced fusion using k=60 for gentle position penalties")










# output:

# ============================================================
# FINAL RRF RANKING
# ============================================================

# Top 3 documents after RRF fusion:

# 🏆 RANK 1 (RRF Score: 0.0325)
# Tesla's primary revenue comes from automotive sales, which accounts for approximately 80-85% of total revenue. The company manufactures and sells electric vehicles including the Model S, Model 3, Model X, and Model Y. Beyond vehicle sales, Tesla generates income through energy storage products, solar panel installations, and...

# --------------------------------------------------
# 🏆 RANK 2 (RRF Score: 0.0320)
# In recent years, Tesla has expanded its revenue streams beyond electric vehicles. The Energy Storage segment has grown significantly, with sales of Powerwall, Powerpack, and Megapack products. This segment is expected to be a major growth driver as global demand for renewable energy storage increases...

# --------------------------------------------------
# 🏆 RANK 3 (RRF Score: 0.0322)
# Tesla generates additional revenue from its Software and Services division, including Supercharger network fees, premium subscriptions for advanced driver assistance features, and vehicle data services. Licensing agreements with other manufacturers also contribute to revenue, though at a smaller scale compared...


# ✅ RRF Complete! Fused 23 unique documents from 3 query variations.

# 💡 Key benefits:
#    • Documents appearing in multiple queries get boosted scores
#    • Higher positions contribute more to the final score
#    • Balanced fusion using k=60 for gentle position penalties

