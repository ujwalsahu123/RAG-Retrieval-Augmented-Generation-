
# Multi-Query Retrieval:-------------------
# So the Problem is that the original query might not be the best way to retrieve relevant documents from the vector store.
# And even if we use LLM to make it better, we might end up with just one improved query which might still miss out on some relevant documents.
# So instead, we can use the LLM to generate multiple variations of the original query, and then use all those variations to search the vector store. 
# This way, we can increase our chances of retrieving a more comprehensive set of relevant documents, which can then be combined using techniques like Reciprocal Rank Fusion (RRF) to get the best overall results for answering the user's question.

# Step 1: Generate Multiple Query Variations from the Original user query using LLM (we can also give chathistory and tools to the LLM to make better query variations)
# Step 2: Retrieve relevant documents for Each query variation and store all.



# So in a list we stored all the documents Retrieved from multiple queries.

# all_retrieval_results = [
#     [Doc1, Doc2, Doc3, Doc4, Doc5],  ← Query 1 results
#     [Doc2, Doc1, Doc6, Doc7, Doc3],  ← Query 2 results  
#     [Doc8, Doc2, Doc9, Doc10, Doc11] ← Query 3 results
# ]

# ex: 3 query variation * 5 docs each = 15 docs total (with some duplicates across queries)
# Doc1 , Doc2 , etc ... dublicate ...

# To solve the dublication and ranking problem we can use Reciprocal Rank Fusion (RRF) technique to combine the results from multiple queries and get a final ranked list of documents that are most relevant to the original query.




from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from dotenv import load_dotenv
from pydantic import BaseModel
from typing import List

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


