# 1. Load Documents

# 2. Split Documents into Chunks (using CharacterTextSplitter.)

# 3. Generate Embeddings

# 4. Store embedding + document chunks in Vector Database

# pip install 
# langchain  -> this will install the core langchain library and all the necessary dependencies for our pipeline, including:
# langchain-community  -> this will install the community-contributed document loaders, including TextLoader and DirectoryLoader that we use to load our documents from the "docs" directory.
# langchain_text_splitters -> (for splitting documents into chunks)
# langchain-openai  -> this will install the OpenAI embeddings module, which allows us to generate embeddings using OpenAI's models.
# langchain-chroma -> this will install the ChromaDB vector store module, which we use to create and manage our vector database for storing document chunks and their embeddings.
# python-dotenv -> this will install the python-dotenv library, which allows us to load environment variables from a .env file, such as our OpenAI API key.


import os
from langchain_community.document_loaders import TextLoader, DirectoryLoader  # for loading documents from the "docs" directory
from langchain_text_splitters import CharacterTextSplitter # for splitting documents into chunks as per character count
from langchain_openai import OpenAIEmbeddings # import the embedding model.
from langchain_chroma import Chroma # import the chroma vectordb module to create and manage our vector database.
from dotenv import load_dotenv # to load environment variables from a .env file, such as our OpenAI API key.

# now make a .evn file having the stuff like openai api key and other secrets. This file should be in the same directory as this script. The content of the .env file should look like this:
# OPENAI_API_KEY = your_openai_api_key_here
# etc 


load_dotenv() # load the .env file (so that all the secret variables are available in this script)


# # we can make this variables in the start only
# source_directory 
# persist_directory 
# embeddings_model_name 
# chunk_size = 500
# chunk_overlap = 50



# --------------------------------------------------------------------------------------------------------------
def load_documents(docs_path="docs"):
    """This function takes the docs_path where the document files are located and returns a list of Document objects having (page_content and metadata)"""

    print(f"Loading documents from {docs_path}...")
    
    # Check if docs directory exists
    if not os.path.exists(docs_path):
        raise FileNotFoundError(f"The directory {docs_path} does not exist. Please create it and add your company files.")
    
    # Load all .txt files from the docs directory
    loader = DirectoryLoader( # using the DirectoryLoader
        path=docs_path,
        glob="*.txt", # only look for .txt files   
        loader_cls=TextLoader     # we have differnt types of document loaders in langchain, for example if we had pdf files then we could have used PyPDFLoader or if we had docx files then we could have used DocxLoader and so on. 
    )
    
    documents = loader.load()  # invoke the load method to get a list of Document objects, where each Document object has two main attributes: page_content (the text content of the document) and metadata (a dictionary containing metadata about the document, such as its source path))

# Example:-

# documents = [
#    Document(
#        page_content="Google LLC is an American multinational corporation and technology company focusing on online advertising, search engine technology, cloud computing, computer software, quantum computing, e-commerce, consumer electronics, and artificial intelligence (AI).",
#        metadata={'source': 'docs/google.txt'}
#    ),
#    Document(
#        page_content="Microsoft Corporation is an American multinational corporation and technology conglomerate headquartered in Redmond, Washington.",
#        metadata={'source': 'docs/microsoft.txt'}
#    ),
#    Document(
#        page_content="Nvidia Corporation is an American technology company headquartered in Santa Clara, California.",
#        metadata={'source': 'docs/nvidia.txt'}
#    ),
#    Document(
#        page_content="Space Exploration Technologies Corp., commonly referred to as SpaceX, is an American space technology company headquartered at the Starbase development site in Starbase, Texas.",
#        metadata={'source': 'docs/spacex.txt'}
#    ),
#    Document(
#        page_content="Tesla, Inc. is an American multinational automotive and clean energy company headquartered in Austin, Texas.",
#        metadata={'source': 'docs/tesla.txt'}
#    )
# ]

    # check if documents were loaded successfully
    if len(documents) == 0:
        raise FileNotFoundError(f"No .txt files found in {docs_path}. Please add your company documents.")
    
    # print and check the loaded documents
    for i, doc in enumerate(documents[:2]):  # Show first 2 documents
        print(f"\nDocument {i+1}:") # document number 
        print(f"  Source: {doc.metadata['source']}") # source 
        print(f"  Content length: {len(doc.page_content)} characters") # length of the content in characters
        print(f"  Content preview: {doc.page_content[:100]}...") # preview of the content (first 100 characters)
        print(f"  metadata: {doc.metadata}") # metadata

    return documents  # this will be a list of Document objects, where each Document object has two main attributes: page_content (the text content of the document) and metadata (a dictionary containing metadata about the document, such as its source path)





# --------------------------------------------------------------------------------------------------------------
def split_documents(documents, chunk_size=1000, chunk_overlap=0):
    """Split documents into smaller chunks with overlap"""
    """ We will give document object, and it will split the documents objects into chunks as per charcater / tokens / words, and overlapping"""

    print("Splitting documents into chunks...")
    
    # Using the CharacterTextSplitter to split the documents into chunks 
    # based on character count. We can also specify chunk_overlap to have some overlapping content between chunks, which can help preserve context for RAG queries.
    text_splitter = CharacterTextSplitter(
        chunk_size=chunk_size, 
        chunk_overlap=chunk_overlap
    )
    
    # invoke the text_splitter and give it the documents object, and it will return a list of chunk objects, where each chunk object is a smaller piece of the original document, and it also retains the metadata (like source) from the original document.
    chunks = text_splitter.split_documents(documents)

# example :
# chunks = [
#     Document(
#         page_content="Google LLC is an American multinational corporation.",
#         metadata={
#             "source": "docs/google.txt",
#             "chunk": 0
#         }
#     ),
    
#     Document(
#         page_content="It focuses on search, cloud computing, AI, and advertising.",
#         metadata={
#             "source": "docs/google.txt",
#             "chunk": 1
#         }
#     )
# ]

    # check if chunking is successful.
    if chunks:
        
        # print the first 5 chunks to verify the splitting process
        for i, chunk in enumerate(chunks[:5]):
            print(f"\n--- Chunk {i+1} ---") # chunks number
            print(f"Source: {chunk.metadata['source']}")
            print(f"Length: {len(chunk.page_content)} characters")
            print(f"Content:")
            print(chunk.page_content)
            print("-" * 50) # seperator -----------
        
        
        # print number of chunks created
        print(f"\nTotal chunks created: {len(chunks)}")
        
    
    return chunks






# --------------------------------------------------------------------------------------------------------------
def create_vector_store(chunks, persist_directory="db/chroma_db"):
    """Create and persist/store ChromaDB vector store"""
    """ This function takes the list of chunks and the directory path where we want to save the vector store, and it will create the vector store using ChromaDB, and then it will store the chunks and embeddings of that chunks in the vector store."""
    
    print("Creating embeddings and storing in ChromaDB...")
        
    embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")  # initialize the OpenAI embedding model. You can choose different models based on your needs and the size of your documents. The "text-embedding-3-small" is a smaller and more cost-effective model, but you can also use larger models like "text-embedding-3-large" for better performance at a higher cost.
    
    # Create ChromaDB vector store
    print("--- Creating vector store ---")
    vectorstore = Chroma.from_documents(
        documents=chunks, # give chunks
        embedding=embedding_model, # give embedding model
        persist_directory=persist_directory,  # give the directory path where to store
        collection_metadata={"hnsw:space": "cosine"} # tell which similarity metric to use for the vector store (cosine similarity in this case) to get the K nearest chunks.
    )

    print("--- Finished creating vector store ---")
    print(f"Vector store created and saved to {persist_directory}")

    return vectorstore # return the vectorstore object which we can use for RAG queries to perform in the vetordb and get the relevant chunks based on the query.







# --------------------------------------------------------------------------------------------------------------
def main():
    """Main ingestion pipeline"""
    print("=== RAG Document Ingestion Pipeline ===\n")
    

    # 0.1 Define paths
    docs_path = "docs"
    persistent_directory = "db/chroma_db"
    

    # 0.2 Check if vector store already exists - if exists then directly return the vectorstore object when the main function is called by another file/etc. otherwise if not exist then it will go through the ingestion pipeline and make a vector store and return the vectorstore object.
    if os.path.exists(persistent_directory):
        
        print("✅ Vector store already exists. No need to re-process documents.")
        
        #set the embedding model
        embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")
        
        vectorstore = Chroma(
            # here we dont give chunks chunks ... we only give the vectore db location.
            persist_directory=persistent_directory, # path
            embedding_function=embedding_model, # embedding model
            collection_metadata={"hnsw:space": "cosine"} # similarity metric for searching in vector store.
        )

        print(f"Loaded existing vector store with {vectorstore._collection.count()} documents")
        
        return vectorstore
    

    # otherwise if the vector store does not exist, then we will go through the ingestion pipeline and create a new vector store and return the vectorstore object.
    print("Persistent directory does not exist. Initializing vector store...\n")
    


    # Step 1: Load documents
    documents = load_documents(docs_path)  # give docs_path and it will return document object 

    # Step 2: Split into chunks
    chunks = split_documents(documents) # give the document object and it will return the list of chunks 
    
    # # Step 3: Create vector store
    vectorstore = create_vector_store(chunks, persistent_directory) # give the chunks and the persistent directory where we want to save the vector store, and it will create the vector store and put the chunks and embeddings of those chunks into it and save that vector store. and it will return the vectorstore object which we can use for RAG queries.
    
    print("\n✅ Ingestion complete! Your documents are now ready for RAG queries.")
    return vectorstore  # return the vectorstore object which we can use for RAG queries to perform in the vetordb and get the relevant chunks based on the query.




# --------------------------------------------------------------------------------------------------------------
if __name__ == "__main__":
    main()











# XTRA INFO
# --------------------------------------------------------------------------------------------------------------

# VECTOR DB vs VECTOR STORE

# 1. Vector Database (Vector DB)
# --------------------------------
# - Actual storage system (disk / cloud)
# - Stores:
#       id , embedding , metadata , content

# Examples:
#     - Chroma (local)
#     - Pinecone (cloud)
#     - Weaviate
#     - Milvus

# Think:
#     Vector DB = where data is physically stored
# """


# """
# 2. Vector Store (LangChain Object)
# -----------------------------------
# - Python object (wrapper/interface)
# - Used to interact with the vector database

# Example:
# """

# from langchain_chroma import Chroma
# from langchain_openai import OpenAIEmbeddings

# embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

# vectorstore = Chroma(
#     persist_directory="db/chroma_db",   # where DB is stored
#     embedding_function=embedding_model, # embedding model to use
#     collection_metadata={"hnsw:space": "cosine"}  # similarity metric
# )


# """
# What Vector Store Does
# ----------------------
# - Handles:
#     - adding documents
#     - converting content → embeddings
#     - storing in vector DB
#     - retrieving similar chunks

# Example operations:
# """

# # Add / store documents
# vectorstore.add_documents(chunks)

# # Retrieve similar documents
# results = vectorstore.similarity_search("What is AI?")


# """
# Important Idea
# ---------------
# We configure the vector store with:

#     - embedding model
#     - database path / connection
#     - similarity metric
#     - collection / namespace

# So that:

#     - While storing → it knows how to create embeddings
#     - While querying → it knows how to embed query + search

# ----------------------------------------------------------

# Final Mental Model:

#     Vector DB     = storage (data lives here)
#     Vector Store  = interface (we interact through this)

# ----------------------------------------------------------





# ************************************
# so while making a vector store using pre made vector db then use this
# vectorstore = Chroma(
#     persist_directory="db/chroma_db",   # where DB is stored
#     embedding_function=embedding_model, # embedding model to use
#     collection_metadata={"hnsw:space": "cosine"}  # similarity metric
# )

# and if u want to make a vector db and then vector store of that vector db then use this
# vectorstore = Chroma.from_documents(
#         documents=chunks, # give chunks
#         persist_directory=persist_directory,  # give the directory path where to store
#         embedding=embedding_model, # give embedding model
#         collection_metadata={"hnsw:space": "cosine"} # tell which similarity metric to use for the vector store (cosine similarity in this case) to get the K nearest chunks.
#     )

