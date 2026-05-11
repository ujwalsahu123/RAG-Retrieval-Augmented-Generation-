# the Chatbot should also know the chat history to answer properly.
# since user might ask follow-up questions. (e.g. "What is the GDP of France?" -> "What about Germany?")
# so 2 Problems with follow up questions. 
# 1. the llm dosent know the context of the previous quesion. 
# so to sovle it if we give the llm the chat history then also it dosetn solve the problem. 
# 2. because to answer the follow up question it needs both -> previous chat history and the answer from the documents. 
# so if we retrive a document directly based on the follow up question then it might not fetch relevent documents.
# so to solve it . we need to do Query transformation using llm.
# thus (ex: "What about Germany?" -> "What is the GDP of Germany?")

# so steps for History-aware generation.
# Step 1: Make the question clear using conversation history. # (give llm the query & chat history and tell it to make a stand alone query that can be used to fetch relevant documents.) 
# Step 2: Find relevant documents using the standalone query
# Step 3: Create Augmented prompt (relevent documents + ORIGINAL user question + conversation history(OPTIONAL))
# Step 4: Get the answer
# Step 5: Remember this conversation

# Run this in a loop -> ask question -> History-aware generation -> ask qestion ...


from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# Load environment variables
load_dotenv()

# Connect to your document database
persistent_directory = "db/chroma_db"
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
db = Chroma(persist_directory=persistent_directory, embedding_function=embeddings)

# Set up AI model
model = ChatOpenAI(model="gpt-4o")

# Store our conversation as messages
chat_history = []

def ask_question(user_question):
    print(f"\n--- You asked: {user_question} ---")
    

    # Step 1: Make the question clear using conversation history
    
    if chat_history:  
    # check if there is any chat history , becaue using that only we can reformulate the question. if there is no chat history then it means its the first question. in that case we can directly use it to search for documents. thus no need to do query reformulation.
        
        # Ask AI to make the question standalone
        messages = [
            SystemMessage(content="Given the chat history, rewrite the new question to be standalone and searchable. Just return the rewritten question."),
        ] + chat_history + [
            HumanMessage(content=f"New question: {user_question}")
        ]
        
        result = model.invoke(messages)
        search_question = result.content.strip()
        print(f"Searching for: {search_question}")
    
    else: # if no chat history then we can directly use the user question to search for documents. 
        search_question = user_question
    
    
    # Step 2: Find relevant documents
    retriever = db.as_retriever(search_kwargs={"k": 3})
    docs = retriever.invoke(search_question)
    
    print(f"Found {len(docs)} relevant documents:")
    for i, doc in enumerate(docs, 1):
        # Show first 2 lines of each document
        lines = doc.page_content.split('\n')[:2]
        preview = '\n'.join(lines)
        print(f"  Doc {i}: {preview}...")
    


    # Step 3: Create final prompt
    combined_input = f"""Based on the following documents, please answer this question: {user_question}

    Documents:
    {"\n".join([f"- {doc.page_content}" for doc in docs])}

    Please provide a clear, helpful answer using only the information from these documents. If you can't find the answer in the documents, say "I don't have enough information to answer that question based on the provided documents."
    """
    

    # Step 4: Get the answer
    messages = [
        SystemMessage(content="You are a helpful assistant that answers questions based on provided documents and conversation history."),
    ] + chat_history + [
        HumanMessage(content=combined_input)
    ]
    
    result = model.invoke(messages)
    answer = result.content
    

    # Step 5: Remember this conversation
    chat_history.append(HumanMessage(content=user_question))
    chat_history.append(AIMessage(content=answer))
    
    print(f"Answer: {answer}")
    return answer




# Simple chat loop
def start_chat():
    print("Ask me questions! Type 'quit' to exit.")
    
    while True:
        question = input("\nYour question: ")
        
        if question.lower() == 'quit':
            print("Goodbye!")
            break
            
        ask_question(question)

if __name__ == "__main__":
    start_chat()