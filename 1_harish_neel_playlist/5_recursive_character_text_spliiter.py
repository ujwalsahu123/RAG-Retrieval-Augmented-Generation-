# Problems with Basic Chunking :
# CharacterTextSplitter just cuts text ata fixed character count,  which leads to issues like:
# 1. Cutting in the middle of sentences, words, or even paragraphs, which can lead to loss of context and meaning.
# 2. If the text contains long paragraphs without double newlines, it may not split properly, resulting in chunks that exceed the specified chunk size.

# ex: 
# "tesla reported record revenue of $25.2B in Q3 2024 which was higher than expected." 
# chunk 1 : "tesla reported record revenue of $25.2B in"
# chunk 2 : "Q3 2024 which was higher than expected.", which is not ideal.

# 1. Too small: lacks context
# 2. Too large: Too much noise, hits embedding model context window.
# 3. Poor boundaries : splits 1 related sentence into 2 chunks, which can lead to loss of meaning and context.
# 4. No structure awareness : Igoners document format ( paragraphs, sections, etc.) which can lead to chunks that mix unrelated content together.



# Chunking Strategies: (output generated is as good as the chunks, so chunking is a important part)

# 1. CharacterTextSplitter:
#    Custom separator (split on specific patterns)
#    Still userful for simple, uniform documents or when speed matters most

# 2. RecursiveCharacterTextSplitter: (upgrade from charachertextsplitter)
#    Tries to split at natural boundaries (paragraphs, sentences, words)
#    falls back gracefully if chunks too big
#    preserves more context than basic splitting.

# 3. Document-Specific Splitters: (Respeccts document structure)
#    Pdf: PdfTextSplitter (splits based on pages, sections, headers etc.)
#    Markdown: MarkdownTextSplitter (splits based on markdown syntax like headers, lists, code blocks etc.)
#    HTML: HTMLTextSplitter (splits based on HTML tags like paragraphs, divs, headers etc.)
#    Each document type gets appropriate treatment.

# 4. Semantic Splitters: (uses NLP techniques to split based on meaning and context)
#    Uses sentence embeddings to group semantically related sentences together.
#    keeps realted cocepts together.
#    splits when meaning changes and not just by size
#    More complex and computationally intensive, but more intelligent.

# 5. Agentic Splitting (AI powered chunking):
#    LLM analyzes content and decides optimal splits
#    can understand complex relationships
#    Adopts to content type automatically
#    Most sophisticated, but slowest/most expensive.





from langchain.text_splitter import CharacterTextSplitter, RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_experimental.text_splitter import SemanticChunker

tesla_text = """Tesla's Q3 Results

Tesla reported record revenue of $25.2B in Q3 2024.

Model Y Performance

The Model Y became the best-selling vehicle globally, with 350,000 units sold.

Production Challenges

Supply chain issues caused a 12% increase in production costs.

This is one very long paragraph that definitely exceeds our 100 character limit and has no double newlines inside it whatsoever making it impossible to split properly."""


# -----------------------------  1. CharacterTextSplitter ------------------------------

# CharacterTextSplitter doesn't just cut at character limits. It follows a split-firt, merge-second approach.
# 1. Split: Break text at separators (default: \n\n)
# 2. Merge: then combine those pieces until hitting chunk_size limit

# ex: 
# tesla reported record revenue of $25.2B in Q3 2024 which was higher than expected.
#
# Tesla is also planning to expand its production capacity in the coming years to meet growing demand for electric vehicles.
#
# However, the company faces challenges in scaling up production while maintaining quality and managing costs.

# so 
# Piece 1 (40 characters): "tesla reported record revenue of $25.2B in Q3 2024 which was higher than expected."
# Piece 2 (35 characters): "Tesla is also planning to expand its production capacity in the coming years"
# Piece 3 (50 characters): "However, the company faces challenges in scaling up production while maintaining quality and managing costs."

# chunk size limit = 100 characters

# So
# chunk1 = piece 1 + piece 2 (75 characters)
# chunk2 = piece 3 (50 characters)

# so 3 pieces will be made as per the default separator (\n\n) 
# and then those pieces are murged until they hit the chunk size limit. 
# and then the left over pieces are merge and added to another chunks until they hit the chunk size limit
# and soo on ... until all the pieces are processed.

# problem with this approach is that if the text contains long paragraphs without double newlines, then that entire stuff be calculated as a piece and it will try to fit it in a single chunk, even if it exceeds the chunk size limit, which is not ideal.

# ex:
# "This is one very long paragraph that definitely exceeds our 100 character limit and has no double newlines inside it whatsoever making it impossible to split properly."

# So thus a single piece will have more character than the chunk size limit, and it will be put in a single chunk.
# Piece 1 (150 characters): "This is one very long paragraph that definitely exceeds our 100 character limit and has no double newlines inside it whatsoever making it impossible to split properly."

# So
# chunk1 = piece 1 (150 characters)   
# chunks are exceding the chunk size limit.



# 1. First Make the Splitter object  --------
splitter1 = CharacterTextSplitter(
    separator=" ",  #Default separator. # Other options ["\n\n", "\n", ". ", " ", ""]
    chunk_size=100,
    chunk_overlap=0
)
# 2. Then Use the splitter --------
chunks1 = splitter1.split_text(  )


# print the chunks
for i, chunk in enumerate(chunks1, 1):
    print(f"Chunk {i}: ({len(chunk)} chars)")
    print(f'"{chunk}"')
    print()




# -----------------------------  2. RecursiveCharacterTextSplitter ------------------------------

# So in CharacterTextSplitter we can set the separator ->  ["\n\n", "\n", ". ", " ", ""] any one of these.  and " " is the default separator.
# but it had problem which was a chunk can exceed the chunk size limit. 
# so to deal with it ... RecursiveCharacterTextSplitter tries to break a piece furter small if it exceeds the chunk size ... and it will split as per the Options we provid it.
# Ex:- ["\n\n", "\n", ". ", " ", ""]  and it will try to split at the first separator "\n\n" and if it exceeds the chunk size limit, then it will try to split at the second separator "\n  " and so on ... until it finds a separator that can split that piece into smaller piece that fit within the chunk size limit.

# So in CharacterTextSplitter we can only give one seperator
# and in RecursiveCharacterTextSplitter we can give multiple seperators.


# 1. First Make the RecursiveSplitter object  --------
recursive_splitter = RecursiveCharacterTextSplitter(
    separators=["\n\n", "\n", ". ", " ", ""],  # Multiple separators
    chunk_size=100,
    chunk_overlap=0
)
# 2. Then Use the RecursiveSplitter --------
chunks2 = recursive_splitter.split_text(tesla_text)


# print the chunks
print(f"Same problem text, but with RecursiveCharacterTextSplitter:")
for i, chunk in enumerate(chunks2, 1):
    print(f"Chunk {i}: ({len(chunk)} chars)")
    print(f'"{chunk}"')
    print()







# ---------------------------- 3. Semantic Chunking ----------------------------

# What is Semantic Chunking ?
# Instead of splitting by characters / separators,
# it splits based on MEANING (semantic similarity).

# It uses embeddings of sentences and groups similar sentences together.

# HOW IT WORKS (STEP BY STEP):

# 1. Break text into small units (usually sentences)

# Example:
# [
#   "Tesla reported record revenue of $25.2B in Q3 2024.",
#   "This was higher than expected.",
#   "The Model Y became the best-selling vehicle globally.",
#   "350,000 units were sold."
# ]

# 2. Convert each sentence into embeddings

# [
#   emb1 → "Tesla reported record revenue..."
#   emb2 → "This was higher than expected"
#   emb3 → "Model Y became best-selling..."
#   emb4 → "350,000 units sold"
# ]

# 3. Compare similarity between consecutive sentences

# sim(emb_1, emb_2) → HIGH (same topic: revenue)
# sim(emb_2, emb_3) → LOW  (topic changes: revenue → model sales)


# 4. Decide BREAKPOINT 

# If similarity < threshold → SPLIT

# 5. Final chunks are formed:

# chunk 1:
# "Tesla reported record revenue of $25.2B in Q3 2024.
#  This was higher than expected."

# chunk 2:
# "The Model Y became the best-selling vehicle globally.
#  350,000 units were sold."

# Note: -> it does splitting and merge sentences which are side by side, & Not which are similar. (like merge Sentence1 with sentnece13 ... NO)

# ---------------------------- KEY IDEAS ----------------------------

# 1. Splits based on meaning, not size
# 2. Keeps related sentences together
# 3. Breaks when topic/context changes


# ---------------------------- PARAMETERS ----------------------------

# breakpoint_threshold_type:
#   "percentile" → split based on similarity distribution
#   "standard_deviation" → split based on deviation

# breakpoint_threshold_amount:
#   controls how aggressive splitting is
#   lower → more splits
#   higher → fewer splits

# 70 Percentile -> best (use this one)

# ---------------------------- ADVANTAGES ----------------------------

# 1. Preserves context better
# 2. Avoids breaking related sentences
# 3. Improves RAG retrieval quality


# ---------------------------- DISADVANTAGES ----------------------------

# 1. Slower (needs embeddings for each sentence)
# 2. More expensive (API calls)
# 3. More complex than simple splitting


# ---------------------------- WHEN TO USE ----------------------------

# Use when:
# - content is complex (articles, research, reports)
# - meaning matters more than speed

# Avoid when:
# - simple documents
# - need fast / cheap processing



# Semantic Chunker - groups by meaning, not structure

# 1. Make the SemanticChunker object  --------
semantic_splitter = SemanticChunker(
    embeddings=OpenAIEmbeddings(),  # select the embedding model. (Note: injestin and retrieval embedding model should be same)
    breakpoint_threshold_type="percentile",  # or "standard_deviation"
    breakpoint_threshold_amount=70 # range 0-100 (0 -> less related sentences can be together, 100 -> only High related sentences together)  (standard deviationo range: 0-3)
    # No chunk size... the chunks can be of any size.
)
# 2. Then Use the SemanticChunker --------
chunks = semantic_splitter.split_text(tesla_text)

# print the chunks
print("SEMANTIC CHUNKING RESULTS:")
print("=" * 50)
for i, chunk in enumerate(chunks, 1):
    print(f"Chunk {i}: ({len(chunk)} chars)")
    print(f'"{chunk}"')
    print()





# ----------------------- 4. Agentic Splitting (AI powered chunking) -----------------------

# What is Agentic Splitting ?
# Instead of using rules (characters / embeddings),
# we use an LLM (AI) to decide how to split the text.

# The LLM reads the content and intelligently decides:
# - where to split
# - what to keep together
# - how much context to preserve


# HOW IT WORKS (STEP BY STEP):

# 1. Give full the full context text to LLM  (or we can also give page by page ,etc. if the document is too large)

# 2. Provide instructions (prompt)

# Example:
# "Split this text into logical chunks of ~200 characters.
#  Keep related information together.
#  Split at topic boundaries."

# 3. LLM analyzes:
# - meaning
# - structure (headings, paragraphs)
# - relationships between sentences

# 4. LLM inserts split markers

# Example output:
# "Tesla reported record revenue...
#  This was higher than expected.
#  <<<SPLIT>>>
#  The Model Y became best-selling...
#  350,000 units sold."

# 5. We split using markers → final chunks


# ---------------------------- KEY IDEAS ----------------------------

# 1. Uses reasoning (LLM), not fixed rules
# 2. Understands structure + meaning together
# 3. Adapts automatically to any content type
# 4. Most intelligent chunking method


# ---------------------------- ADVANTAGES ----------------------------

# 1. Best quality chunks (most meaningful)
# 2. Handles complex documents (reports, PDFs, mixed content)
# 3. No need to manually tune chunk size / separators
# 4. Adapts dynamically


# ---------------------------- DISADVANTAGES ----------------------------

# 1. Slow (LLM call required)
# 2. Expensive (API cost)
# 3. Non-deterministic (results may vary slightly)
# 4. Harder to control strictly


# ---------------------------- WHEN TO USE ----------------------------

# Use when:
# - very high-quality RAG needed
# - complex / messy documents
# - structure + meaning both matter

# Avoid when:
# - large-scale ingestion (too expensive)
# - simple documents
# - need fast processing


# ---------------------------- COMPARISON ----------------------------

# Character → fast, dumb  (for FAQ)
# Recursive → structured, better  (for FAQ)
# Semantic → meaning-aware  (for articles, newspaper, research)
# Agentic → reasoning-based (best quality)  (for complex reports, PDFs)



# Initialize the LLM
llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)


# Create the prompt
prompt = f"""
You are a text chunking expert. Split this text into logical chunks.

Rules:
- Each chunk should be around 200 characters or less
- Split at natural topic boundaries
- Keep related information together
- Put "<<<SPLIT>>>" between chunks

Text:
{tesla_text}

Return the text with <<<SPLIT>>> markers where you want to split:
"""


# Get AI response
print("🤖 Asking AI to chunk the text...")
response = llm.invoke(prompt)
marked_text = response.content


# Split the text at the markers
chunks = marked_text.split("<<<SPLIT>>>")


# Clean up the chunks (remove extra whitespace)
clean_chunks = []
for chunk in chunks:
    cleaned = chunk.strip()
    if cleaned:  # Only keep non-empty chunks
        clean_chunks.append(cleaned)


# Show results
print("\n🎯 AGENTIC CHUNKING RESULTS:")
print("=" * 50)

for i, chunk in enumerate(clean_chunks, 1):
    print(f"Chunk {i}: ({len(chunk)} chars)")
    print(f'"{chunk}"')
    print()






# ------------------------------------- Element based chunking using Unstructured Library -------------------------------------
# using the Unstructured library, we can split the document into atomic elements (like paragraphs, images , tables , list , headers, etc.) and then club multiple elemtns together to make chunks. (ex: all elements which fall in the same title is combined to make 1 chunk.)
# this way we can keep the related information together.
