
from langchain_openai import ChatOpenAI
import os
import re, math

# Words ignored by the keyword ranking
STOPWORDS = set("""a an the is are am i my me we our you your to of for and or in on at do does can could
what how when which who will would be with this that these those there it its as by from if not any
about have has had get got still need want""".split())

def _terms(text):
    """Lower-case content words; a trailing plural 's' is removed (fees -> fee)."""
    words = re.findall(r"[a-z0-9$]+", text.lower())
    return {w[:-1] if len(w) > 3 and w.endswith("s") else w
            for w in words if w not in STOPWORDS and len(w) > 2}

_KEYWORD_INDEX = {}

def _keyword_index(vectorstore):
    """Build (once per vector store) the word sets of every chunk and an IDF weight per word."""
    key = id(vectorstore)
    if key not in _KEYWORD_INDEX:
        docs_all = [vectorstore.docstore.search(vectorstore.index_to_docstore_id[i])
                    for i in range(vectorstore.index.ntotal)]
        doc_terms = {d.page_content: _terms(d.page_content) for d in docs_all}
        n = len(docs_all)
        df_count = {}
        for term_set in doc_terms.values():
            for t in term_set:
                df_count[t] = df_count.get(t, 0) + 1
        idf = {t: math.log((n + 1) / (c + 0.5)) for t, c in df_count.items()}   # rare words weigh more
        _KEYWORD_INDEX[key] = (doc_terms, idf)
    return _KEYWORD_INDEX[key]

# Retrieve the top-k relevant chunks with hybrid (vector + keyword) search
def retrieve(query: str, k: int = 2, vectorstore=None) -> list[str]:
    doc_terms, idf = _keyword_index(vectorstore)
    n = vectorstore.index.ntotal

    # 1) Vector ranking of every chunk
    vector_hits = vectorstore.similarity_search(query, k=n)

    # 2) Keyword ranking: IDF-weighted overlap between query words and chunk words
    q = _terms(query)
    kw_score = [sum(idf.get(t, 0) for t in q & doc_terms[d.page_content]) for d in vector_hits]
    keyword_rank = sorted(range(n), key=lambda i: -kw_score[i])

    # 3) Reciprocal Rank Fusion of the two rankings
    #    Keyword ranks get double weight: exact names (cities, property codes, room types) are decisive here.
    #    Chunks with no keyword overlap tie, and ties keep their vector order.
    RRF_K, KEYWORD_WEIGHT = 10, 2
    fused = {i: 1 / (RRF_K + rank) for rank, i in enumerate(range(n))}
    for rank, i in enumerate(keyword_rank):
        fused[i] += KEYWORD_WEIGHT / (RRF_K + rank)
    top = sorted(fused, key=fused.get, reverse=True)[:k]

    # Return each chunk with its content and metadata
    return [
        f"Content:\n{vector_hits[i].page_content}\n\nMetadata:\n{vector_hits[i].metadata}"
        for i in top
    ]

# Define the generation function that prompts the LLM with retrieved context
def generate(query, retrieved_chunks,model) -> str:

    rules = """
    1. Use only information stated in the retrieved policy information. Do not use outside knowledge.
    2. Table rows are written as "column: value" pairs. Use the column name to understand each value.
    3. Answer the question directly in the first sentence, using the most relevant retrieved fact even if it is worded differently from the question (for example, a listed breakfast price means breakfast is not free).
    4. Include the conditions, deadlines, amounts, exceptions, and approval requirements from the retrieved information that change the answer.
    5. When the question names a property or city, use only that property's values. Never apply another property's values.
    6. When the question has several parts, answer each part.
    7. Quote amounts, times, and limits exactly as written.
    8. Mention a staff instruction (for example checking the confirmation or escalating) only if it appears in the retrieved information.
    9. Do not add information the guest did not ask about.
    10. Only if no retrieved information relates to the question, say: "The available policy documents do not contain this information."
    11. Keep the answer concise and factual.
    """

    prompt = f"""
    You are an AI assistant answering questions about hotel policies.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    {rules}

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 2,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k,vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
