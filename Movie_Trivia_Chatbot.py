
import gradio as gr
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

# -------------------------------
# 1) Load PDF and Split into Chunks
# -------------------------------
loader = PyPDFLoader("movies_trivia.pdf")
docs = loader.load()

splitter = CharacterTextSplitter(chunk_size=150, chunk_overlap=20, separator="\n")
chunks = splitter.split_documents(docs)

# -------------------------------
# 2) Create Chroma Vector Store
# -------------------------------
vector_store = Chroma(
    embedding_function=OllamaEmbeddings(model="granite-embedding:latest"),
    persist_directory="my_chroma_db",
    collection_name="movie_trivia",
)
vector_store.add_documents(chunks)

# -------------------------------
# 3) LLM and Prompt Template
# -------------------------------
llm = ChatOllama(model="llama3.2:latest")

prompt_template = """
You are a movie expert. Your task is to answer the given question strictly based on the provided context.

Guidelines:
1. Use only the information in the context. Do not add external knowledge or assumptions.
2. If the context does not contain relevant information or is empty, respond exactly with:
   "Apologies. Movie Trivia Document does not have information regarding this."
3. Keep the answer concise and factual.
4. Do not include phrases like "Based on the context" in your response.

Question: {input}
Context:
{context}

Return your answer in this format:
Answer: <your response>
"""

prompt = PromptTemplate(template=prompt_template, input_variables=["context", "input"])
qa_docs_chain = create_stuff_documents_chain(llm, prompt)

retriever = vector_store.as_retriever(search_kwargs={"k": 2})

# -------------------------------
# Exact Match Logic
# -------------------------------
def exact_match_search(query):
    all_docs = vector_store._collection.get(include=["documents"])["documents"]
    matches = [doc for doc in all_docs if doc.strip().lower() == query.strip().lower()]
    return matches

# -------------------------------
# 4) Functions for Gradio
# -------------------------------
def moviebot_response(user_input, history):
    if not user_input.strip():
        history.append({"role": "user", "content": user_input})
        history.append({"role": "assistant", "content": "Please enter a question."})
        return history, history

    # Step 1: Check for exact match
    exact_matches = exact_match_search(user_input)
    if exact_matches:
        answer = f"Answer: {exact_matches[0]}"
    else:
        # Step 2: Fallback to similarity search
        context_docs = retriever.invoke(user_input)
        response = qa_docs_chain.invoke({"input": user_input, "context": context_docs})
        answer = response  # response is a string

    # ✅ Append messages in correct format
    history.append({"role": "user", "content": user_input})
    history.append({"role": "assistant", "content": answer})
    return history, history

def clear_history():
    return [], []  # ✅ Return empty chatbot and state

# -------------------------------
# 5) Gradio UI
# -------------------------------
with gr.Blocks() as demo:
    gr.Markdown("### Hello, I am MovieBot, your movie trivia expert. Ask me anything about films!")

    chatbot = gr.Chatbot(label="MovieBot Conversation")
    user_input = gr.Textbox(placeholder="Type your movie question here...", label="Your Question")

    with gr.Row():
        submit_btn = gr.Button("Submit")
        clear_btn = gr.Button("Clear History")

    state = gr.State([])

    submit_btn.click(moviebot_response, inputs=[user_input, state], outputs=[chatbot, state])
    clear_btn.click(clear_history, inputs=None, outputs=[chatbot, state])

demo.launch()
