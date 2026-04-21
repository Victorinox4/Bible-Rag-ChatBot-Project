import os
import gradio as gr
#from langchain_community.document_loaders import PyPDFLoader
#from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from chromadb import PersistentClient
from transformers import pipeline, AutoTokenizer

#from tqdm import tqdm

# Config
PDF_PATH         = "Bible_english.pdf"
DB_PATH          = "./my_db.db"
COLLECTION_NAME  = "rag_collection"
EMBEDDING_MODEL  = "all-mpnet-base-v2" 
LLM_MODEL        = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
CHUNK_SIZE       = 1500
CHUNK_OVERLAP    = 500
N_RESULTS        = 3

#1 Load and chunk
#print("Loading PDF...")
#loader   = PyPDFLoader(PDF_PATH)
#docs     = loader.load()
#splitter = RecursiveCharacterTextSplitter(
#    chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
#)
#chunks     = splitter.split_documents(docs)
#text_lines = [c.page_content for c in chunks]
#print(f"{len(text_lines)} chunks created")

#2 Embedding model
print("Loading embedding model...")
emb_model = SentenceTransformer(EMBEDDING_MODEL)

def emb_text(text):
    return emb_model.encode([text], normalize_embeddings=True).tolist()[0]

#3 ChromaDB
print("Loading ChromaDB collection...")
client = PersistentClient(path=DB_PATH)
collection = client.get_collection(COLLECTION_NAME)
print(f"Loaded — {collection.count()} chunks")

#print("Setting up ChromaDB...")
#client = PersistentClient(path=DB_PATH)
#existing = [c.name for c in client.list_collections()]

#if COLLECTION_NAME in existing:
#    collection = client.get_collection(COLLECTION_NAME)
#    print(f"Reloaded collection — {collection.count()} chunks")
#else:
#    collection = client.create_collection(COLLECTION_NAME)
#    batch_docs, embeddings, ids = [], [], []
#    for i, line in enumerate(tqdm(text_lines, desc="Embedding")):
#        batch_docs.append(line)
#        embeddings.append(emb_text(line))
#        ids.append(str(i))
#        if len(batch_docs) == 500:
#            collection.add(documents=batch_docs, embeddings=embeddings, ids=ids)
#            batch_docs, embeddings, ids = [], [], []
#    if batch_docs:
#        collection.add(documents=batch_docs, embeddings=embeddings, ids=ids)
#    print(f"Collection built — {collection.count()} chunks")

#4 LLM
print("Loading LLM...")
tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
user_token_id = tokenizer.encode("<|user|>")[-1]
period_token_id = tokenizer.encode(".")[-1]

llm_pipe = pipeline(
    "text-generation",
    model=LLM_MODEL,
    max_new_tokens=200,
    temperature=0.3,
    do_sample=True,
    return_full_text = False,
    repetition_penalty=1.2,
    eos_token_id=[period_token_id, user_token_id],
)
print("LLM ready")

#5 Prompt
PROMPT_TEMPLATE = """\
<|system|>
You are a biblical scholar assistant. Answer the question using only the provided Bible passages.</s>
<|user|>
Passages:
{context}

Question: {question}</s>
<|assistant|>
"""

def retrieve_context(question):
    qe      = emb_text(question)
    results = collection.query(query_embeddings=[qe], n_results=N_RESULTS)
    context = "\n\n---\n\n".join(results["documents"][0])
    return context

#def generate_answer(question):
    context = retrieve_context(question)
    prompt  = PROMPT_TEMPLATE.format(context=context, question=question)
    output  = llm_pipe(prompt, truncation=True, max_length=2048)[0]
    answer  = output["generated_text"][len(prompt):].strip()
    return answer

def generate_answer(question):
    context = retrieve_context(question)
    
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)
    
    # Truncate input tokens manually
    inputs = llm_pipe.tokenizer(
        prompt,
        truncation=True,
        max_length=3000,
        return_tensors="pt"
    )
    truncated_prompt = llm_pipe.tokenizer.decode(
        inputs["input_ids"][0],
        skip_special_tokens=False  # keep special tokens so template stays intact
    )
    
    output = llm_pipe(truncated_prompt)[0]
    
    answer = output["generated_text"].strip()
    return answer

#6 Gradio
def chat_fn(message, history):
    if not message.strip():
        return "", history
    answer = generate_answer(message)
    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": answer})
    return "", history

with gr.Blocks(title="Bible RAG") as demo:
    gr.Markdown("# 📖 Bible Q&A — RAG System\n*Powered by TinyLlama + ChromaDB*")
    chatbot = gr.Chatbot(height=450)
    msg_box  = gr.Textbox(placeholder="Ask a question about the Bible…", lines=2)
    with gr.Row():
        send_btn  = gr.Button("Send", variant="primary")
        clear_btn = gr.Button("Clear")
    gr.Examples(
        examples=[
            "Who was Moses and what was his mission?",
            "What did Jesus say about forgiveness?",
            "Describe the story of David and Goliath.",
            "What are the Ten Commandments?",
        ],
        inputs=msg_box,
    )
    send_btn.click(chat_fn, [msg_box, chatbot], [msg_box, chatbot])
    msg_box.submit(chat_fn, [msg_box, chatbot], [msg_box, chatbot])
    clear_btn.click(lambda: ([], ""), outputs=[chatbot, msg_box])

demo.launch()  # no share=True needed on Spaces