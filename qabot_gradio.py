# %%capture
# !pip install --user "langchain==0.1.16"
# !pip install --user "langchain-groq" # New package for Groq integration
# !pip install --user "transformers==4.41.2"
# !pip install --user "huggingface-hub==0.23.4"
# !pip install --user "sentence-transformers==2.5.1"
# !pip install --user "chromadb"
# !pip install --user "wget==3.2"
# !pip install -U langchain-community
# !pip install pypdf
# !pip install --upgrade --force-reinstall langchain-groq
# !pip install --user --upgrade torch --index-url https://download.pytorch.org/whl/cpu

import warnings
warnings.filterwarnings('ignore')

from langchain.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain.prompts import PromptTemplate
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain_groq import ChatGroq
from google.colab import drive
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain_community.document_loaders import PyPDFLoader
import gradio as gr
from dotenv import load_dotenv
import os
import wget
load_dotenv()

# Access the API key
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")

prompt_template = """
Use the document to answer the questions at the end.
If you do not know the answer, just say "I don't know".
Do not make up answers.
If greeted, greet warmly.
If thanked, reply politely and ask if more help is needed.

{context}

Question: {question}
"""
prompt = PromptTemplate(
    template=prompt_template,
    input_variables=['context','question']
)
chain_type_kwargs = {"prompt": prompt}

memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True,
    output_key="answer"
)

def warn(*args, **kwargs):
    pass
import warnings
warnings.warn = warn
warnings.filterwarnings('ignore')

def get_llm():
    llm = ChatGroq(
        model_name="llama-3.1-8b-instant",  # alternatives: "llama-3.1-70b-versatile", "mixtral-8x7b-32768"
        temperature=0.5,
        max_tokens=300
    )
    return llm

def document_loader(file):
    loader = PyPDFLoader(file)
    loaded_document = loader.load()
    return loaded_document

def text_splitter(data):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size = 1000,
        chunk_overlap = 0,
        length_function=len
    )
    chunks = text_splitter.split_documents(data)
    return chunks

def get_embedding():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

def vector_database(chunks):
    embeddings = get_embedding()
    vectordb = Chroma.from_documents(chunks, embeddings)
    return vectordb

def retriever(file):
    splits = document_loader(file)
    chunks = text_splitter(splits)
    vectordb = vector_database(chunks)
    retriever = vectordb.as_retriever()
    return retriever

def retriever_qa(file, query):
    llm = get_llm()
    retriever_obj = retriever(file)

    qa = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever_obj,
        chain_type="stuff",
        memory=memory,
        get_chat_history=lambda h: h,
        chain_type_kwargs=chain_type_kwargs,
        return_source_documents=True
    )

    response = qa.invoke({"question": query})
    return response["answer"]

rag_application = gr.Interface(
    fn=retriever_qa,
    allow_flagging="never",
    inputs=[
        gr.File(label="Upload PDF File", file_count="single", file_types=['.pdf'], type="filepath"),  # Drag and drop file upload
        gr.Textbox(label="Input Query", lines=2, placeholder="Type your question here...")
    ],
    outputs=gr.Textbox(label="Query"),
    title="QA ChatBot",
    description="Upload a PDF document and ask any question. The chatbot will try to answer using the provided document."
)

rag_application.launch(share=True)

# with gr.Blocks() as rag_chatbot:
#     chatbot = gr.Chatbot(label="QA ChatBot")
#     file_input = gr.File(label="Upload PDF File", file_types=[".pdf"], type="filepath")
#     msg = gr.Textbox(label="Ask a Question", placeholder="Type your question here...")

#     def chat_fn(message, history, file):
#         answer = retriever_qa(file, message)
#         history.append((message, answer))
#         return history, history

#     msg.submit(chat_fn, [msg, chatbot, file_input], [chatbot, chatbot])

# rag_chatbot.launch(share=True)

