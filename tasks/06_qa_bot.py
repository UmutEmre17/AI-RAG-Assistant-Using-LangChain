import os
import gradio as gr

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ibm import WatsonxEmbeddings, WatsonxLLM
from langchain_chroma import Chroma

from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

EMBED_MODEL = "ibm/slate-125m-english-rtrvr-v2"
LLM_MODEL = "ibm/granite-3-8b-instruct"

qa_chain = None


def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)


def build_rag_chain(pdf_path: str):
    # 1) Load
    docs = PyPDFLoader(pdf_path).load()

    # 2) Split
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(docs)

    # 3) Embeddings (watsonx)
    embeddings = WatsonxEmbeddings(
        model_id=EMBED_MODEL,
        url=os.environ["WATSONX_URL"],            # https://eu-de.ml.cloud.ibm.com
        project_id=os.environ["WATSONX_PROJECT_ID"],
        api_key=os.environ["WATSONX_API_KEY"],
    )

    # 4) Vector DB (Chroma)
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name="quest_qa_runtime",
    )

    retriever = vectordb.as_retriever(search_kwargs={"k": 4})

    # 5) LLM (watsonx)
    llm = WatsonxLLM(
        model_id=LLM_MODEL,
        url=os.environ["WATSONX_URL"],
        project_id=os.environ["WATSONX_PROJECT_ID"],
        api_key=os.environ["WATSONX_API_KEY"],
        params={
            "max_new_tokens": 300,
            "temperature": 0.2,
        },
    )

    # 6) Prompt + RAG chain (modern LC)
    prompt = PromptTemplate.from_template(
        "You are a helpful research assistant for Quest Analytics.\n"
        "Answer the question using ONLY the context.\n"
        "If the answer is not in the context, say you don't know.\n\n"
        "Context:\n{context}\n\n"
        "Question:\n{question}\n\n"
        "Answer:"
    )

    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain


def load_pdf(file):
    global qa_chain
    if file is None:
        return "Please upload a PDF first."
    qa_chain = build_rag_chain(file.name)
    return f"Loaded PDF: {file.name}"


def ask(question):
    global qa_chain
    if qa_chain is None:
        return "Upload a PDF first."
    return qa_chain.invoke(question)


with gr.Blocks() as demo:
    gr.Markdown("# Quest Analytics RAG QA Bot (watsonx.ai + LangChain)\nUpload a PDF and ask a question.")

    pdf = gr.File(label="Upload PDF", file_types=[".pdf"])
    status = gr.Textbox(label="Status", interactive=False)

    btn_load = gr.Button("Load PDF")
    btn_load.click(load_pdf, inputs=[pdf], outputs=[status])

    q = gr.Textbox(label="Question", value="What this paper is talking about?")
    btn_ask = gr.Button("Ask")
    a = gr.Textbox(label="Answer", lines=12)

    btn_ask.click(ask, inputs=[q], outputs=[a])

demo.launch()
