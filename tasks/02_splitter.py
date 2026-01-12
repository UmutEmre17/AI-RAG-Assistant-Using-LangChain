from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

pdf_docs = PyPDFLoader("data/page.pdf").load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
    separators=["\n\n", "\n", " ", ""],
)

chunks = splitter.split_documents(pdf_docs)

print("Chunks:", len(chunks))
print("First chunk preview:", chunks[0].page_content[:250])