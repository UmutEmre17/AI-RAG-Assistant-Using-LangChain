from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader, TextLoader

pdf_path = "data/page.pdf"
pdf_docs = PyPDFLoader(pdf_path).load()

web_docs = WebBaseLoader("https://www.ibm.com").load()

print(f"PDF docs: {len(pdf_docs)}")
print(f"Web docs: {len(web_docs)}")
print("Sample PDF preview:", pdf_docs[0].page_content[:250])
