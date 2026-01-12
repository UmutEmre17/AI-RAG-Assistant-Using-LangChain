import os
from langchain_ibm import WatsonxEmbeddings
from langchain_community.vectorstores import Chroma

embeddings = WatsonxEmbeddings(
    model_id="ibm/slate-125m-english-rtrvr-v2",
    url=os.environ["WATSONX_URL"],
    project_id=os.environ["WATSONX_PROJECT_ID"],
    api_key=os.environ["WATSONX_API_KEY"],
)

vectordb = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings,
    collection_name="quest_analytics_papers",
)

retriever = vectordb.as_retriever(search_kwargs={"k": 4})

query = "What this paper is talking about?"
docs = retriever.invoke(query)

print("Retrieved docs:", len(docs))
for i, d in enumerate(docs, 1):
    print(f"\n--- Result {i} ---")
    print(d.page_content[:250])
