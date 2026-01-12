import os
from langchain_ibm import WatsonxEmbeddings

embeddings = WatsonxEmbeddings(
    model_id="ibm/slate-125m-english-rtrvr-v2",
    url=os.environ["WATSONX_URL"],
    project_id=os.environ["WATSONX_PROJECT_ID"],
    api_key=os.environ["WATSONX_API_KEY"],
)

vec = embeddings.embed_query("Hello from Quest Analytics!")
print("Embedding dim:", len(vec))
print("First 10 values:", vec[:10])
