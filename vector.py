from langchain_ollama import OllamaEmbeddings
from chromadb import Client
from chromadb.config import Settings
import os
import pandas as pd

df = pd.read_csv("realistic_restaurant_reviews.csv")
embedder = OllamaEmbeddings(model="mxbai-embed-large")
db_loc = "./chromadb"
add_doc = not os.path.exists(db_loc)

client = Client(
	Settings(persist_directory=db_loc, anonymized_telemetry=False)
)

collection = client.get_or_create_collection(name="restaurant_reviews")

if add_doc:
	texts = []
	metadatas = []
	ids = []
	for i,row in df.iterrows():
		texts.append(row["Title"]+" - "+row["Review"],)
		metadatas.append({"rating":row["Rating"], "date":row["Date"]})
		ids.append(str(i))
	embeddings = embedder.embed_documents(texts=texts)
	collection.add(documents=texts,embeddings=embeddings,metadatas=metadatas,ids=ids)

def retrieve_reviews(question: str, k: int=5):
	query_embedding = embedder.embed_query(question)
	results = collection.query(query_embeddings=[query_embedding],n_results=k)
	return results["documents"][0]