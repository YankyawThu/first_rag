import faiss
import json
import os
from sentence_transformers import SentenceTransformer
# from openai import OpenAI
from dotenv import load_dotenv
import ollama

load_dotenv()  # Load environment variables from .env file
# api_key = os.getenv("OPENAI_API_KEY")
# print("API Key:", api_key)  # Print the API key to verify it's loaded correctly

# Read the FAISS index from the file
index = faiss.read_index("faiss_index/index.faiss")
# Load the chunks from the JSON file
with open("faiss_index/chunks.json", "r") as f:
      chunks = json.load(f)

question = "What are the name of the banks in Thailand?"

# Load the model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Embed the question to get its vector representation
question_embedding = model.encode([question])
print("question_embedding.shape:", question_embedding.shape)

# Perform a similarity search in the FAISS index to find the most similar chunks
k = 3  # Number of nearest neighbors to retrieve
distances, indices = index.search(question_embedding, k)
print("distances:", distances)
print("indices:", indices)

# Retrieve the corresponding chunks based on the indices returned by the FAISS search
retrieved_chunks = []
for idx in indices[0]:
    retrieved_chunks.append(chunks[idx])

print("retrieved chunks:", retrieved_chunks)

# Combine the retrieved chunks into a single context string
context = "\n\n".join(retrieved_chunks)
print("context:", context)

# Create the final prompt
prompt = f""" You are a helpful assistant. Answer ONLY using the provided context. If the answer is not found in the context, say "I don't know." Context: {context} Question: {question} """

# Initialize the OpenAI client
# client = OpenAI()

# Send the prompt to the ollama and get the response
response = ollama.chat(
   model="llama3.2",
   messages=[{
      "role": "user",
      "content": prompt
   }]
   )

print("answer:", response.message.content)

