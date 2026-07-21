import faiss
import json
import os
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
import ollama

def load_embeddings_model():
   # Load the model
   model = SentenceTransformer('all-MiniLM-L6-v2')

   return model

def read_index():
   # Read the FAISS index from the file
   index = faiss.read_index("faiss_index/index.faiss")

   return index

def load_chunks():
   # Load the chunks from the JSON file
   with open("faiss_index/metadata.json", "r") as f:
      chunks = json.load(f)

   return chunks

def encode_question(model, question):
   # Embed the question to get its vector representation
   question_embedding = model.encode([question])
   print("question_embedding.shape:", question_embedding.shape)

   return question_embedding

def search_index(index, question_embedding, k=50):
   # Perform a similarity search in the FAISS index to find the most similar chunks
   distances, indices = index.search(question_embedding, k)
   print("distances:", distances)
   print("indices:", indices)

   return distances, indices

def retrieve_chunks(chunks, distances, indices):
   # Retrieve the corresponding chunks based on the indices returned by the FAISS search
   retrieved_chunks = []
   threshold = 0.7
   for i, idx in enumerate(indices[0]):
      if distances[0][i] < threshold:
         retrieved_chunks.append({
            **chunks[idx],
            "chunk_id": idx
         })
   print("retrieved chunks:", retrieved_chunks)
   
   return retrieved_chunks

def create_prompt(retrieved_chunks, question):
   # Combine the retrieved chunks into a single context string
   context = ""
   for chunk in retrieved_chunks:
      context += "[chunk_id "+ str(chunk["chunk_id"]) + "] " +chunk["text"] + ". "
   print("context:", context)

   # Create the final prompt
   prompt = f"""
      You are a helpful assistant.
      Answer ONLY using the provided context.
      If the answer is not found in the context, say "I don't know."
      Return ONLY valid JSON.
      
      Schema:
      {{"answer": "<answer>","used_chunks": [1,2]}}

      Do not return markdown.
      Do not wrap the `JSON` in ``` blocks.
      
      Context:
      {context}
      
      Question:
      {question}
      """
   
   return prompt

def send_prompt_to_ollama(prompt):
   # Send the prompt to the ollama and get the response
   response = ollama.chat(
      model="llama3.2",
      messages=[{
         "role": "user",
         "content": prompt,
      }])
   answer = response.message.content
   print("answer:", answer)

   return answer

def citation(answer, metadata):
   answer = json.loads(answer)
   grouped_sources = {}
   for chunk_id in answer["used_chunks"]:
      chunk = metadata[chunk_id]
      source = chunk["source"]
      grouped_sources.setdefault(source, {
         "source": source,
         "pages": []
      })["pages"].append(chunk["page_number"])

   sorted_pages = []
   for item in grouped_sources.values():
      sorted_pages.append({
         "source": item["source"],
         "pages": sorted(set(item["pages"]))
      })

   citation = {
      "answer": answer["answer"],
      "citation": sorted_pages
   }

   return citation

def ask(question):
   # Load the embeddings model
   model = load_embeddings_model()

   # Read the FAISS index
   index = read_index()

   # Load the chunks from the JSON file
   chunks = load_chunks()

   # Encode the question to get its vector representation
   question_embedding = encode_question(model, question)

   # Perform a similarity search in the FAISS index to find the most similar chunks
   distances, indices = search_index(index, question_embedding)

   # Retrieve the corresponding chunks based on the indices returned by the FAISS search
   retrieved_chunks = retrieve_chunks(chunks, distances, indices)

   # Create a prompt for the ollama using the retrieved chunks and the original question
   prompt = create_prompt(retrieved_chunks, question)

   # Send the prompt to the ollama and get the response
   answer = send_prompt_to_ollama(prompt)

   final_answer = citation(answer, chunks)

   return final_answer

def main():
   question = input("Enter your question: ")
   answer = ask(question)
   print("Final Answer:", answer)

main()