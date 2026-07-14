from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import json
import re
import os

reader = PdfReader("pdfs/general_info_thai.pdf")

text = ""
for page in reader.pages:
   page_text = page.extract_text()
   # For return None
   if page_text:
      text += page_text
print("Text length:", len(text))
print("Text sample:", repr(text[:500]))
print("Number of newlines:", text.count("\n"))

# Split the text into chunks based on double newlines
# chunks = text.split("\n\n")
chunks = re.split(r"\n\s*\n", text)
print("Chunks type:", type(chunks))
print("Number of chunks:", len(chunks))

# Load the model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Embedding the chunks to get their vector representations
embeddings = model.encode(chunks)
print("Embeddings shape:", embeddings.shape)
print("Embeddings dtype:", embeddings.dtype)

# Save the embeddings to a FAISS index for efficient similarity search
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)
print("index.ntotal:", index.ntotal)

# Save the FAISS index to a file
faiss.write_index(index, "faiss_index/index.faiss")

# Save the chunks to a JSON file (so that we can retrieve the original text later) (human readable)
with open("faiss_index/chunks.json", "w") as f:
   json.dump(chunks, f)