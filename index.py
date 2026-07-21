from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import json
import os

def read_pdfs():
   documents = []
   folder_path = "pdfs"
   for filename in os.listdir(folder_path):
      if filename.endswith(".pdf"):
         file_path = os.path.join(folder_path, filename)
         reader = PdfReader(file_path)
         documents.append((reader, filename))

   return documents

def extract_pages(documents):
   extracted_pages = []
   for reader, filename in documents:
      for page_number, page in enumerate(reader.pages):
         page_text = page.extract_text()
         if page_text and page_text.strip():  # Check if the page text is not empty or whitespace
            extracted_pages.append(
               {
                  "page_number": page_number + 1,
                  "source": filename,
                  "text": page_text
               }
            )

   return extracted_pages
   
def chunk_pages(pages):
   chunks = []
   for page in pages:
      chunks.extend(split_text(page))
   print("chunks: ", len(chunks))

   return chunks

def split_text(page):
   chunks = []
   chunk_size=400
   overlap=80
   for i in range(0, len(page["text"]), chunk_size - overlap):
      text = page["text"][i:i + chunk_size]
      text = text.replace("\n", " ").replace("\r", " ").strip()  # Remove newlines and carriage returns
      chunks.append(
         {
            **page, # unpacking the original document dictionary to include page_number and source
            "text": text
         }
      )

   return chunks

def create_embeddings(chunks):
   # Load the model
   model = SentenceTransformer('all-MiniLM-L6-v2')

   # Embedding the chunks to get their vector representations
   embeddings = model.encode([chunk["text"] for chunk in chunks])
   print("Embeddings shape:", embeddings.shape)
   print("Embeddings dtype:", embeddings.dtype)

   return embeddings

def build_faiss_index(embeddings):
   # Save the embeddings to a FAISS index for efficient similarity search
   dimension = embeddings.shape[1]
   index = faiss.IndexFlatL2(dimension)
   index.add(embeddings)
   print("index.ntotal:", index.ntotal)

   # Save the FAISS index to a file
   faiss.write_index(index, "faiss_index/index.faiss")

   return index
   
def save_metadata(chunks):
   # Save the chunks to a JSON file (so that we can retrieve the original text later) (human readable)
   # ensure_ascii=False(မြန်မာ) mean not to escape non-ASCII characters('\u1019\u103c') & encoding="utf-8" to handle non-ASCII characters ('\u1019\u103c')
   with open("faiss_index/metadata.json", "w", encoding="utf-8") as f: 
      json.dump(chunks, f, indent=3, ensure_ascii=False)


def main():
   # Step 1: Read PDFs from the folder
   documents = read_pdfs()

   # Step 2: Extract pages from the documents
   pages = extract_pages(documents)

   # Step 3: Chunk the extracted pages into smaller pieces
   chunks = chunk_pages(pages)

   # Step 4: Create embeddings for the chunks
   embeddings = create_embeddings(chunks)

   # Step 5: Build a FAISS index from the embeddings
   index = build_faiss_index(embeddings)

   # Step 6: Save the metadata (chunks) to a JSON file
   save_metadata(chunks)

main()