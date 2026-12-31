
from pathlib import Path
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# Step 1: Store extracted PDF text
chunks = []

# Step 2: Read all PDF files
for pdf in Path("data").glob("*.pdf"):

    reader = PdfReader(pdf)

    for page_no, page in enumerate(reader.pages, start=1):

        text = page.extract_text() or ""

        # Step 3: Divide text into smaller chunks
        for i in range(0, len(text), 500):
            chunk = text[i:i + 600]

            if chunk.strip():
                chunks.append((pdf.name, page_no, chunk))

# Step 4: Check whether PDFs were found
if not chunks:
    print("No readable PDF content found in data folder.")
    raise SystemExit

print(f"Loaded {len(chunks)} text chunks.")

# Step 5: Load AI embedding model
print("Loading AI model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

# Step 6: Convert PDF text into numerical vectors
vectors = model.encode(
    [c[2] for c in chunks],
    normalize_embeddings=True
)

print("Search engine is ready!")

# Step 7: Ask questions
while True:

    question = input("\nAsk a question (or type exit): ")

    if question.lower() == "exit":
        break

    # Convert question into a vector
    q = model.encode(
        question,
        normalize_embeddings=True
    )

    # Find the most similar text chunks
    scores = vectors @ q

    # Get top 3 matching results
    results = scores.argsort()[::-1][:10]

    # Display results
    for i in results:

        name, page_no, text = chunks[i]

        print(f"\n--- {name}, Page {page_no} ---")
        print(text)
        print("Similarity:", round(float(scores[i]), 3))
