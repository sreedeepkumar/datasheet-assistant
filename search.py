from pathlib import Path

from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

load_dotenv()
client = genai.Client()

# Read PDFs and split the text into chunks
chunks = []
for pdf in Path("data").glob("*.pdf"):
    for page_no, page in enumerate(PdfReader(pdf).pages, start=1):
        text = page.extract_text() or ""
        for i in range(0, len(text), 500):
            chunk = text[i:i + 600]
            if chunk.strip():
                chunks.append((pdf.name, page_no, chunk))

if not chunks:
    print("No readable PDF content found in data folder.")
    raise SystemExit

print(f"Loaded {len(chunks)} text chunks.")
model = SentenceTransformer("all-MiniLM-L6-v2")
vectors = model.encode([c[2] for c in chunks], normalize_embeddings=True)

while True:
    question = input("\nAsk a question (or type exit): ")
    if question.lower() == "exit":
        break

    q = model.encode(question, normalize_embeddings=True)
    results = (vectors @ q).argsort()[::-1][:5]

    context = "\n\n".join(
        f"[{chunks[i][0]}, page {chunks[i][1]}]\n{chunks[i][2]}"
        for i in results
    )

    prompt = f"""Answer using only the context below.
Cite the file name and page for each fact.
If the answer is not there, reply "Not found in the documents."

Context:
{context}

Question: {question}"""

    try:
        response = client.models.generate_content(
            model="gemini-3.8-flash",
            contents=prompt,
        )
        print("\nAI Answer:")
        print(response.text)
    except Exception as e:
        print("LLM error:", e)

    print("\nSources searched:")
    for i in results:
        print(f"- {chunks[i][0]}, page {chunks[i][1]}")