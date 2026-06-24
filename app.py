import fitz  # PyMuPDF
import docx  # python-docx
import pandas as pd
import os
import io
import re
import json
from datetime import datetime
import pdfplumber
import pytesseract
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
from PIL import Image
import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb
import ollama
from flask import Flask, request, jsonify, send_from_directory, render_template, redirect, session, Response, stream_with_context
from flask_cors import CORS

# ─────────────────────────────────────────────
#  Configuration
# ─────────────────────────────────────────────
folder_path = "prose_docs"
LLM_MODEL = "qwen2.5:3b"

# Seuil de pertinence cosinus : en dessous → hors-domaine ou sources trop faibles
# Distance cosinus ChromaDB : 0 = identique, 1 = totalement différent
# On rejette si la meilleure source dépasse ce seuil (score < 40%)
RELEVANCE_THRESHOLD = 0.60   # distance max acceptable (= pertinence ≥ 40%)
# Si toutes les sources sont sous ce score, on refuse de répondre pour éviter les hallucinations
MIN_CONFIDENCE_SCORE = 40.0  # en pourcentage

# ─────────────────────────────────────────────
#  Extraction du contenu PDF
# ─────────────────────────────────────────────
def extract_full_pdf_content(file_path):
    # 1. Extraction avec pdfplumber (texte + tableaux)
    pdfplumber_text = ""
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            txt = page.extract_text()
            if txt:
                pdfplumber_text += txt + "\n"
            tables = page.extract_tables()
            for table in tables:
                pdfplumber_text += "\n[TABLEAU]\n"
                for row in table:
                    row_clean = [str(cell).replace('\n', ' ') if cell else "" for cell in row]
                    pdfplumber_text += " | ".join(row_clean) + "\n"
                pdfplumber_text += "\n"

    # 2. OCR des images
    ocr_text = ""
    doc = fitz.open(file_path)
    for page_num in range(len(doc)):
        images = doc.get_page_images(page_num)
        for idx, img in enumerate(images):
            xref = img[0]
            base_img = doc.extract_image(xref)
            img_bytes = base_img["image"]
            image = Image.open(io.BytesIO(img_bytes))
            page_ocr = pytesseract.image_to_string(image, lang='fra')
            if page_ocr.strip():
                ocr_text += f"\n[IMAGE {idx+1}]\n{page_ocr}\n"
    doc.close()

    full_text = pdfplumber_text + "\n" + ocr_text
    return full_text


documents = []

for filename in os.listdir(folder_path):
    if filename.endswith(".pdf"):
        file_path = os.path.join(folder_path, filename)
        print(f"Traitement de {filename}...")
        content = extract_full_pdf_content(file_path)
        documents.append({
            "doc_id":  filename,
            "title":   filename.replace(".pdf", ""),
            "content": content,
            "source":  "pdf"
        })

# ─────────────────────────────────────────────
#  Construction du DataFrame
# ─────────────────────────────────────────────
df = pd.DataFrame(documents)
print(f"Total documents chargés : {len(df)}")
print(df["source"].value_counts())

# ─────────────────────────────────────────────
#  Nettoyage du texte
# ─────────────────────────────────────────────
def clean_pdf_text(text):
    if not isinstance(text, str) or pd.isna(text):
        return ""
    text = text.replace("\n", " ").replace("\r", " ")
    text = re.sub(r'Page \d+ of \d+', '', text)
    text = re.sub(r'Page \d+', '', text)
    text = re.sub(r'PROSE Documentation.*?\d{4}', '', text)
    text = re.sub(r'Confidentiel|Confidentielle|Draft', '', text, flags=re.IGNORECASE)
    text = re.sub(r'[#\*\_\\=\~]+', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

df["content"] = df["content"].apply(clean_pdf_text)
df = df.dropna(subset=["content"])
df = df[df["content"].str.len() > 50]
print(f"{len(df)} PDFs nettoyés")
print(df["content"][0])

df = df
print(f"Total : {len(df)} documents nettoyés")

# ─────────────────────────────────────────────
#  Découpage en chunks
# ─────────────────────────────────────────────
tokenizer = tiktoken.get_encoding("cl100k_base")
def tiktoken_len(text):
    return len(tokenizer.encode(text))

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    length_function=tiktoken_len,
    separators=["\n\n", "\n", " ", ""]
)

all_chunks = []
for _, row in df.iterrows():
    chunks = text_splitter.split_text(row["content"])
    for i, chunk in enumerate(chunks):
        all_chunks.append({
            "chunk_id": f"{row['doc_id']}_chunk{i}",
            "title": row["title"],
            "chunk": chunk
        })

chunks_df = pd.DataFrame(all_chunks)
print(f"{len(chunks_df)} chunks prêts pour ChromaDB (500 tokens, overlap 50)")

# ─────────────────────────────────────────────
#  Indexation ChromaDB
# ─────────────────────────────────────────────
from sentence_transformers import SentenceTransformer
import chromadb

model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

client = chromadb.PersistentClient(path="./chroma_db")
collection_name = "prose_docs"

collection = client.get_or_create_collection(
    name=collection_name,
    metadata={"hnsw:space": "cosine"}
)

if collection.count() > 0:
    need_index = False
    print(f"Collection '{collection_name}' existe déjà avec {collection.count()} chunks. Pas de réindexation.")
else:
    need_index = True

if need_index:
    texts = chunks_df["chunk"].tolist()
    ids = chunks_df["chunk_id"].tolist()
    metadatas = [{"title": row["title"], "doc_id": row["chunk_id"].split("_chunk")[0]} for _, row in chunks_df.iterrows()]
    print("Génération des embeddings...")
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=32)
    collection.add(documents=texts, embeddings=embeddings.tolist(), ids=ids, metadatas=metadatas)
    print(f"{collection.count()} chunks stockés dans ChromaDB")
else:
    print("Utilisation de l'index existant.")

# ─────────────────────────────────────────────
#  Configuration du modèle LLM
# ─────────────────────────────────────────────
def setup_model():
    try:
        response = ollama.chat(model=LLM_MODEL, messages=[{"role": "user", "content": "Test"}], stream=False)
        print("Modèle Qwen chargé avec succès.")
    except Exception as e:
        print(f"Erreur de connexion à Ollama : {e}")

# ─────────────────────────────────────────────
#  Détection hors-domaine + anti-hallucination
# ─────────────────────────────────────────────
def is_out_of_scope(distances: list[float]) -> bool:
    """
    Retourne True si TOUTES les sources trouvées sont trop loin sémantiquement.
    Cela indique que la question est hors du domaine couvert par la documentation.
    Distance cosinus ChromaDB : 0 = parfait, 1 = aucun lien.
    """
    if not distances:
        return True
    best_distance = min(distances)
    best_score = (1 - best_distance) * 100
    return best_score < MIN_CONFIDENCE_SCORE

def filter_weak_sources(chunks, metadatas, distances):
    """
    Filtre les sources dont le score de pertinence est trop faible.
    Garde uniquement les sources fiables pour éviter que le LLM hallucine
    à partir de contexte non pertinent.
    """
    filtered = [
        (c, m, d) for c, m, d in zip(chunks, metadatas, distances)
        if (1 - d) * 100 >= MIN_CONFIDENCE_SCORE
    ]
    if not filtered:
        return [], [], []
    c_f, m_f, d_f = zip(*filtered)
    return list(c_f), list(m_f), list(d_f)

# ─────────────────────────────────────────────
#  Fonctions RAG
# ─────────────────────────────────────────────
def get_relevant_chunks(question, n_results=3):
    question_embedding = model.encode([question])
    results = collection.query(
        query_embeddings=question_embedding.tolist(),
        n_results=n_results,
        include=["documents", "metadatas", "distances"]
    )
    return (
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    )


def generate_answer_stream(question, chunks, metadatas, history):
    """
    Génère la réponse en streaming et yield chaque token au fur et à mesure.
    Utilise un prompt strict pour empêcher les hallucinations.
    """
    context = ""
    for i, (chunk, metadata) in enumerate(zip(chunks, metadatas)):
        score = round((1 - 0) * 100, 1)  # on a déjà filtré, toutes sont valides
        context += f"\n--- Source {i+1} : {metadata['title']} ---\n{chunk}\n"

    # ── Prompt anti-hallucination renforcé ──────────────────────────────────
    system_prompt = """Tu es PROSE, un assistant documentaire spécialisé. Ton rôle est UNIQUEMENT de répondre à des questions en te basant sur la documentation fournie.

RÈGLES STRICTES À RESPECTER :
1. Tu ne réponds QU'avec les informations présentes dans les sources fournies ci-dessous.
2. Si une information n'est PAS dans les sources, tu dois dire explicitement : "Cette information ne figure pas dans la documentation disponible."
3. Tu n'inventes AUCUNE information, même si tu la connais par ailleurs.
4. Tu cites toujours la source (ex: "Selon [nom du document]...").
5. Tu réponds en français, de façon claire et concise.
6. Tu n'extrapoles pas au-delà de ce qui est écrit dans les sources.

En cas de doute : mieux vaut admettre l'absence d'information que d'inventer."""

    messages = [{"role": "system", "content": system_prompt}]

    # Historique des 3 derniers échanges
    for h in history[-3:]:
        messages.append({"role": "user", "content": h["question"]})
        messages.append({"role": "assistant", "content": h["answer"]})

    # Question + contexte documentaire
    user_message = (
        f"Voici les extraits de documentation disponibles :\n{context}\n\n"
        f"Question : {question}\n\n"
        f"Réponds UNIQUEMENT en te basant sur ces extraits. "
        f"Si la réponse n'y figure pas, dis-le clairement."
    )
    messages.append({"role": "user", "content": user_message})

    stream = ollama.chat(model=LLM_MODEL, messages=messages, stream=True)
    full_response = ""
    for chunk in stream:
        content = chunk['message']['content']
        full_response += content
        yield content

    return full_response


def generate_answer_blocking(question, chunks, metadatas, history):
    """Version bloquante (non-streaming) pour la route HTML classique."""
    full = ""
    for token in generate_answer_stream(question, chunks, metadatas, history):
        full += token
    return full


def ask_prose(question, history):
    """Orchestre RAG + vérification hors-domaine + génération bloquante."""
    print(f"\nQuestion : {question}")
    chunks, metadatas, distances = get_relevant_chunks(question)

    # ── Détection hors-domaine ───────────────────────────────────────────────
    if is_out_of_scope(distances):
        best_score = round((1 - min(distances)) * 100, 1) if distances else 0
        print(f"Question hors-domaine détectée (meilleur score : {best_score}%)")
        hors_domaine_msg = (
            "Cette question ne concerne pas la documentation PROSE disponible. "
            "Je suis uniquement en mesure de répondre aux questions relatives aux documents indexés. "
            f"(Pertinence maximale trouvée : {best_score}%)"
        )
        return hors_domaine_msg, [], []

    # ── Filtrage des sources faibles ─────────────────────────────────────────
    chunks, metadatas, distances = filter_weak_sources(chunks, metadatas, distances)
    if not chunks:
        return (
            "Aucune source suffisamment pertinente n'a été trouvée pour répondre à cette question avec fiabilité.",
            [], []
        )

    print("\nSources retenues :")
    for i, (meta, dist) in enumerate(zip(metadatas, distances)):
        print(f"  {i+1}. {meta['title']} (pertinence: {round((1-dist)*100,1)}%)")

    answer = generate_answer_blocking(question, chunks, metadatas, history)
    return answer, metadatas, distances


# ─────────────────────────────────────────────
#  Serveur Flask (API + interface web)
# ─────────────────────────────────────────────
app = Flask(__name__, static_folder="static", template_folder="static")
app.secret_key = os.environ.get("PROSE_SECRET_KEY", "prose-dev-secret")
CORS(app)

conversation_history = []

@app.route("/", methods=["GET", "POST"])
def index():
    theme = session.get("theme", "auto")
    if request.method == "POST":
        question = request.form.get("question", "").strip()
        if question:
            try:
                answer, metadatas, distances = ask_prose(question, conversation_history)
                sources = [
                    {"titre": meta["title"], "pertinence": round((1 - dist) * 100, 1)}
                    for meta, dist in zip(metadatas, distances)
                ]
                conversation_history.append({
                    "question": question,
                    "answer": answer,
                    "sources": sources,
                    "time": datetime.now().strftime("%H:%M")
                })
            except Exception as e:
                conversation_history.append({
                    "question": question,
                    "answer": f"Erreur : {str(e)}",
                    "sources": [],
                    "time": datetime.now().strftime("%H:%M")
                })

    last_sources = conversation_history[-1].get("sources") if conversation_history else None
    return render_template("index.html", history=conversation_history, last_sources=last_sources, theme=theme)


@app.route("/reset", methods=["POST"])
def reset():
    conversation_history.clear()
    return redirect("/")


@app.route("/theme/<mode>", methods=["GET"])
def set_theme(mode: str):
    if mode not in ("auto", "light", "dark"):
        mode = "auto"
    session["theme"] = mode
    return redirect(request.referrer or "/")


@app.route("/<path:filename>")
def static_files(filename):
    return send_from_directory("static", filename)


# ─────────────────────────────────────────────
#  API /api/chat  — streaming SSE
# ─────────────────────────────────────────────
@app.route("/api/chat", methods=["POST"])
def chat():
    """
    Route principale pour le frontend JavaScript.
    Renvoie les tokens en Server-Sent Events (SSE) au fur et à mesure,
    puis envoie un événement final JSON avec les sources.
    
    Le frontend doit utiliser l'API EventSource ou fetch() avec ReadableStream.
    Format SSE :
        data: <token>\n\n          → token de texte
        data: [SOURCES]<json>\n\n  → sources (dernier événement)
        data: [DONE]\n\n           → signal de fin
        data: [ERROR]<msg>\n\n     → erreur
        data: [OOD]<msg>\n\n       → hors-domaine (out of domain)
    """
    data = request.get_json()
    question = data.get("question", "").strip()
    if not question:
        return jsonify({"erreur": "La question est vide."}), 400

    def generate():
        try:
            chunks, metadatas, distances = get_relevant_chunks(question)

            # Détection hors-domaine
            if is_out_of_scope(distances):
                best_score = round((1 - min(distances)) * 100, 1) if distances else 0
                msg = (
                    f"Cette question ne concerne pas la documentation PROSE disponible. "
                    f"Je réponds uniquement aux questions liées aux documents indexés. "
                    f"(Pertinence maximale : {best_score}%)"
                )
                yield f"data: [OOD]{msg}\n\n"
                conversation_history.append({
                    "question": question,
                    "answer": msg,
                    "sources": [],
                    "time": datetime.now().strftime("%H:%M")
                })
                return

            # Filtrage sources faibles
            chunks_f, metadatas_f, distances_f = filter_weak_sources(chunks, metadatas, distances)
            if not chunks_f:
                msg = "Aucune source suffisamment pertinente trouvée pour répondre avec fiabilité."
                yield f"data: [OOD]{msg}\n\n"
                conversation_history.append({
                    "question": question,
                    "answer": msg,
                    "sources": [],
                    "time": datetime.now().strftime("%H:%M")
                })
                return

            # Streaming token par token
            full_response = ""
            for token in generate_answer_stream(question, chunks_f, metadatas_f, conversation_history):
                full_response += token
                # Escape les retours à la ligne pour le format SSE
                safe_token = token.replace("\n", "\\n")
                yield f"data: {safe_token}\n\n"

            # Sources finales
            sources = [
                {"titre": meta["title"], "pertinence": round((1 - dist) * 100, 1)}
                for meta, dist in zip(metadatas_f, distances_f)
            ]
            yield f"data: [SOURCES]{json.dumps(sources, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

            # Sauvegarde dans l'historique
            conversation_history.append({
                "question": question,
                "answer": full_response,
                "sources": sources,
                "time": datetime.now().strftime("%H:%M")
            })

        except Exception as e:
            yield f"data: [ERROR]{str(e)}\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",   # désactive le buffering Nginx si présent
        }
    )


@app.route("/api/reinitialiser", methods=["POST"])
def reinitialiser():
    conversation_history.clear()
    return jsonify({"message": "Historique de conversation réinitialisé."})


if __name__ == "__main__":
    setup_model()
    app.run(debug=True, host="0.0.0.0", port=5000, threaded=True)
