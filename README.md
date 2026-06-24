# 🧠 PROSE AI — Assistant Documentaire Intelligent

PROSE AI est une application de chatbot RAG (**Retrieval-Augmented Generation**) performante, conçue pour transformer vos documents PDF internes en une base de connaissances interactive et interrogeable en temps réel. Elle combine l'extraction de documents, l'OCR de pointe, une base de données vectorielle locale et un grand modèle de langage (LLM) exécuté localement pour garantir la confidentialité totale de vos données.

---

## 📖 Sommaire
1. [✨ Caractéristiques Principales](#-caractéristiques-principales)
2. [🏗️ Architecture & Pipeline RAG](#%EF%B8%8F-architecture--pipeline-rag)
3. [📁 Structure du Projet](#-structure-du-projet)
4. [⚙️ Prérequis et Configuration](#%EF%B8%8F-prérequis-et-configuration)
5. [🚀 Guide d'Installation Rapide](#-guide-dinstallation-rapide)
6. [💻 Lancement du Système](#-lancement-du-système)
7. [🔌 Points d'Accès de l'API REST](#-points-daccès-de-lapi-rest)
8. [🐛 Résolution des Problèmes Fréquents](#-résolution-des-problèmes-fréquents)
9. [🔐 Licence & Confidentialité](#-licence--confidentialité)

---

## ✨ Caractéristiques Principales

*   **Extraction de Texte Hybride & OCR** : Extraction avancée des textes et tableaux des PDFs via `pdfplumber`. Si les documents contiennent des scans ou des schémas, le module utilise `PyMuPDF` et `Tesseract OCR` (configuré en français) pour numériser automatiquement les images embarquées.
*   **Segmentation Contextuelle (Chunking)** : Découpage intelligent du texte par jetons (`tiktoken` avec l'encodage `cl100k_base` de OpenAI) via `RecursiveCharacterTextSplitter` (fragments de 500 jetons avec 50 jetons de chevauchement) pour préserver le contexte des phrases.
*   **Vectorisation Multilingue Haute Fidélité** : Stockage et indexation des vecteurs sémantiques dans **ChromaDB** à l'aide du modèle d'embeddings multilingues `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.
*   **Anti-Hallucination & Détection Hors-Domaine** :
    *   **Vérification de portée** : Calcule le score de pertinence cosinus de la question par rapport aux documents. Si la similarité est trop faible (pertinence < 40%), le système refuse poliment de répondre pour éviter toute invention sémantique.
    *   **Filtrage des sources faibles** : Les fragments n'atteignant pas le seuil de pertinence minimal sont automatiquement écartés du contexte fourni au modèle.
*   **Génération Fluide en Streaming (SSE)** : Les réponses sont générées en temps réel via l'API de streaming Server-Sent Events (SSE), alimentée par **Ollama** et le modèle performant `qwen2.5:3b`.
*   **Interface Web Premium No-JS** : Une interface utilisateur soignée, réactive et ergonomique, utilisant du HTML sémantique et du CSS pur servi par **Flask**. Elle intègre :
    *   Un gestionnaire de thèmes (Sombre, Clair, Automatique).
    *   Un volet de visualisation des sources consultées avec jauge de score de pertinence.
    *   Un bouton de réinitialisation instantanée de la session de chat.

---

## 🏗️ Architecture & Pipeline RAG

Le système s'articule autour d'un flux de données bidirectionnel (Ingestion et Requêtage) entièrement hébergé en local :

```mermaid
flowchart TD
    subgraph Ingestion des documents
        A[Dossier prose_docs] -->|Fichiers PDF| B[pdfplumber : Texte & Tableaux]
        A -->|Images embarquées| C[PyMuPDF + Tesseract OCR]
        B --> D[Nettoyage Regex & Normalisation]
        C --> D
        D --> E[RecursiveCharacterTextSplitter : Chunks de 500 tokens]
        E --> F[Modèle d'embedding : paraphrase-multilingual]
        F --> G[(Base Vectorielle ChromaDB)]
    end

    subgraph Pipeline de Requêtage RAG
        H[Question Utilisateur] --> I[Modèle d'embedding]
        I --> J[Recherche sémantique ChromaDB]
        J --> K{Similarité > 40% ?}
        K -->|Non| L[Message : Hors-domaine détecté]
        K -->|Oui| M[Filtrage des sources faibles & Compilation du Prompt]
        M --> N[Ollama : LLM qwen2.5:3b]
        N --> O[Streaming SSE / Réponse Web Flask]
    end
```

---

## 📁 Structure du Projet

```text
prose/
├── static/
│   ├── index.html         # Template Jinja2 de l'interface de chat
│   └── style.css          # Design moderne (glassmorphism, variables HSL, responsive)
├── prose_docs/            # Répertoire contenant vos fichiers PDF (à créer)
├── chroma_db/             # Base de données vectorielle ChromaDB (générée automatiquement)
├── app.py                 # Serveur Flask principal et logique de traitement RAG
├── requirements.txt       # Liste des dépendances Python requises
├── .gitignore             # Configuration d'exclusion de fichiers pour Git
└── README.md              # Documentation du projet (ce fichier)
```

---

## ⚙️ Prérequis et Configuration

### Logiciels requis
1. **Python 3.10 ou supérieur** : Téléchargeable sur [python.org](https://www.python.org/).
2. **Ollama** : Pour exécuter le LLM en local. Installez-le depuis [ollama.com](https://ollama.com/).
3. **Tesseract OCR** : Nécessaire pour la lecture des textes dans les images.
   * *Windows* : Installez Tesseract depuis [UB-Mannheim](https://github.com/UB-Mannheim/tesseract/wiki) et notez le chemin d'installation (par exemple `C:\Program Files\Tesseract-OCR\tesseract.exe`).

### Téléchargement du modèle de langage
Avant de démarrer le projet, téléchargez le modèle `qwen2.5:3b` dans Ollama :
```bash
ollama pull qwen2.5:3b
```

---

## 🚀 Guide d'Installation Rapide

### 1. Cloner le projet et naviguer dans le dossier
```bash
git clone https://github.com/Aya-dev-creator/Chatbot-PROSEAI.git
cd Chatbot-PROSEAI
```

### 2. Configurer l'environnement virtuel Python
```bash
# Créer l'environnement
python -m venv .venv

# Activer l'environnement
# Sur Windows :
.venv\Scripts\activate
# Sur Linux / macOS :
source .venv/bin/activate
```

### 3. Installer les dépendances Python
```bash
pip install -r requirements.txt
```

### 4. Configurer le chemin de Tesseract OCR
Ouvrez le fichier [app.py](file:///c:/Users/PC/Desktop/prose/app.py) et vérifiez à la ligne 11 que le chemin correspond à votre installation locale de Tesseract :
```python
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
```

### 5. Ajouter vos documents de référence
Créez un répertoire nommé `prose_docs/` à la racine du projet, puis déposez-y vos documents PDF :
```bash
mkdir prose_docs
```

---

## 💻 Lancement du Système

### 1. S'assurer qu'Ollama est en cours d'exécution
Démarrez le service Ollama dans votre terminal ou lancez l'application de bureau :
```bash
ollama serve
```

### 2. Lancer l'application Flask
Exécutez le script principal pour lancer l'ingestion des documents et démarrer le serveur :
```bash
python app.py
```
> [!NOTE]
> Au tout premier démarrage, le système va lire l'intégralité des documents du dossier `prose_docs/`, générer les embeddings sémantiques et créer l'index dans `chroma_db/`. Cette opération peut prendre quelques minutes selon la taille de vos PDFs. Les démarrages ultérieurs seront instantanés.

### 3. Accéder à l'interface graphique
Une fois le message `Running on http://127.0.0.1:5000` affiché, ouvrez votre navigateur et accédez à :
```
http://localhost:5000
```

---

## 🔌 Points d'Accès de l'API REST

L'application expose des endpoints REST pour une intégration tierce ou un client JavaScript externe.

### 1. Envoyer une question (SSE Streaming)
*   **URL** : `/api/chat`
*   **Méthode** : `POST`
*   **Format de la requête** : JSON
    ```json
    {
      "question": "Quelle est la procédure pour réinitialiser le système ?"
    }
    ```
*   **Format de la réponse** : Flux SSE (`text/event-stream`).
    *   Les jetons de texte sont envoyés sous le préfixe `data: <token>`.
    *   L'événement final contenant les sources est structuré ainsi : `data: [SOURCES]{...}`.
    *   La fin du flux est signalée par `data: [DONE]`.

### 2. Réinitialiser la conversation
*   **URL** : `/api/reinitialiser`
*   **Méthode** : `POST`
*   **Réponse** :
    ```json
    {
      "message": "Historique de conversation réinitialisé."
    }
    ```

---

## 🐛 Résolution des Problèmes Fréquents

| Symptôme | Cause probable | Solution |
| :--- | :--- | :--- |
| `Erreur de connexion à Ollama` | Le service Ollama n'est pas lancé ou le modèle n'a pas été récupéré. | Lancez `ollama serve` dans un terminal et exécutez `ollama pull qwen2.5:3b`. |
| `TesseractNotFoundError` | Le chemin vers l'exécutable Tesseract configuré dans `app.py` est incorrect. | Vérifiez votre installation de Tesseract et corrigez la variable `tesseract_cmd` dans `app.py`. |
| `FileNotFoundError: [Errno 2] No such file or directory: 'prose_docs'` | Le dossier des documents sources est manquant. | Créez un dossier nommé `prose_docs` à la racine et déposez-y au moins un document PDF. |
| Réponse du bot : "Cette question ne concerne pas la documentation..." | La question posée est trop éloignée du sujet des documents ou le seuil de pertinence n'est pas atteint. | Assurez-vous que vos PDFs contiennent les informations recherchées. Vous pouvez ajuster le seuil de similarité `RELEVANCE_THRESHOLD` dans `app.py`. |

---

## 🔐 Licence & Confidentialité

*   **Confidentialité** : Ce système fonctionne à 100% hors-ligne. Aucun texte, embedding ou question n'est envoyé à des serveurs tiers ou des API externes.
*   **Licence** : Usage interne — Documentation PROSE. Tous droits réservés.
