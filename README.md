# Gemini + Pinecone PDF RAG

A simple PDF-based Retrieval-Augmented Generation (RAG) project using Gemini and Pinecone.

## Features

- Load PDF documents
- Split documents into smaller chunks
- Generate embeddings using Gemini
- Store embeddings in Pinecone
- Retrieve relevant information using similarity search
- Generate answers using Gemini

## Tech Stack

- Node.js
- JavaScript
- Google Gemini API
- Pinecone
- LangChain.js

## Project Structure

```text
Rag_PineCone/
├── indexing.js
├── query.js
├── Node.pdf
├── package.json
├── package-lock.json
├── .env.example
├── .gitignore
└── README.md
```

## Installation

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
```

Go to the project directory:

```bash
cd gemini-pinecone-pdf-rag
```

Install dependencies:

```bash
npm install
```

## Environment Variables

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
PINECONE_API_KEY=your_pinecone_api_key
PINECONE_INDEX_NAME=your_pinecone_index_name
```

Make sure your Pinecone index uses 768 dimensions and cosine metric.

## Run the Project

### 1. Index PDF

```bash
node indexing.js
```

This loads the PDF, creates chunks, generates embeddings, and stores them in Pinecone.

### 2. Ask Questions

```bash
node query.js
```

Ask questions about your indexed PDF through the terminal.

Type `exit` to quit.

## How It Works

1. Load the PDF document.
2. Split the document into smaller chunks.
3. Generate embeddings using Gemini.
4. Store the vectors in Pinecone.
5. Convert the user's question into an embedding.
6. Retrieve relevant chunks from Pinecone.
7. Send the retrieved context to Gemini.
8. Generate an answer based on the document.