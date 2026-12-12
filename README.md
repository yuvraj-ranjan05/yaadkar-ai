# Ira AI

An AI tutor built from a student's own study material for the Edvinci AI
Hackathon 2026 (PS-01). Ira is a Vedic name linked to speech and knowledge.

Many students do not fail because notes are unavailable. They fail because
they read passively, cannot find the important part again, and forget it
before the exam. Ira turns pasted or uploaded notes into a study loop:

1. understand the material in small pieces,
2. ask questions and see the exact source passages,
3. practise active recall instead of rereading,
4. check a written answer, and
5. revise on a spaced schedule before the exam.

## How AI is used

- **In-browser semantic AI:** `all-MiniLM-L6-v2`, loaded with
  Transformers.js, creates embeddings for note chunks and questions. This
  powers meaning-based retrieval and answer-similarity checking. No API key
  is needed for this mode and the notes stay in the browser.
- **Transparent fallback:** if the model cannot download or the device is
  too slow, a local TF-IDF retriever keeps search working. The interface
  labels which engine answered; it never pretends the fallback is an LLM.
- **Optional generative tutor:** a student may paste their own Gemini API
  key for a from-zero explanation grounded in retrieved passages. The key
  is kept only in page memory, is sent directly to Google, and is never
  committed or stored by this project.
- **When AI is wrong:** answers show source passages and a confidence
  signal, weak matches are called out, and generated explanations are
  instructed to use only the supplied notes and say when the notes do not
  contain the answer.

## Run locally

No build step is required.

```bash
python3 -m http.server 8000
```

Then open `http://localhost:8000`.

Run the study-engine tests with:

```bash
node --test
```

## AI coding assistant disclosure

This project was built during the hackathon window with Muse, an AI coding
assistant, helping with implementation, debugging, tests and documentation.
The problem choice and product direction are Yuvraj Ranjan's. No earlier
prototype code was reused.

## Libraries and services

- Transformers.js (`@huggingface/transformers`) from jsDelivr
- `Xenova/all-MiniLM-L6-v2` model (q8) from Hugging Face
- Mozilla PDF.js for text-based PDF notes (scanned PDFs still need OCR)
- Optional Google Gemini API, only with the user's own key
- Otherwise plain HTML, CSS and JavaScript
