import { cosineSimilarity, tfidfSearch } from "./study-engine.js";

// A real embedding model runs in the student's browser. This matters for a
// hackathon demo and for the student: no server, no API key, and private
// notes never leave the device in the default mode.
// Xenova build on purpose: it ships onnx/model_quantized.onnx, the q8 file
// Transformers.js asks for. The onnx-community build has no q8 file, so the
// model request 404s and loading hangs at "100%".
const MODEL_ID = "Xenova/all-MiniLM-L6-v2";
let extractorPromise = null;

// A model that downloads but never starts (seen in a cloud browser, stuck at
// "100%") must not hang the whole app. Every model step gets a deadline, and
// the caller falls back to the labelled TF-IDF engine instead.
function withTimeout(promise, milliseconds, label) {
  let timer;
  const deadline = new Promise((_, reject) => {
    timer = setTimeout(
      () => reject(new Error(`${label} timed out after ${Math.round(milliseconds / 1000)} seconds`)),
      milliseconds,
    );
  });
  return Promise.race([promise, deadline]).finally(() => clearTimeout(timer));
}

export async function loadEmbeddingModel(onProgress = () => {}) {
  if (!extractorPromise) {
    extractorPromise = (async () => {
      const { pipeline } = await import(
        "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4/+esm"
      );
      return pipeline("feature-extraction", MODEL_ID, {
        // WASM on purpose: MiniLM is small, and WebGPU shader compilation
        // can hang in some browsers even after the download reaches 100%.
        device: "wasm",
        dtype: "q8",
        progress_callback: (event) => {
          if (event?.status === "progress" && Number.isFinite(event.progress)) {
            onProgress(Math.round(event.progress));
          }
        },
      });
    })();
  }
  try {
    return await withTimeout(extractorPromise, 90000, "MiniLM model loading");
  } catch (error) {
    extractorPromise = null; // let a later attempt retry cleanly
    throw error;
  }
}

export async function embedTexts(texts, onProgress) {
  const extractor = await loadEmbeddingModel(onProgress);
  const output = await withTimeout(
    extractor(texts, { pooling: "mean", normalize: true }),
    30000,
    "MiniLM embedding",
  );
  return output.tolist();
}

/**
 * Retrieve by meaning when MiniLM is available. If the model download is
 * blocked or too slow, return TF-IDF results and say so in `engine` instead
 * of silently pretending an LLM answered.
 */
export async function retrieve(question, chunks, vectors, limit = 3) {
  if (vectors?.length === chunks.length) {
    try {
      const [questionVector] = await embedTexts([question]);
      const results = chunks
        .map((chunk, index) => ({
          ...chunk,
          score: cosineSimilarity(questionVector, vectors[index]),
        }))
        .sort((a, b) => b.score - a.score)
        .slice(0, limit);
      return { engine: "MiniLM semantic AI", results };
    } catch {
      // Fall through to the labelled offline engine.
    }
  }
  return { engine: "Offline TF-IDF fallback", results: tfidfSearch(question, chunks, limit) };
}

export async function semanticSimilarity(answer, source) {
  const [answerVector, sourceVector] = await embedTexts([answer, source]);
  return cosineSimilarity(answerVector, sourceVector);
}

/**
 * Optional generative explanation with the student's own Gemini key.
 * The key is passed in from a password field, kept only in page memory by
 * app.js, and sent directly to Google in a header (never in a URL or repo).
 */
export async function explainWithGemini({ apiKey, question, passages, language }) {
  const sources = passages
    .map((passage) => `[Source ${passage.id}] ${passage.text}`)
    .join("\n\n");
  const prompt = `You are a patient tutor for a student who may be starting from zero.
Answer in ${language}. Use ONLY the source passages below. If they do not contain
the answer, say that clearly instead of guessing. Structure the reply as:
1. Simple meaning
2. Step-by-step explanation, defining every technical word
3. One small example from the notes
4. One check question, without giving its answer
Cite passages like [Source 2]. Do not write a ready-made assignment answer.

Student question: ${question}

${sources}`;

  const response = await fetch(
    "https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent",
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "x-goog-api-key": apiKey,
      },
      body: JSON.stringify({
        contents: [{ parts: [{ text: prompt }] }],
        generationConfig: { temperature: 0.25 },
      }),
    },
  );

  if (!response.ok) {
    throw new Error(`Gemini request failed (${response.status}). Check the key and try again.`);
  }
  const data = await response.json();
  const text = data?.candidates?.[0]?.content?.parts
    ?.map((part) => part.text ?? "")
    .join("")
    .trim();
  if (!text) throw new Error("Gemini returned no explanation.");
  return text;
}
