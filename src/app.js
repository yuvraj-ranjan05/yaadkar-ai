import {
  buildQuiz,
  chunkText,
  cleanText,
  extractiveSummary,
  keyConcepts,
  keywordCoverage,
  localISODate,
  revisionPlan,
} from "./study-engine.js";
import { embedTexts, explainWithGemini, retrieve, semanticSimilarity } from "./ai.js";

const $ = (id) => document.getElementById(id);
const state = { text: "", chunks: [], vectors: null, quiz: [], concepts: [] };

const sampleNotes = `Photosynthesis is the process by which green plants make glucose from carbon dioxide and water. Chlorophyll in the leaves absorbs sunlight, and the light energy drives the chemical reaction. Oxygen is released during photosynthesis, while glucose stores chemical energy for the plant. The rate of photosynthesis changes with light intensity, carbon dioxide concentration and temperature.

Respiration releases energy from glucose inside cells. Aerobic respiration uses oxygen and produces carbon dioxide and water. The energy released by respiration is stored temporarily as ATP, which cells spend on movement, growth and active transport. Mitochondria are the main site of aerobic respiration in eukaryotic cells.

Enzymes are biological catalysts that speed up reactions without being used up. Each enzyme has an active site whose shape fits a particular substrate. Temperature and pH change enzyme activity, and a denatured enzyme loses the shape of its active site. Digestion, respiration and photosynthesis all depend on enzymes.`;

function escapeHTML(value) {
  return String(value).replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[ch]);
}

function setStatus(message) {
  $("status").textContent = message;
}

function renderStats() {
  const words = state.text.split(/\s+/).filter(Boolean).length;
  $("stats").innerHTML = [
    [words, "words in your notes"],
    [state.chunks.length, "citable passages"],
    [state.concepts.length, "key concepts"],
    [state.vectors ? "MiniLM" : "TF-IDF", state.vectors ? "semantic AI ready" : "offline fallback"],
  ].map(([value, label]) => `<div class="stat"><strong>${value}</strong><span>${label}</span></div>`).join("");
}

function renderWorkspace() {
  renderStats();
  $("concepts").innerHTML = state.concepts
    .map(({ term }) => `<span class="chip">${escapeHTML(term)}</span>`).join("");
  $("summary").innerHTML = extractiveSummary(state.text)
    .map((sentence) => `<li>${escapeHTML(sentence)}</li>`).join("");

  $("quiz").innerHTML = state.quiz.map((question, qIndex) => `
    <div class="question" data-question="${qIndex}">
      <strong>${qIndex + 1}. ${escapeHTML(question.prompt)}</strong>
      <div class="options">
        ${question.options.map((option) => `
          <label><input type="radio" name="q${qIndex}" value="${escapeHTML(option)}">
          ${escapeHTML(option)}</label>`).join("")}
      </div>
      <p class="hint feedback"></p>
    </div>`).join("") || "<p>Add a little more material to generate a quiz.</p>";
  $("score").textContent = "";

  const first = state.concepts[0]?.term ?? "the main idea";
  $("teachPrompt").textContent = `Without looking above, explain “${first}” and why it matters.`;

  const today = localISODate();
  const plan = revisionPlan(today, $("examDate").value, $("minutes").value);
  $("plan").innerHTML = plan.map((item) => `
    <article><time>${item.date}</time><h3>${item.minutes} minutes</h3>
    <p>${escapeHTML(item.task)}</p></article>`).join("")
    || "<p>Choose a future exam date to build the plan.</p>";

  $("workspace").classList.remove("hidden");
  $("workspace").scrollIntoView({ behavior: "smooth", block: "start" });
}

async function buildTutor() {
  state.text = cleanText($("notes").value);
  if (state.text.split(/\s+/).length < 60) {
    setStatus("Please add at least about 60 words, or use the sample notes.");
    return;
  }
  $("buildBtn").disabled = true;
  state.chunks = chunkText(state.text);
  state.concepts = keyConcepts(state.text);
  state.quiz = buildQuiz(state.text);
  state.vectors = null;
  // Show the study loop immediately on the labelled TF-IDF engine, then
  // upgrade to MiniLM in the background. A slow model download should
  // never leave a student staring at a percentage.
  renderWorkspace();
  setStatus("Your tutor is ready below. Loading the in-browser MiniLM model in the background…");

  try {
    state.vectors = await embedTexts(
      state.chunks.map((chunk) => chunk.text),
      (percent) => setStatus(percent >= 100
        ? "MiniLM downloaded. Starting it in your browser…"
        : `Your tutor is ready below. Downloading semantic AI model… ${percent}%`),
    );
    renderStats();
    setStatus("MiniLM semantic AI is ready. Your notes stayed in this browser.");
  } catch (error) {
    const reason = /timed out/.test(error.message) ? "it timed out while starting" : "it could not load on this device or network";
    setStatus(`MiniLM is not active here because ${reason}, so the labelled offline TF-IDF engine is active. Everything below still works.`);
  } finally {
    $("buildBtn").disabled = false;
  }
}

async function askNotes() {
  const question = $("question").value.trim();
  if (!question) return;
  $("askBtn").disabled = true;
  $("answer").textContent = "Searching by meaning…";
  try {
    const { engine, results } = await retrieve(question, state.chunks, state.vectors);
    if (!results.length) {
      $("answer").className = "answer warning";
      $("answer").textContent = "I could not find this in your notes. Add the missing material instead of trusting a guess.";
      return;
    }
    const weak = engine.includes("MiniLM") && results[0].score < 0.22;
    let explanation = "";
    const apiKey = $("geminiKey").value.trim();
    if (apiKey && !weak) {
      explanation = await explainWithGemini({
        apiKey, question, passages: results, language: $("language").value,
      });
    }
    $("answer").className = `answer${weak ? " warning" : ""}`;
    $("answer").innerHTML = `
      <strong>${escapeHTML(engine)}</strong>
      ${weak ? "<p>This match is weak, so YaadPakka will not present it as a certain answer.</p>" : ""}
      ${explanation ? `<p>${escapeHTML(explanation)}</p>` : "<p>The strongest source passages are below. Add your own Gemini key above only if you want a generated from-zero explanation.</p>"}
      ${results.map((result) => `
        <div class="source"><b>Source ${result.id}</b> · match ${result.score.toFixed(2)}
        <p>${escapeHTML(result.text)}</p></div>`).join("")}`;
  } catch (error) {
    $("answer").className = "answer warning";
    $("answer").textContent = error.message;
  } finally {
    $("askBtn").disabled = false;
  }
}

function checkQuiz() {
  let score = 0;
  state.quiz.forEach((question, index) => {
    const chosen = document.querySelector(`input[name="q${index}"]:checked`);
    const box = document.querySelector(`[data-question="${index}"]`);
    const correct = chosen?.value === question.answer;
    if (correct) score += 1;
    box.classList.toggle("correct", correct);
    box.classList.toggle("wrong", !correct);
    box.querySelector(".feedback").textContent = correct
      ? "Correct. Say the full sentence aloud once to strengthen recall."
      : `Answer: ${question.answer}. Source: ${question.source}`;
  });
  $("score").textContent = `${score}/${state.quiz.length}`;
  localStorage.setItem("yaadpakka-last-score", `${score}/${state.quiz.length}`);
}

async function checkTeachBack() {
  const answer = $("teachAnswer").value.trim();
  if (!answer) return;
  $("teachBtn").disabled = true;
  const concept = state.concepts[0]?.term ?? "";
  const { results } = await retrieve(concept, state.chunks, state.vectors, 2);
  const source = results.map((result) => result.text).join(" ") || state.text;
  const coverage = keywordCoverage(answer, source);
  let meaning = null;
  if (state.vectors) {
    try { meaning = await semanticSimilarity(answer, source); } catch { meaning = null; }
  }
  const percent = Math.round(((meaning ?? coverage.score) * 0.65 + coverage.score * 0.35) * 100);
  $("teachResult").innerHTML = `
    <strong>Recall signal: ${Math.max(0, Math.min(100, percent))}%</strong>
    <p>You covered: ${escapeHTML(coverage.covered.join(", ") || "none of the key terms yet")}.</p>
    <p>Repair next: ${escapeHTML(coverage.missing.slice(0, 6).join(", ") || "nothing major")}.</p>
    <p class="hint">This is a study signal from meaning and key-term coverage, not an exam mark. Check the source before revising.</p>`;
  $("teachBtn").disabled = false;
}

$("sampleBtn").addEventListener("click", () => {
  $("notes").value = sampleNotes;
  setStatus("Sample biology notes loaded. Build the tutor to try the full loop.");
});
async function readPdf(file) {
  const pdfjs = await import(
    "https://cdn.jsdelivr.net/npm/pdfjs-dist@6.5.438/build/pdf.min.mjs"
  );
  pdfjs.GlobalWorkerOptions.workerSrc =
    "https://cdn.jsdelivr.net/npm/pdfjs-dist@6.5.438/build/pdf.worker.min.mjs";
  const pdf = await pdfjs.getDocument({ data: await file.arrayBuffer() }).promise;
  const pages = [];
  for (let number = 1; number <= pdf.numPages; number += 1) {
    const page = await pdf.getPage(number);
    const content = await page.getTextContent();
    pages.push(content.items.map((item) => item.str + (item.hasEOL ? "\n" : " ")).join(""));
  }
  return pages.join("\n\n");
}

$("fileInput").addEventListener("change", async (event) => {
  const [file] = event.target.files;
  if (!file) return;
  setStatus(`Reading ${file.name} in your browser…`);
  try {
    $("notes").value = file.type === "application/pdf" || file.name.toLowerCase().endsWith(".pdf")
      ? await readPdf(file)
      : await file.text();
    setStatus($("notes").value.trim()
      ? "Notes loaded. Build the tutor when ready."
      : "No text layer found. Scanned PDFs need OCR; please paste the text instead.");
  } catch {
    setStatus("That file could not be read here. Please paste its text instead.");
  }
});
$("buildBtn").addEventListener("click", buildTutor);
$("askBtn").addEventListener("click", askNotes);
$("checkQuizBtn").addEventListener("click", checkQuiz);
$("teachBtn").addEventListener("click", checkTeachBack);

const exam = new Date();
exam.setDate(exam.getDate() + 20);
$("examDate").value = localISODate(exam);
