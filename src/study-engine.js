// Pure, testable study logic. This file deliberately contains no network
// calls and no DOM code: the AI model lives in ai.js and the interface in
// app.js, so every function here can be unit-tested in Node.

const STOP_WORDS = new Set(`
a an the and or but if then else when while of at by for with about against
between into through during before after above below to from up down in out
on off over under again further once here there all any both each few more
most other some such no nor not only own same so than too very can will just
should now is are was were be been being have has had having do does did
doing would could shall may might must i you he she it we they this that these
those am as its itself them their theirs what which who whom how why where
because until per via also one two first second used use using given
`.trim().split(/\s+/));

export function cleanText(text = "") {
  return String(text)
    .replace(/\r\n?/g, "\n")
    .replace(/[ \t]+/g, " ")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

export function splitSentences(text = "") {
  return cleanText(text)
    .replace(/\n+/g, " ")
    .match(/[^.!?।]+[.!?।]+|[^.!?।]+$/g)
    ?.map((sentence) => sentence.trim())
    .filter((sentence) => sentence.length > 18) ?? [];
}

export function tokenize(text = "") {
  return String(text)
    .toLowerCase()
    .normalize("NFKD")
    .match(/[\p{L}\p{N}][\p{L}\p{N}+#.-]*/gu)
    ?.map((word) => word.replace(/[.-]+$/g, ""))
    .filter((word) => word.length > 2 && !STOP_WORDS.has(word)) ?? [];
}

/** Split notes into overlapping, citable passages of a readable size. */
export function chunkText(text, maxWords = 110, overlapSentences = 1) {
  const paragraphs = cleanText(text).split(/\n\n+/).filter(Boolean);
  const chunks = [];

  for (const paragraph of paragraphs) {
    const sentences = splitSentences(paragraph);
    const units = sentences.length ? sentences : [paragraph.trim()];
    let current = [];

    const flush = () => {
      if (!current.length) return;
      chunks.push({
        id: chunks.length + 1,
        text: current.join(" "),
      });
      current = overlapSentences ? current.slice(-overlapSentences) : [];
    };

    for (const unit of units) {
      const words = unit.split(/\s+/).length;
      const currentWords = current.join(" ").split(/\s+/).filter(Boolean).length;
      if (current.length && currentWords + words > maxWords) flush();
      current.push(unit);
    }
    if (current.length) {
      chunks.push({ id: chunks.length + 1, text: current.join(" ") });
    }
  }
  return chunks.filter((chunk) => chunk.text.length > 20);
}

function frequencies(tokens) {
  const map = new Map();
  for (const token of tokens) map.set(token, (map.get(token) ?? 0) + 1);
  return map;
}

/** Rank the terms a student most needs to be able to explain. */
export function keyConcepts(text, limit = 10) {
  const chunks = chunkText(text);
  const documentFrequency = new Map();
  const total = frequencies(tokenize(text));

  for (const chunk of chunks) {
    for (const token of new Set(tokenize(chunk.text))) {
      documentFrequency.set(token, (documentFrequency.get(token) ?? 0) + 1);
    }
  }

  return [...total.entries()]
    .filter(([term]) => !/^\d+$/.test(term))
    .map(([term, count]) => ({
      term,
      count,
      score: count * (1 + Math.log((chunks.length + 1) / (documentFrequency.get(term) ?? 1))),
    }))
    .sort((a, b) => b.score - a.score || a.term.localeCompare(b.term))
    .slice(0, limit);
}

/** Extractive summary: real sentences from the notes, never invented text. */
export function extractiveSummary(text, limit = 5) {
  const sentences = splitSentences(text);
  const concepts = new Map(keyConcepts(text, 18).map(({ term, score }) => [term, score]));
  return sentences
    .map((sentence, index) => ({
      sentence,
      index,
      score:
        tokenize(sentence).reduce((sum, word) => sum + (concepts.get(word) ?? 0), 0) /
          Math.max(1, Math.sqrt(sentence.split(/\s+/).length)) +
        (index === 0 ? 2 : 0),
    }))
    .sort((a, b) => b.score - a.score)
    .slice(0, limit)
    .sort((a, b) => a.index - b.index)
    .map(({ sentence }) => sentence);
}

export function cosineSimilarity(a, b) {
  if (!a?.length || !b?.length || a.length !== b.length) return 0;
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i += 1) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  return normA && normB ? dot / (Math.sqrt(normA) * Math.sqrt(normB)) : 0;
}

/** Offline TF-IDF retrieval, used only when the embedding model is absent. */
export function tfidfSearch(question, chunks, limit = 3) {
  const query = frequencies(tokenize(question));
  const df = new Map();
  const chunkTokens = chunks.map((chunk) => tokenize(chunk.text));
  for (const tokens of chunkTokens) {
    for (const token of new Set(tokens)) df.set(token, (df.get(token) ?? 0) + 1);
  }

  return chunks
    .map((chunk, index) => {
      const counts = frequencies(chunkTokens[index]);
      let score = 0;
      for (const [term, queryCount] of query) {
        if (!counts.has(term)) continue;
        const idf = Math.log((chunks.length + 1) / ((df.get(term) ?? 0) + 1)) + 1;
        score += queryCount * (1 + Math.log(counts.get(term))) * idf;
      }
      return { ...chunk, score: score / Math.max(1, Math.sqrt(chunkTokens[index].length)) };
    })
    .filter((chunk) => chunk.score > 0)
    .sort((a, b) => b.score - a.score)
    .slice(0, limit);
}

function seededShuffle(items, seedText) {
  const result = [...items];
  let seed = [...seedText].reduce((sum, ch) => (sum * 31 + ch.charCodeAt(0)) >>> 0, 7);
  for (let i = result.length - 1; i > 0; i -= 1) {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    const j = seed % (i + 1);
    [result[i], result[j]] = [result[j], result[i]];
  }
  return result;
}

/**
 * Active-recall questions made only from the student's notes. A cloze item
 * hides an important term; distractors are other real terms from the notes,
 * so the quiz cannot introduce a fact the notes never contained.
 */
export function buildQuiz(text, limit = 6) {
  const concepts = keyConcepts(text, 16);
  const sentences = splitSentences(text);
  const questions = [];
  const usedSentences = new Set();

  for (const { term } of concepts) {
    if (questions.length >= limit) break;
    const pattern = new RegExp(`\\b${term.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\b`, "i");
    const sentence = sentences.find(
      (candidate) => pattern.test(candidate) && !usedSentences.has(candidate),
    );
    if (!sentence) continue;
    usedSentences.add(sentence);
    const distractors = concepts
      .map((concept) => concept.term)
      .filter((candidate) => candidate !== term)
      .slice(0, 3);
    if (distractors.length < 3) continue;
    questions.push({
      prompt: sentence.replace(pattern, "_____"),
      answer: term,
      options: seededShuffle([term, ...distractors], sentence),
      source: sentence,
    });
  }
  return questions;
}

export function keywordCoverage(answer, source) {
  const expected = new Set(keyConcepts(source, 12).map(({ term }) => term));
  const given = new Set(tokenize(answer));
  const covered = [...expected].filter((term) => given.has(term));
  const missing = [...expected].filter((term) => !given.has(term));
  return {
    score: expected.size ? covered.length / expected.size : 0,
    covered,
    missing,
  };
}

/** Local calendar date as YYYY-MM-DD. toISOString() is UTC, which showed
 *  yesterday's date to a student in India after midnight. */
export function localISODate(date = new Date()) {
  const pad = (value) => String(value).padStart(2, "0");
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`;
}

/** Spaced revision dates that always finish on or before the exam. */
export function revisionPlan(todayISO, examISO, minutesPerDay = 45) {
  const today = new Date(`${todayISO}T12:00:00`);
  const exam = new Date(`${examISO}T12:00:00`);
  if (Number.isNaN(today) || Number.isNaN(exam) || exam < today) return [];
  const days = Math.round((exam - today) / 86400000);
  const offsets = [0, 1, 3, 7, 14, 21, 30].filter((day) => day < days);
  if (!offsets.includes(Math.max(0, days - 1))) offsets.push(Math.max(0, days - 1));

  return [...new Set(offsets)].sort((a, b) => a - b).map((offset, index) => {
    const date = new Date(today);
    date.setDate(date.getDate() + offset);
    return {
      date: localISODate(date),
      minutes: Number(minutesPerDay) || 45,
      task:
        index === 0
          ? "Learn in small pieces and answer the quiz closed-book"
          : offset === Math.max(0, days - 1)
            ? "Final closed-book recall, only repair weak concepts"
            : "Closed-book recall first, then check the source passages",
    };
  });
}
