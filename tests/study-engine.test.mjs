import test from "node:test";
import assert from "node:assert/strict";
import {
  buildQuiz,
  chunkText,
  cosineSimilarity,
  extractiveSummary,
  keywordCoverage,
  localISODate,
  revisionPlan,
  tfidfSearch,
} from "../src/study-engine.js";

const notes = `
Photosynthesis is the process by which green plants make glucose from carbon dioxide and water.
Chlorophyll in the leaves absorbs sunlight, and the light energy drives the chemical reaction.
Oxygen is released during photosynthesis, while glucose stores chemical energy for the plant.

Respiration releases energy from glucose inside cells. Aerobic respiration uses oxygen and
produces carbon dioxide and water. The energy released by respiration is stored temporarily
as ATP, which cells spend on movement, growth and active transport.

Enzymes are biological catalysts that speed up reactions without being used up. Temperature
and pH change enzyme activity, and a denatured enzyme loses the shape of its active site.
`;

test("notes become citable chunks", () => {
  const chunks = chunkText(notes, 35);
  assert.ok(chunks.length >= 3);
  assert.equal(chunks[0].id, 1);
});

test("summary contains only source sentences", () => {
  for (const sentence of extractiveSummary(notes, 3)) {
    assert.ok(notes.replace(/\s+/g, " ").includes(sentence.replace(/\s+/g, " ")));
  }
});

test("offline retrieval finds the relevant passage", () => {
  const [best] = tfidfSearch("How does chlorophyll use sunlight?", chunkText(notes, 35));
  assert.match(best.text, /Chlorophyll/);
});

test("quiz answers and distractors come from the notes", () => {
  const quiz = buildQuiz(notes, 4);
  assert.ok(quiz.length >= 3);
  for (const question of quiz) {
    assert.ok(question.options.includes(question.answer));
    assert.match(question.prompt, /_____/);
  }
});

test("answer checking reports covered and missing ideas", () => {
  const result = keywordCoverage(
    "Chlorophyll absorbs sunlight",
    "Chlorophyll in the leaves absorbs sunlight, and the light energy drives the chemical reaction. Glucose stores chemical energy for the plant.",
  );
  assert.ok(result.covered.includes("chlorophyll"));
  assert.ok(result.score > 0 && result.score < 1);
});

test("revision plan finishes before the exam", () => {
  const plan = revisionPlan("2026-12-12", "2027-01-01", 45);
  assert.equal(plan[0].date, "2026-12-12");
  assert.equal(plan.at(-1).date, "2026-12-31");
});

test("cosine similarity is sane", () => {
  assert.equal(cosineSimilarity([1, 0], [1, 0]), 1);
  assert.equal(cosineSimilarity([1, 0], [0, 1]), 0);
});

test("local date does not shift to UTC yesterday", () => {
  // 13 Dec 2026, 00:30 local time is still 13 Dec for the student,
  // even though UTC may already or still be on another day.
  assert.equal(localISODate(new Date(2026, 11, 13, 0, 30)), "2026-12-13");
  assert.equal(revisionPlan("2026-12-13", "2027-01-02", 45)[0].date, "2026-12-13");
});
