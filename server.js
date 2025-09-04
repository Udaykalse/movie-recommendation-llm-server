// server.js
import express from "express";
import cors from "cors";
import fs from "fs/promises";
import path from "path";
import { fileURLToPath } from "url";
import { pipeline } from "@xenova/transformers";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
app.use(cors());
app.use(express.json());

const dataPath = path.resolve(__dirname, "../data/movies_with_embeddings.json");
let MOVIES = [];
let EXTRACTOR = null;

const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0); // embeddings are normalized ⇒ cosine = dot

async function ensureLoaded() {
  if (!MOVIES.length) {
    MOVIES = JSON.parse(await await fs.readFile(dataPath, "utf-8"));
  }
  if (!EXTRACTOR) {
    EXTRACTOR = await pipeline("feature-extraction", "Xenova/all-MiniLM-L6-v2");
  }
}

app.get("/api/movies", async (_, res) => {
  await ensureLoaded();
  res.json(MOVIES.map(({ embedding, ...m }) => m));
});

// Content-based: "because you liked X"
app.get("/api/recommend/by-movie/:id", async (req, res) => {
  await ensureLoaded();
  const target = MOVIES.find(m => m.id === req.params.id);
  if (!target) return res.status(404).json({ error: "movie not found" });

  const scored = MOVIES
    .filter(m => m.id !== target.id)
    .map(m => ({ movie: m, score: dot(target.embedding, m.embedding) }))
    .sort((a, b) => b.score - a.score)
    .slice(0, 12)
    .map(({ movie, score }) => ({ ...movie, score }));

  res.json(scored);
});

// Semantic text query: "sci-fi like Interstellar but funnier"
app.post("/api/recommend/by-text", async (req, res) => {
  await ensureLoaded();
  const q = (req.body?.query || "").trim();
  if (!q) return res.status(400).json({ error: "query required" });

  const emb = await EXTRACTOR(q, { pooling: "mean", normalize: true });
  const qv = Array.from(emb.data);

  const scored = MOVIES
    .map(m => ({ movie: m, score: dot(qv, m.embedding) }))
    .sort((a, b) => b.score - a.score)
    .slice(0, 12)
    .map(({ movie, score }) => ({ ...movie, score }));

  res.json(scored);
});

// Simple hybrid bonus: blend genre overlap
const jaccard = (a, b) => {
  const A = new Set(a || []), B = new Set(b || []);
  const inter = new Set([...A].filter(x => B.has(x))).size;
  const uni = new Set([...A, ...B]).size || 1;
  return inter / uni;
};

app.get("/api/recommend/hybrid/:id", async (req, res) => {
  await ensureLoaded();
  const target = MOVIES.find(m => m.id === req.params.id);
  if (!target) return res.status(404).json({ error: "movie not found" });

  const scored = MOVIES
    .filter(m => m.id !== target.id)
    .map(m => {
      const cossim = dot(target.embedding, m.embedding);
      const genreSim = jaccard(target.genres, m.genres);
      const ratingBoost = (m.rating ?? 0) / 10; // normalize 0–1
      const score = 0.7 * cossim + 0.2 * genreSim + 0.1 * ratingBoost;
      return { ...m, score };
    })
    .sort((a, b) => b.score - a.score)
    .slice(0, 12);

  res.json(scored);
});

app.listen(5000, () => console.log("🔌 API on http://localhost:5000"));
