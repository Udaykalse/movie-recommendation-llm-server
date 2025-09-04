// embed.js
import fs from "fs/promises";
import path from "path";
import { fileURLToPath } from "url";
import { pipeline } from "@xenova/transformers";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const moviesPath = path.resolve(__dirname, "../data/movies.json");
const outPath = path.resolve(__dirname, "../data/movies_with_embeddings.json");

const run = async () => {
  const movies = JSON.parse(await fs.readFile(moviesPath, "utf-8"));

  // Loads and runs fully locally (downloads once from HF)
  const extractor = await pipeline("feature-extraction", "Xenova/all-MiniLM-L6-v2");

  const withEmb = [];
  for (const m of movies) {
    const text = `${m.title}. ${m.genres?.join(", ")}. ${m.description ?? ""}`;
    const out = await extractor(text, { pooling: "mean", normalize: true });
    // out.data is a Float32Array length 384
    withEmb.push({ ...m, embedding: Array.from(out.data) });
  }
  await fs.writeFile(outPath, JSON.stringify(withEmb));
  console.log("✅ Saved:", outPath);
};

run();
