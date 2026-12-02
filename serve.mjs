#!/usr/bin/env node
/**
 * Local preview server for the phone-webapp audit copy. Binds 127.0.0.1 only.
 *   node serve.mjs
 *   http://127.0.0.1:5181/
 *
 * Port 5182 is reserved for the glasses-workbench preview; do not take it.
 * Port 5173 is used by another project and must not be used.
 */
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.dirname(fileURLToPath(import.meta.url));
const PORT = Number(process.env.PORT || 5181);
const HOST = process.env.HOST || "127.0.0.1";

const TYPES = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".glb": "model/gltf-binary",
  ".gltf": "model/gltf+json",
  ".wasm": "application/wasm",
  ".task": "application/octet-stream",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".webp": "image/webp",
  ".svg": "image/svg+xml",
  ".map": "application/json",
};

const NO_CACHE = new Set([".html", ".js", ".mjs", ".css"]);

const server = http.createServer((req, res) => {
  const parsed = new URL(req.url || "/", `http://${HOST}`);
  let rel = decodeURIComponent(parsed.pathname);
  if (rel === "/") rel = "/index.html";
  const file = path.normalize(path.join(ROOT, rel));
  if (!file.startsWith(ROOT + path.sep) && file !== ROOT) {
    res.writeHead(403).end("Forbidden");
    return;
  }
  fs.stat(file, (err, st) => {
    if (err || !st.isFile()) {
      res.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" }).end("Not found");
      return;
    }
    const ext = path.extname(file).toLowerCase();
    res.writeHead(200, {
      "Content-Type": TYPES[ext] || "application/octet-stream",
      "Cache-Control": NO_CACHE.has(ext) ? "no-cache" : "public, max-age=86400",
      "Accept-Ranges": "bytes",
      "Content-Length": st.size,
    });
    fs.createReadStream(file).pipe(res);
  });
});

server.listen(PORT, HOST, () => {
  console.log(`Drunkape phone webapp audit preview: http://${HOST}:${PORT}/`);
  console.log(`Hard-reload: Cmd+Shift+R  (desktop gate is relaxed on localhost)`);
});
