/**
 * Build a smaller runtime GLB.
 * - Resize large albedo (≥2048 or named Base) to 2048 and JPEG-encode
 * - Resize alpha textures to ≤1024 and recompress PNG
 * - Draco-compress meshes (sequential: morph targets present)
 * Does not overwrite the source GLB.
 *
 *   node tools/optimize_runtime_glb.mjs assets/Ape_2.glb assets/Ape_2_opt.glb
 *   node tools/optimize_runtime_glb.mjs assets/Ape_glasses.glb assets/Ape_glasses_opt.glb
 */
import { pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";
import { createRequire } from "node:module";

const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname), "..");
const SRC = path.resolve(ROOT, process.argv[2] || "assets/Ape_2.glb");
const DST = path.resolve(ROOT, process.argv[3] || "assets/Ape_2_opt.glb");
const MODULE_ROOT = process.env.GLTF_TRANSFORM_ROOT || "/tmp/drunkape-gltf-opt/node_modules";

function resolveExport(name) {
  const pkgPath = path.join(MODULE_ROOT, name, "package.json");
  const json = JSON.parse(fs.readFileSync(pkgPath, "utf8"));
  function unwrap(entry) {
    if (!entry) return null;
    if (typeof entry === "string") return entry;
    if (typeof entry === "object") return unwrap(entry.import || entry.default || entry.require);
    return null;
  }
  const rel = unwrap(json.exports?.["."]) || unwrap(json.exports) || json.module || json.main;
  if (typeof rel !== "string") throw new Error(`Cannot resolve ${name}`);
  return path.join(MODULE_ROOT, name, rel);
}

const { NodeIO } = await import(pathToFileURL(resolveExport("@gltf-transform/core")).href);
const { ALL_EXTENSIONS } = await import(pathToFileURL(resolveExport("@gltf-transform/extensions")).href);
const { prune, dedup, draco } = await import(pathToFileURL(resolveExport("@gltf-transform/functions")).href);
const require = createRequire(import.meta.url);
const sharp = require(path.join(MODULE_ROOT, "sharp"));
const draco3d = require(path.join(MODULE_ROOT, "draco3dgltf"));

if (!fs.existsSync(SRC)) {
  console.error("Missing source GLB:", SRC);
  process.exit(1);
}

const io = new NodeIO()
  .registerExtensions(ALL_EXTENSIONS)
  .registerDependencies({
    "draco3d.encoder": await draco3d.createEncoderModule(),
    "draco3d.decoder": await draco3d.createDecoderModule(),
  });

const document = await io.read(SRC);
const textures = document.getRoot().listTextures();
console.log("textures:");
for (const texture of textures) {
  const input = texture.getImage();
  const name = texture.getName() || "(unnamed)";
  const mime = texture.getMimeType();
  const meta = await sharp(input).metadata();
  const hasAlpha = meta.channels === 4 || meta.hasAlpha;
  const isBase = /base/i.test(name) || (!hasAlpha && Math.max(meta.width, meta.height) >= 2048);
  const maxDim = isBase ? 2048 : 1024;
  let pipeline = sharp(input);
  if (Math.max(meta.width, meta.height) > maxDim) {
    pipeline = pipeline.resize({
      width: maxDim,
      height: maxDim,
      fit: "inside",
      withoutEnlargement: true,
      kernel: "lanczos3",
    });
  }
  let out;
  let outMime;
  if (hasAlpha && !isBase) {
    out = await pipeline.png({ compressionLevel: 9, adaptiveFiltering: true }).toBuffer();
    outMime = "image/png";
  } else {
    out = await pipeline.flatten({ background: "#808080" }).jpeg({ quality: 88, mozjpeg: true }).toBuffer();
    outMime = "image/jpeg";
  }
  texture.setImage(out).setMimeType(outMime);
  const after = await sharp(out).metadata();
  console.log(
    `  ${name}: ${mime} ${meta.width}x${meta.height} ${input.byteLength}B -> ${outMime} ${after.width}x${after.height} ${out.byteLength}B`
  );
}

await document.transform(
  draco({ method: "sequential", quantizePosition: 14, quantizeNormal: 10, quantizeTexcoord: 12 }),
  prune(),
  dedup()
);

await io.write(DST, document);
const srcSize = fs.statSync(SRC).size;
const dstSize = fs.statSync(DST).size;
console.log(`wrote ${DST}`);
console.log(`size ${srcSize} -> ${dstSize} (${((dstSize / srcSize) * 100).toFixed(1)}%)`);
