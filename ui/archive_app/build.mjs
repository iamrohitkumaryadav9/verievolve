import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as esbuild from "esbuild";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const templatePath = path.join(__dirname, "index.html");
const entryPath = path.join(__dirname, "src", "app.ts");
const outDir = path.join(__dirname, "dist");
const outPath = path.join(outDir, "archive.html");

const result = await esbuild.build({
  entryPoints: [entryPath],
  bundle: true,
  minify: true,
  format: "iife",
  platform: "browser",
  target: ["es2020"],
  write: false,
});

const js = result.outputFiles[0].text;
const template = fs.readFileSync(templatePath, "utf8");
const safeJs = js.replace(/<\/script>/gi, "<\\/script>");
const html = template.replace("/*__INLINE_JS__*/", () => safeJs);

if (/<script[^>]+src=/i.test(html) || /<link[^>]+href=/i.test(html)) {
  throw new Error("Self-contained MCP App HTML must not contain external script/link tags.");
}

const byteSize = Buffer.byteLength(html, "utf8");
if (byteSize > 1024 * 1024) {
  throw new Error(`archive.html exceeds 1 MiB target (${byteSize} bytes).`);
}

fs.mkdirSync(outDir, { recursive: true });
fs.writeFileSync(outPath, html, "utf8");
console.log(`Built ${outPath} (${byteSize} bytes)`);
