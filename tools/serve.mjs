// tools/serve.mjs — tiny static server for local testing: node tools/serve.mjs [port] [dir]
import { createServer } from "node:http";
import { readFile, stat } from "node:fs/promises";
import { extname, join, resolve } from "node:path";

const port = Number(process.argv[2] || 8782);
const root = resolve(process.argv[3] || ".");
const types = { ".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".mjs": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8", ".wasm": "application/wasm", ".png": "image/png", ".jpg": "image/jpeg", ".json": "application/json" };

createServer(async (req, res) => {
  try {
    const url = new URL(req.url, "http://localhost");
    let p = join(root, decodeURIComponent(url.pathname));
    if ((await stat(p).catch(() => null))?.isDirectory()) p = join(p, "index.html");
    res.writeHead(200, { "content-type": types[extname(p)] || "application/octet-stream", "cache-control": "no-store", "access-control-allow-origin": "*" });
    await readFile(p).then(b => res.end(b), () => { res.writeHead(404); res.end("404") });
  } catch { res.writeHead(500); res.end("500") }
}).listen(port, () => console.log("serving " + root + " on " + port));
