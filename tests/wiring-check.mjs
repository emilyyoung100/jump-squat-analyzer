import { readFileSync } from "node:fs";
const js = readFileSync("app.js", "utf8");
const html = readFileSync("index.html", "utf8");
const refs = [...new Set([...js.matchAll(/\$\("([^"]+)"\)|getElementById\("([^"]+)"\)/g)].map(m => m[1] || m[2]))];
const ids = new Set([...html.matchAll(/id="([^"]+)"/g)].map(m => m[1]));
const missing = refs.filter(r => !ids.has(r));
console.log("JS references", refs.length, "ids; HTML defines", ids.size);
console.log("MISSING from HTML:", missing.length ? missing.join(", ") : "(none)");
// top-level statements that could throw at import time
const topBinds = [...js.matchAll(/^const \$\w* = \$\("([^"]+)"\)/gm)].map(m => m[1]);
console.log("top-level DOM binds:", topBinds.join(", ") || "(none)");
// any other import specifiers?
console.log("imports:", [...js.matchAll(/from\s+["']([^"']+)["']/g)].map(m => m[1]).join(", "));
