#!/usr/bin/env node
// serve.mjs — tiny static server for the 3d-pipeline rigged-asset viewer.
//
//   node web/serve.mjs           # http://localhost:8417/web/
//   node web/serve.mjs 9090      # custom port
//
// No dependencies: plain node http + fs. Serves the REPO ROOT.

import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { extname, join, normalize } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = fileURLToPath(new URL("../", import.meta.url));
const PORT = Number(process.argv[2]) || 8417;

const MIME = {
	".html": "text/html; charset=utf-8",
	".js": "text/javascript; charset=utf-8",
	".mjs": "text/javascript; charset=utf-8",
	".css": "text/css; charset=utf-8",
	".json": "application/json; charset=utf-8",
	".svg": "image/svg+xml",
	".png": "image/png",
	".glb": "model/gltf-binary",
	".ico": "image/x-icon",
};

createServer(async (req, res) => {
	try {
		const urlPath = decodeURIComponent(new URL(req.url, "http://x").pathname);
		let rel = normalize(urlPath === "/" ? "/web/index.html" : urlPath).replace(/^(\.\.[/\\])+/, "");
		if (rel.endsWith("/") || rel === "web" || rel === "web/") rel = rel.replace(/\/$/, "") + "/index.html";
		const file = join(ROOT, rel);
		if (!file.startsWith(ROOT)) { res.statusCode = 403; return res.end("Forbidden"); }
		const data = await readFile(file);
		res.setHeader("Content-Type", MIME[extname(file)] || "application/octet-stream");
		res.setHeader("Cache-Control", "no-cache");
		res.end(data);
	} catch {
		res.statusCode = 404;
		res.end("Not found — visit /web/ (run scripts/build_viewer_manifest.py if the list is empty)");
	}
}).listen(PORT, () => console.log(`3d-pipeline viewer → http://localhost:${PORT}/web/`));
