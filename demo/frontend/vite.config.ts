import fs from "node:fs";
import path from "node:path";
import { defineConfig, type Plugin } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

const ORT_DIST_DIR = path.resolve(__dirname, "node_modules/onnxruntime-web/dist");
const ORT_RUNTIME_FILES = [
  "ort-wasm-simd-threaded.mjs",
  "ort-wasm-simd-threaded.wasm",
];

function ortWasmAssetsPlugin(): Plugin {
  return {
    name: "opengop-ort-wasm-assets",
    configureServer(server) {
      server.middlewares.use("/ort", (req, res, next) => {
        const clean = (req.url ?? "").replace(/^\/+/, "").split("?")[0];
        if (!ORT_RUNTIME_FILES.includes(clean)) return next();
        const filePath = path.join(ORT_DIST_DIR, clean);
        if (!fs.existsSync(filePath)) return next();
        res.setHeader(
          "Content-Type",
          clean.endsWith(".wasm") ? "application/wasm" : "text/javascript; charset=utf-8",
        );
        res.setHeader("Cross-Origin-Resource-Policy", "same-origin");
        fs.createReadStream(filePath).pipe(res);
      });
    },
    closeBundle() {
      const outDir = path.resolve(__dirname, "dist/ort");
      fs.mkdirSync(outDir, { recursive: true });
      for (const fname of ORT_RUNTIME_FILES) {
        const src = path.join(ORT_DIST_DIR, fname);
        if (fs.existsSync(src)) {
          fs.copyFileSync(src, path.join(outDir, fname));
        }
      }
    },
  };
}

export default defineConfig({
  base: "./",
  plugins: [react(), tailwindcss(), ortWasmAssetsPlugin()],
  resolve: {
    alias: {
      // Use external-WASM build so Vite does not duplicate the 15 MB .wasm binary inside dist/assets/
      "onnxruntime-web/wasm": path.resolve(ORT_DIST_DIR, "ort.wasm.min.mjs"),
    },
  },
  optimizeDeps: {
    exclude: ["onnxruntime-web", "onnxruntime-web/wasm"],
  },
  server: {
    port: 5173,
    headers: {
      "Cross-Origin-Opener-Policy": "same-origin",
      "Cross-Origin-Embedder-Policy": "require-corp",
    },
    proxy: {
      "/api": "http://127.0.0.1:7860",
      "/models": "http://127.0.0.1:7860",
    },
  },
});
