/// <reference types="vite/client" />

interface ImportMetaEnv {
  readonly VITE_WASM_MODEL_BASE_URL?: string;
  readonly VITE_STATIC_MODE?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
