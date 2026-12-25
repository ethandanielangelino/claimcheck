import path from "node:path";
import type { NextConfig } from "next";

const config: NextConfig = {
  // The site reads ../results at build time, so the repo root is the tracing root.
  outputFileTracingRoot: path.join(import.meta.dirname, ".."),
  turbopack: { root: path.join(import.meta.dirname, "..") },
  poweredByHeader: false,
};
export default config;
