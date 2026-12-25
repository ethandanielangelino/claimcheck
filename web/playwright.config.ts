import { defineConfig } from "@playwright/test";

const python = process.env.CI ? "uv run --no-sync" : "../.venv/bin/python -m";
// Build first with: NEXT_PUBLIC_API_URL=http://localhost:8100 npm run build
export default defineConfig({
  testDir: "tests",
  fullyParallel: true,
  workers: 3,
  use: { baseURL: "http://localhost:3100" },
  webServer: [
    { command: "npx next start -p 3100", url: "http://localhost:3100", reuseExistingServer: !process.env.CI },
    {
      command: `${python} uvicorn api.main:app --app-dir .. --port 8100`,
      url: "http://localhost:8100/health",
      env: { CLAIMCHECK_SITE: "http://localhost:3100", CLAIMCHECK_PER_MINUTE: "50", GEMINI_API_KEY: "" },
      reuseExistingServer: !process.env.CI,
    },
  ],
});
