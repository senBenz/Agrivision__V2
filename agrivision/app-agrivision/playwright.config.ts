import { defineConfig } from "@playwright/test";

// Needs the compose stack (API, worker, model) and a build: pnpm build && pnpm e2e
export default defineConfig({
  testDir: "e2e",
  fullyParallel: true,
  workers: 4,
  timeout: 40_000,
  outputDir: "/tmp/agrivision-e2e",
  use: { baseURL: "http://localhost:3100", trace: "retain-on-failure" },
  projects: [
    { name: "phone", use: { viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true } },
    { name: "desktop", use: { viewport: { width: 1280, height: 800 } } },
  ],
  webServer: { command: "./node_modules/.bin/next start -p 3100", url: "http://localhost:3100", reuseExistingServer: true },
});
