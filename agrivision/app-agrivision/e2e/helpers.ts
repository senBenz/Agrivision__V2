import { readdirSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import { expect, type Page } from "@playwright/test";

const PLATFORM = process.env.PLATFORM_PHOTOS ?? join(homedir(), "datasets/plantvillage/platform");

/** Real leaf photos that the model never saw in training. */
export function leaves(folder: string, count: number): string[] {
  const names = readdirSync(join(PLATFORM, folder)).filter((name) => /\.jpe?g$/i.test(name)).sort();
  return names.slice(0, count).map((name) => join(PLATFORM, folder, name));
}

export const photoInput = (page: Page) => page.getByLabel("Choose photos");
export const submit = (page: Page) => page.getByRole("button", { name: "Analyse my photos" });

export function photo(fields: object) {
  return {
    id: crypto.randomUUID(), filename: "leaf.jpg", refused_reason: null, status: "healthy", confidence: 0.95,
    crop: "Tomato", disease: null, check_again: false, image: null, ...fields,
  };
}

const SUMMARY = {
  total: 10, healthy: 9, diseased: 1, uncertain: 0, refused: 0, risk: "low", diseases: [], alerts: [], check_again: 0,
};

/** Opens a report with chosen content, for states that are hard to produce for real. */
export async function openReport(page: Page, view: { summary?: object; [key: string]: unknown }) {
  const body = {
    state: "done", done: 10, total: 10, risk: "low", model_version: 2, error: null, email: null, photos: [photo({})],
    created_at: "2026-12-22T10:00:00Z",
    report: { explanation: "Explanation text.", next_steps: ["First step."], written_by: "llm" },
    ...view, summary: { ...SUMMARY, ...view.summary },
  };
  await page.route("**/api/analyses/test-token", (route) => route.fulfill({ json: body }));
  await page.goto("/analysis/test-token");
}

export async function expectNoSidewaysScroll(page: Page) {
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
  expect(overflow).toBeLessThanOrEqual(0);
}
