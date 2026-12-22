import { expect, test } from "@playwright/test";
import { expectNoSidewaysScroll, openReport, photo } from "./helpers";

const LATE_BLIGHT = { crop: "Tomato", disease: "Late blight", photos: 1, share: 0.1 };
const PIXEL = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==", "base64");

test.beforeEach(async ({ page }) => {
  await page.route("**/api/analyses/*/images/*", (route) => route.fulfill({ body: PIXEL, contentType: "image/png" }));
});

test("high risk shows the alert, photos, disease and confidence", async ({ page }) => {
  await openReport(page, {
    risk: "high", summary: { risk: "high", alerts: [{ kind: "severe", ...LATE_BLIGHT }], diseases: [LATE_BLIGHT] },
    photos: [photo({ status: "diseased", disease: "Late blight", confidence: 0.979, image: "available" }), photo({})],
  });
  await expect(page.getByRole("main").getByRole("alert")).toContainText("High risk: Tomato late blight found");
  const kept = page.getByRole("figure");
  await expect(kept).toHaveCount(1);
  await expect(kept).toContainText("97% sure"); // rounded down: never more certain than the model
  await expect(page.getByText("Explanation text.")).toBeVisible();
  await expect(page.getByText("First step.")).toBeVisible();
  await expect(page.getByText("This is an aid, not an expert diagnosis.")).toBeVisible();
  await expect(page.getByText("Model version 2")).toBeVisible();
  await expectNoSidewaysScroll(page);
});

test("low risk shows no alert", async ({ page }) => {
  await openReport(page, { summary: { healthy: 10, diseased: 0 } });
  await expect(page.getByRole("heading", { name: "Low risk: no disease found" })).toBeVisible();
  await expect(page.getByRole("main").getByRole("alert")).toHaveCount(0);
  await expect(page.getByRole("figure")).toHaveCount(0);
});

test("medium risk names the disease", async ({ page }) => {
  await openReport(page, { risk: "medium", summary: { risk: "medium", diseases: [{ ...LATE_BLIGHT, disease: "Leaf mold" }] } });
  await expect(page.getByRole("heading", { name: "Medium risk: Tomato leaf mold found" })).toBeVisible();
});

test("uncertain photos ask for another photo and never state the disease as certain", async ({ page }) => {
  await openReport(page, {
    risk: "uncertain", summary: { risk: "uncertain", uncertain: 1, check_again: 1 },
    photos: [photo({ filename: "blurry.jpg", status: "uncertain", disease: "Late blight", confidence: 0.6, check_again: true })],
  });
  await expect(page.getByRole("heading", { name: "No clear result" })).toBeVisible();
  await expect(page.getByRole("region", { name: "Check these again" })).toContainText("blurry.jpg");
  const row = page.getByRole("row", { name: /blurry\.jpg/ });
  await expect(row).toContainText("Unclear. Take another photo.");
  await expect(row).toContainText("Possibly Tomato late blight");
});

test("an expired photo says so", async ({ page }) => {
  await openReport(page, {
    risk: "high", summary: { risk: "high", alerts: [LATE_BLIGHT], diseases: [LATE_BLIGHT] },
    photos: [photo({ status: "diseased", disease: "Late blight", image: "expired" })],
  });
  await expect(page.getByRole("figure")).toContainText("Photo expired");
  await expect(page.getByRole("figure").getByRole("img")).toHaveCount(0);
});

test("refused photos are listed with the reason", async ({ page }) => {
  await openReport(page, { summary: { refused: 1 },
    photos: [photo({ filename: "tiny.jpg", status: null, confidence: null, crop: null, refused_reason: "Too small." })] });
  await expect(page.getByRole("row", { name: /tiny\.jpg/ })).toContainText("Refused: Too small.");
});

test("a failed analysis shows the message and a link to start again", async ({ page }) => {
  await openReport(page, { state: "failed", risk: null, report: null, error: "The analysis could not be completed. Please try again." });
  await expect(page.getByText("The analysis could not be completed. Please try again.")).toBeVisible();
  await page.getByRole("link", { name: "Start a new analysis" }).click();
  await expect(page).toHaveURL("/#upload");
});

test("progress moves on by itself, through a short connection loss", async ({ page }) => {
  let calls = 0;
  const running = { state: "processing", total: 100, risk: null, summary: null, report: null, photos: [], error: null };
  await page.route("**/api/analyses/test-token", (route) => {
    calls += 1;
    if (calls === 2) return route.abort();
    if (calls < 4) return route.fulfill({ json: { ...running, done: calls * 16 } });
    return route.fulfill({ json: { ...running, done: 100, state: "failed", error: "Stopped." } });
  });
  await page.goto("/analysis/test-token");
  await expect(page.getByRole("progressbar")).toHaveAttribute("aria-valuenow", "16");
  await expect(page.getByText("48 of 100 photos")).toBeVisible();
  await expect(page.getByText("Stopped.")).toBeVisible();
});

test("an unknown link says so", async ({ page }) => {
  await page.goto("/analysis/nope");
  await expect(page.getByRole("heading", { name: "Analysis not found" })).toBeVisible();
});

test("the report says whether the alert email was sent", async ({ page }) => {
  const high = { risk: "high", summary: { risk: "high", alerts: [LATE_BLIGHT], diseases: [LATE_BLIGHT] } };
  await openReport(page, { ...high, email: "sent" });
  await expect(page.getByText("We also sent this report to you by email.")).toBeVisible();
  await page.unroute("**/api/analyses/test-token");
  await openReport(page, { ...high, email: "pending" });
  await expect(page.getByText("We could not email this alert to you.")).toBeVisible();
});

test("low risk with unclear photos does not promise too much", async ({ page }) => {
  await openReport(page, { summary: { uncertain: 4 } });
  await expect(page.getByRole("heading", { name: "Low risk: no disease found in the clear photos" })).toBeVisible();
  await expect(page.getByText(/only valid for apple, .* and tomato/)).toBeVisible();
});
