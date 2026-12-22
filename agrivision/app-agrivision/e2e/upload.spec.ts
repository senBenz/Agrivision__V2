import { expect, test } from "@playwright/test";
import { expectNoSidewaysScroll, leaves, photoInput, submit } from "./helpers";

const file = (name: string, size = 20, mimeType = "image/jpeg") => ({ name, mimeType, buffer: Buffer.alloc(size, name) });

test.beforeEach(async ({ page }) => {
  await page.goto("/");
});

test("upload shows each photo and lets me remove it", async ({ page }) => {
  await photoInput(page).setInputFiles([file("one.jpg"), file("two.jpg")]);
  await expect(page.getByText("2 photos ready")).toBeVisible();
  await page.getByRole("button", { name: "Remove one.jpg" }).click();
  await expect(page.getByText("1 photo ready")).toBeVisible();
  await expect(page.getByText("one.jpg")).toHaveCount(0);
  await expectNoSidewaysScroll(page);
});

test("photos can be dropped on the box", async ({ page }) => {
  const data = await page.evaluateHandle(() => {
    const transfer = new DataTransfer();
    transfer.items.add(new File(["x"], "dropped.jpg", { type: "image/jpeg" }));
    return transfer;
  });
  await page.getByTestId("drop-zone").dispatchEvent("drop", { dataTransfer: data });
  await expect(page.getByText("dropped.jpg")).toBeVisible();
});

test("the camera button opens the back camera", async ({ page }) => {
  await expect(page.getByLabel("Take a photo")).toHaveAttribute("capture", "environment");
});

test("a photo and a valid email are required", async ({ page }) => {
  await page.getByLabel("Email").fill("farmer@example.com");
  await submit(page).click();
  await expect(page.getByText("Add at least one photo first.")).toBeVisible();

  await photoInput(page).setInputFiles([file("one.jpg")]);
  await page.getByLabel("Email").fill("farmer");
  await submit(page).click();
  await expect(page).toHaveURL("/");
  expect(await page.getByLabel("Email").evaluate((input: HTMLInputElement) => input.validity.valid)).toBe(false);
});

test("files that can never work are refused at once, with the reason", async ({ page }) => {
  await photoInput(page).setInputFiles([file("IMG_1.HEIC"), file("notes.txt", 20, "text/plain"),
    file("big.jpg", 10 * 1024 * 1024 + 1), file("ok.jpg")]);
  await expect(page.getByText("HEIC photos are not supported. Use JPEG, PNG or WebP.")).toBeVisible();
  await expect(page.getByText("Not supported. Use JPEG, PNG or WebP.", { exact: true })).toBeVisible();
  await expect(page.getByText("Over 10 MB.")).toBeVisible();
  await expect(page.getByText("1 photo ready")).toBeVisible();
});

test("only 100 photos are accepted, with a message", async ({ page }) => {
  await photoInput(page).setInputFiles(Array.from({ length: 103 }, (_, n) => file(`leaf-${n}.jpg`)));
  await expect(page.getByText("100 photos ready")).toBeVisible();
  await expect(page.getByText("Only 100 photos fit in one analysis. 3 were not added.")).toBeVisible();
});

test("from photos to report, with a refused photo", async ({ page }) => {
  await photoInput(page).setInputFiles([...leaves("37_Tomato_healthy", 5), ...leaves("30_Tomato_Late_blight", 1)]);
  await photoInput(page).setInputFiles([file("broken.jpg")]);
  await page.getByLabel("Email").fill("demo@example.com");
  await submit(page).click();

  await expect(page).toHaveURL(/\/analysis\/[\w-]{43}$/);
  await expect(page.getByRole("heading", { name: "High risk: Tomato late blight found" })).toBeVisible({ timeout: 30_000 });
  await expect(page.getByRole("img", { name: "Tomato late blight" })).toHaveJSProperty("complete", true);
  expect(await page.getByRole("img", { name: "Tomato late blight" })
    .evaluate((image: HTMLImageElement) => image.naturalWidth)).toBeGreaterThan(0);
  await expect(page.getByRole("row", { name: /broken\.jpg/ })).toContainText("Not a readable photo.");
  await expectNoSidewaysScroll(page);
});

test("only unreadable photos: says so and lets me add others", async ({ page }) => {
  await photoInput(page).setInputFiles([file("broken.jpg")]);
  await page.getByLabel("Email").fill("demo@example.com");
  await submit(page).click();
  await expect(page.getByText("Not a readable photo.")).toBeVisible();
  await expect(page.getByText("None of these photos can be used. Add others and try again.")).toBeVisible();

  await photoInput(page).setInputFiles(leaves("37_Tomato_healthy", 1));
  await submit(page).click();
  await expect(page.getByRole("heading", { name: "Low risk: no disease found" })).toBeVisible({ timeout: 30_000 });
});

test("a lost connection is retried, then offers a retry button", async ({ page }) => {
  let broken = true;
  let tries = 0;
  await page.route("**/api/analyses/*/images", (route) => {
    tries += 1;
    return broken ? route.abort() : route.continue();
  });
  await photoInput(page).setInputFiles(leaves("37_Tomato_healthy", 1));
  await page.getByLabel("Email").fill("demo@example.com");
  await submit(page).click();
  await expect(page.getByText("1 photo could not be sent. Check your connection.")).toBeVisible();
  expect(tries).toBe(3);

  broken = false;
  await page.getByRole("button", { name: "Retry" }).click();
  await expect(page).toHaveURL(/\/analysis\//);
});

test("a photo whose answer was lost is not called a duplicate", async ({ page }) => {
  // the server keeps the photo, the page never hears about it
  await page.evaluate(() => {
    const send = window.fetch;
    let lost = false;
    window.fetch = async (input, init) => {
      const answer = await send(input, init);
      if (lost || !String(input).endsWith("/images")) return answer;
      lost = true;
      throw new TypeError("Failed to fetch");
    };
  });
  await photoInput(page).setInputFiles(leaves("37_Tomato_healthy", 1));
  await page.getByLabel("Email").fill("demo@example.com");
  await submit(page).click();
  await expect(page.getByRole("heading", { name: "Low risk: no disease found" })).toBeVisible({ timeout: 30_000 });
  await expect(page.getByRole("heading", { name: "All photos (1)" })).toBeVisible();
});

test("the page says which crops it works for", async ({ page }) => {
  await expect(page.getByText(/Works only for apple, .*potato, strawberry and tomato leaves/)).toBeVisible();
});
