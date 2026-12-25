import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";

const SOURCE = "The library opened in May 2021. It holds 60,000 books and closes on Mondays. Entry is free.";
const TEXT = "The library opened in May 2021. Its founder won a national prize for architecture.";

for (const colorScheme of ["light", "dark"] as const) {
  for (const width of [375, 1280]) {
    test.describe(`${colorScheme} ${width}px`, () => {
      test.use({ colorScheme, viewport: { width, height: 800 }, contextOptions: { reducedMotion: "reduce" } });

      for (const path of ["/", "/report"]) {
        test(`${path} has no accessibility issues or sideways scroll`, async ({ page }) => {
          await page.goto(path);
          await page.locator("details").evaluateAll((all) => all.forEach((d) => ((d as HTMLDetailsElement).open = true)));
          const found = await new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa", "wcag21aa", "wcag22aa"]).analyze();
          expect(found.violations.map((v) => `${v.id}: ${v.nodes.map((n) => n.target)}`)).toEqual([]);
          expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
          const small = await page.locator("button, select, summary, nav a, input[type=range]").evaluateAll((all) =>
            all.filter((e) => e.checkVisibility() && e.getBoundingClientRect().height < 44).map((e) => e.outerHTML.slice(0, 80)));
          expect(small).toEqual([]);
        });
      }
    });
  }
}

test("a claim opens its evidence with the keyboard", async ({ page }) => {
  await page.goto("/");
  const claim = page.getByRole("button", { name: /average wait rose/ });
  await claim.focus();
  await page.keyboard.press("Enter");
  await expect(claim).toHaveAttribute("aria-expanded", "true");
  await expect(page.getByText("The source says:").filter({ visible: true })).toBeVisible();
});

test("lines join claims to evidence on wide screens only", async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 900 });
  await page.goto("/");
  await expect(page.locator(".thread")).toHaveCount(4);
  await page.setViewportSize({ width: 375, height: 800 });
  await expect(page.locator(".thread")).toHaveCount(0);
});

test("the dial moves with the keyboard and simulated data says so", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByText("Simulated numbers.")).toBeVisible();
  const dial = page.getByRole("slider");
  await dial.focus();
  await page.keyboard.press("Home");
  await expect(dial).toHaveAttribute("aria-valuetext", /^0\.0% of claims sent/);
  await page.keyboard.press("End");
  await expect(dial).toHaveAttribute("aria-valuetext", /^100\.0% of claims sent/);
});

test("checks pasted text through the real API", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Check your own text" }).click();
  await page.getByLabel("Paste the source").fill(SOURCE);
  await page.getByLabel("Paste what the AI wrote about it").fill(TEXT);
  await page.getByRole("button", { name: "Check these claims" }).click();
  await expect(page.getByRole("heading", { name: "Your text, checked" })).toBeFocused();
  await expect(page.getByText("Stand-in checker.")).toBeVisible();
  await expect(page.getByRole("button", { name: /library opened.*Supported/ })).toBeVisible();
  await expect(page.getByRole("button", { name: /founder won.*Not found/ })).toBeVisible();
});

test("explains what to do when the API is down", async ({ page }) => {
  await page.route("**/check", (r) => r.abort());
  await page.goto("/");
  await page.getByRole("button", { name: "Check your own text" }).click();
  await page.getByLabel("Paste the source").fill(SOURCE);
  await page.getByLabel("Paste what the AI wrote about it").fill(TEXT);
  await page.getByRole("button", { name: "Check these claims" }).click();
  await expect(page.locator("form [role=alert]")).toContainText("try again in a minute");
});
