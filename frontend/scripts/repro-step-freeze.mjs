import { chromium } from "playwright";

const APP_URL = process.env.APP_URL || "http://127.0.0.1:5173/";
const API_URL = process.env.API_URL || "http://127.0.0.1:8000/api/status";
const RUN_SECONDS = Number(process.env.RUN_SECONDS || 30);
const SAMPLE_INTERVAL_MS = Number(process.env.SAMPLE_INTERVAL_MS || 1000);
const FREEZE_THRESHOLD_S = Number(process.env.FREEZE_THRESHOLD_S || 5);

function parseStep(text) {
  const match = /Step\s+(\d+)/i.exec(text || "");
  return match ? Number(match[1]) : null;
}

async function readUiState(page) {
  return page.evaluate(() => {
    const stepText = document.querySelector(".status-step")?.textContent?.trim() ?? "";
    const runtimeText = document.querySelector(".status-runtime")?.textContent?.trim() ?? "";
    const statusText = document.querySelector(".status-text")?.textContent?.trim() ?? "";
    const llmStateText = document.querySelector(".llm-state")?.textContent?.trim() ?? "";
    const startVisible = Boolean(
      [...document.querySelectorAll("button")].find((button) =>
        (button.textContent || "").includes("启动仿真"),
      ),
    );
    const pauseVisible = Boolean(
      [...document.querySelectorAll("button")].find((button) =>
        (button.textContent || "").includes("暂停"),
      ),
    );
    const resumeVisible = Boolean(
      [...document.querySelectorAll("button")].find((button) =>
        (button.textContent || "").includes("继续"),
      ),
    );
    return {
      stepText,
      runtimeText,
      statusText,
      llmStateText,
      startVisible,
      pauseVisible,
      resumeVisible,
    };
  });
}

async function main() {
  const browser = await chromium.launch({ headless: true });
  const context = await browser.newContext();
  const page = await context.newPage();

  page.on("console", (msg) => {
    console.log(`[browser:${msg.type()}] ${msg.text()}`);
  });
  page.on("pageerror", (err) => {
    console.log(`[pageerror] ${err.stack || err.message}`);
  });

  await page.goto(APP_URL, { waitUntil: "networkidle" });
  await page.getByRole("button", { name: /启动仿真/ }).click();

  let previousUiStep = null;
  let stagnantSamples = 0;
  const maxSamples = Math.ceil((RUN_SECONDS * 1000) / SAMPLE_INTERVAL_MS);

  for (let index = 0; index < maxSamples; index += 1) {
    await page.waitForTimeout(SAMPLE_INTERVAL_MS);
    const ui = await readUiState(page);
    const api = await page.evaluate(async (url) => {
      const response = await fetch(url, { cache: "no-store" });
      return response.json();
    }, API_URL);

    const uiStep = parseStep(ui.stepText);
    const apiStep = Number(api.step || 0);
    const delta = apiStep - (uiStep || 0);
    console.log(
      JSON.stringify({
        sample: index + 1,
        uiStep,
        apiStep,
        delta,
        active: api.active,
        paused: api.paused,
        runtime: api.runtime_status,
        ui,
      }),
    );

    if (uiStep != null && uiStep === previousUiStep && api.active) {
      stagnantSamples += 1;
    } else {
      stagnantSamples = 0;
    }
    previousUiStep = uiStep;

    if (stagnantSamples * SAMPLE_INTERVAL_MS >= FREEZE_THRESHOLD_S * 1000) {
      console.log(
        `[freeze-detected] ui_step=${uiStep} api_step=${apiStep} stagnant_for_s=${
          (stagnantSamples * SAMPLE_INTERVAL_MS) / 1000
        }`,
      );
      break;
    }

    if (!api.active) {
      console.log("[simulation-complete]");
      break;
    }
  }

  await page.screenshot({ path: "playwright-freeze-check.png", fullPage: true });
  await browser.close();
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
