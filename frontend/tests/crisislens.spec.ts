import { expect, test } from '@playwright/test'
import { mkdir } from 'node:fs/promises'
import { resolve } from 'node:path'

const screenshots = resolve(process.env.CRISISLENS_SCREENSHOTS || '../results/crisislens/screenshots')
const pages = [
  ['/', /Disaster Tweet Classification.*Using Deep Learning/, 'overview'],
  ['/analyze', /Analyze a tweet/, 'analysis'],
  ['/compare', /One tweet, four perspectives/, 'comparison'],
  ['/performance', /Measuring intelligence/, 'performance'],
  ['/dataset', /The HumAID dataset/, 'dataset'],
  ['/architecture', /Four ways to read a tweet/, 'architecture'],
  ['/about', /Disaster Tweet Classification Using Deep Learning/, 'about'],
] as const

test('navigates all routes and captures the desktop pages', async ({ page }) => {
  await mkdir(screenshots, { recursive: true })
  await page.goto('/')
  await page.getByRole('button', { name: 'Collapse sidebar' }).click()
  await expect(page.getByRole('button', { name: 'Expand sidebar' })).toBeVisible()
  await page.getByRole('button', { name: 'Expand sidebar' }).click()
  await expect(page).toHaveTitle(/Disaster Tweet Classification Using Deep Learning/)
  for (const [path, title, filename] of pages) {
    await page.locator(`#primary-nav a[href="${path}"]`).click()
    await expect(page.getByRole('heading', { level: 1, name: title })).toBeVisible()
    if (path === '/') {
      await expect(page.locator('.donut-center strong')).toHaveText('76,484')
      await page.locator('.donut-legend button').first().focus()
      await expect(page.getByRole('tooltip')).toContainText('21,278')
      await page.getByRole('button', { name: /Tokenization/ }).click()
      await expect(page.locator('.flow-explanation')).toContainText('WordPiece')
      await page.getByRole('button', { name: /Raw Tweet/ }).click()
    }
    if (path === '/dataset') await expect(page.getByLabel('Histogram of tweet length in whitespace-separated words')).toBeVisible()
    if (path === '/performance') await expect(page.getByText('Experimental results will be available after training')).toBeVisible()
    await page.evaluate(() => document.fonts.ready)
    await page.screenshot({ path: resolve(screenshots, `${filename}-1440.png`), fullPage: true })
  }
})

for (const width of [768, 390]) {
  test(`responsive width ${width}`, async ({ page }) => {
    await page.setViewportSize({ width, height: 920 })
    await page.goto('/')
    await expect(page.locator('.donut-center strong')).toBeVisible()
    await page.evaluate(() => document.fonts.ready)
    await page.screenshot({ path: resolve(screenshots, `overview-${width}.png`), fullPage: true })
    await page.getByRole('button', { name: 'Open navigation' }).click()
    await page.getByRole('link', { name: 'Dataset Analytics', exact: true }).click()
    await expect(page.getByRole('heading', { name: 'The HumAID dataset.' })).toBeVisible()
    await expect(page.getByRole('button', { name: 'Open navigation' })).toHaveAttribute('aria-expanded', 'false')
    for (const [path] of pages) {
      await page.goto(path)
      await expect(page.getByRole('heading', { level: 1 })).toBeVisible()
      await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth + 1)).toBe(true)
    }
  })
}

test('predicts and compares real development checkpoints', async ({ page }) => {
  await page.goto('/analyze')
  await expect(page.getByText('Development model — smoke-test checkpoint. Predictions are not suitable for real-world use.')).toBeVisible()
  await expect(page.getByRole('button', { name: 'Analyze Tweet' })).toBeDisabled()
  await page.getByRole('button', { name: 'Choose a synthetic example' }).click()
  await page.getByRole('button', { name: /Caution and advice/ }).click()
  await page.getByRole('button', { name: 'Analyze Tweet' }).click()
  await expect(page.getByRole('heading', { name: 'All category probabilities' })).toBeVisible({ timeout: 25000 })
  await expect(page.getByText('Analysis complete')).toBeVisible()
  await expect(page.locator('.analysis-result ol li')).toHaveCount(3)
  await expect(page.locator('.probability-list > div')).toHaveCount(10)
  await page.screenshot({ path: resolve(screenshots, 'analysis-development-result-1440.png'), fullPage: true })
  await page.goto('/compare')
  await page.getByRole('textbox', { name: 'Tweet text' }).fill('Floodwaters have blocked the main bridge.')
  const response = page.waitForResponse(item => item.url().endsWith('/api/compare'))
  await page.getByRole('button', { name: 'Compare Models' }).click()
  const { models } = await (await response).json() as { models: import('../src/types').ComparisonItem[] }
  const categories = new Map<string, number>()
  for (const model of models) {
    expect(model.prediction?.development).toBe(true)
    const probabilities = Object.values(model.prediction!.probabilities)
    expect(probabilities).toHaveLength(10)
    expect(probabilities.reduce((sum, score) => sum + score, 0)).toBeCloseTo(1, 5)
    const category = model.prediction!.category
    categories.set(category, (categories.get(category) ?? 0) + 1)
  }
  const agreement = page.getByRole('heading', { name: 'Model agreement' }).locator('..')
  await expect(agreement.locator('.line-item')).toHaveCount(categories.size)
  expect((await agreement.locator('.line-item strong').allTextContents()).sort())
    .toEqual([...categories.values()].map(count => `${count} / 4`).sort())
  await expect(page.getByRole('heading', { name: 'Model agreement' })).toBeVisible({ timeout: 30000 })
  await expect(page.getByRole('table').locator('tbody tr')).toHaveCount(4)
  await expect(page.getByRole('table').getByText(/ms$/)).toHaveCount(4)
  const latency = page.getByTestId('inference-chart')
  const probability = page.getByTestId('category-chart')
  await expect(latency.getByText('Milliseconds (ms)', { exact: true })).toBeVisible()
  await expect(latency.locator('.recharts-xAxis .recharts-cartesian-axis-tick')).toHaveCount(4)
  await expect(probability.locator('.recharts-yAxis .recharts-cartesian-axis-tick')).toHaveCount(10)
  const xLabels = await latency.locator('.recharts-xAxis tspan').allTextContents()
  for (const name of ['TextCNN', 'BiLSTM', 'BERT Full', 'Fine-Tuning', 'BERT LoRA']) expect(xLabels).toContain(name)
  const max = Math.max(...models.flatMap(model => Object.values(model.prediction!.probabilities)))
  expect(max).toBeGreaterThan(0)
  await expect(probability.locator('.recharts-xAxis').getByText('0%', { exact: true })).toBeVisible()
  await probability.locator('.recharts-bar-rectangle').first().hover({ force: true })
  await expect(probability.locator('.recharts-tooltip-wrapper')).toContainText('%')
  await expect(probability.locator('.recharts-tooltip-wrapper')).toContainText('TextCNN')
  await expect(probability.locator('.recharts-tooltip-label')).not.toBeEmpty()
  await latency.getByLabel('Latency scale').selectOption('log')
  await expect(latency.locator('.recharts-bar-rectangle')).toHaveCount(4)
  await latency.getByLabel('Latency scale').selectOption('linear')
  await page.screenshot({ path: resolve(screenshots, 'comparison-development-result-1440.png'), fullPage: true })
  for (const width of [768, 390]) {
    await page.setViewportSize({ width, height: 920 })
    await expect(probability.locator('.recharts-yAxis .recharts-cartesian-axis-tick')).toHaveCount(10)
    await expect(latency.locator('.recharts-xAxis .recharts-cartesian-axis-tick')).toHaveCount(4)
    await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth + 1)).toBe(true)
    await probability.screenshot({ path: resolve(screenshots, `probabilities-${width}.png`) })
  }
})

test('shows loading and network failure without fabricating a result', async ({ page }) => {
  await page.route('**/api/predict', async route => {
    await new Promise(resolve => setTimeout(resolve, 400))
    await route.abort()
  })
  await page.goto('/analyze')
  await page.getByRole('textbox', { name: 'Tweet text' }).fill('An example about a flooded road.')
  await page.getByRole('button', { name: 'Analyze Tweet' }).click()
  await expect(page.getByText('Analyzing your tweet…')).toBeVisible()
  await expect(page.getByRole('alert')).toContainText('Analysis failed')
  await expect(page.getByRole('heading', { name: 'All category probabilities' })).toHaveCount(0)
})
