import { expect, test } from '@playwright/test';

test('opens a classroom assignment and reviews the downloaded student result', async ({ page, context }, testInfo) => {
  await page.goto('./');
  await page.getByRole('button', { name: 'Classroom', exact: true }).click();
  const teacher = page.getByRole('dialog', { name: 'Classroom' });
  const seed = teacher.getByRole('spinbutton', { name: 'Assignment seed' });
  await seed.fill('77');
  await seed.press('Tab');
  const link = await teacher.getByRole('textbox', { name: 'Assignment link' }).inputValue();
  expect(link).toContain('#assignment=1~flowers~77');

  const student = await context.newPage();
  await student.goto(link);
  await student.getByRole('button', { name: 'Open assignment' }).click();
  const modes = student.getByRole('navigation', { name: 'Editor modes' });
  await modes.getByRole('button', { name: 'Train', exact: true }).click();
  const epochs = student.getByRole('spinbutton', { name: 'Epochs', exact: true });
  await epochs.fill('1');
  await epochs.press('Tab');
  await student.getByText('Advanced settings', { exact: true }).click();
  const locked = student.getByRole('spinbutton', { name: 'Seed', exact: true });
  await expect(locked).toHaveValue('77');
  await expect(locked).not.toBeEditable();
  await student.getByRole('button', { name: 'Train model' }).click();
  await expect(student.getByText('Completed', { exact: true })).toBeVisible({ timeout: 60_000 });
  await modes.getByRole('button', { name: 'Ship', exact: true }).click();
  const download = student.waitForEvent('download');
  await student.getByRole('button', { name: 'Download classroom result' }).click();
  const result = testInfo.outputPath('student-result.zip');
  await (await download).saveAs(result);
  await teacher.getByLabel('Result bundles').setInputFiles(result);
  const report = teacher.getByRole('table', { name: 'Classroom submissions' });
  await expect(report.getByRole('row', { name: /student-result/ })).toContainText('1~flowers~77');
});
