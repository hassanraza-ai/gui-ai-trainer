export const publishingLicenses = [
  { id: 'apache-2.0', name: 'Apache 2.0' },
  { id: 'mit', name: 'MIT' },
  { id: 'cc0-1.0', name: 'CC0 1.0' },
  { id: 'cc-by-4.0', name: 'CC BY 4.0' },
  { id: 'cc-by-nc-4.0', name: 'CC BY-NC 4.0' },
  { id: 'other', name: 'Other or private use' },
  { id: 'unknown', name: 'Unknown' },
] as const;

export function publishingLicense(id: string) {
  const license = publishingLicenses.find(item => item.id === id);
  if (!license) throw new Error('Choose the applicable license.');
  return license;
}
