export function safeFilename(value: string) {
  return value.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 65) || 'forge-project';
}

export function download(file: Blob | ArrayBuffer | Uint8Array<ArrayBuffer> | string, name: string, mime = 'application/octet-stream') {
  const url = URL.createObjectURL(file instanceof Blob ? file : new Blob([file], { type: mime }));
  const link = document.createElement('a');
  link.href = url;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 30_000);
}
