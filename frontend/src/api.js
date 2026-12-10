export async function getJson(path, options) {
  const response = await fetch(path, options);
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(typeof payload.detail === 'string' ? payload.detail : 'The translation service is unavailable. Try again.');
  }
  return payload;
}

export function sendMedia(path, media, signal) {
  return getJson(path, {
    method: 'POST', body: media, signal,
    headers: { 'Content-Type': media.type || 'application/octet-stream' },
  });
}
