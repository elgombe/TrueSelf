export const API_URL = import.meta.env.PUBLIC_API_URL ?? 'http://localhost:5000';

export const fileUrl = (kind: 'uploads' | 'heatmaps', name: string) =>
  `${API_URL}/api/files/${kind}/${encodeURIComponent(name)}`;

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_URL}/api${path}`, init);
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.error ?? `Request failed (${res.status})`);
  return body as T;
}
