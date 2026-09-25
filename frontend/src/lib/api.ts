// Empty = same origin: the dev server proxies /api to Flask (astro.config.mjs).
export const API_URL = import.meta.env.PUBLIC_API_URL || '';

export type Decision = 'approve' | 'reject' | 'refer';
export type Status = 'auto' | 'pending_review' | 'reviewed';
export type CheckName = 'liveness' | 'antispoof' | 'deepfake' | 'match';
export type CheckResult = 'pass' | 'fail' | 'borderline' | 'unavailable';

export type LivenessStep = {
  action: 'straight' | 'left' | 'right' | 'up';
  passed: boolean;
  measure: number | null; // yaw ratio (straight/left/right) or pitch drop (up)
  similarity: number | null; // ArcFace similarity to the selfie
  problem: string | null;
  file?: string;
};

export type Verification = {
  id: string;
  created_at: string;
  selfie_file: string;
  id_file: string;
  scores: Record<CheckName, number | null>;
  quality_issues: string[];
  decision: Decision;
  reasons: { check: CheckName | 'quality'; result: CheckResult; message: string }[];
  heatmaps: Partial<Record<'antispoof' | 'deepfake', string>>;
  liveness_detail: { score: number; steps: LivenessStep[]; messages: string[] } | null;
  status: Status;
  final_decision: Decision;
  review: { decision: Decision | null; notes: string | null; reviewed_at: string | null };
};

export type VerifyResponse = { id: string; decision: Decision; reasons: string[] };

export type Thresholds = Record<CheckName, { approve: number; reject: number }>;

export const fileUrl = (kind: 'uploads' | 'heatmaps', name: string) =>
  `${API_URL}/api/files/${kind}/${encodeURIComponent(name)}`;

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_URL}/api${path}`, init);
  } catch {
    throw new Error(`Cannot reach the TrueSelf API${API_URL ? ` at ${API_URL}` : ''}. Is the backend running?`);
  }
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.error ?? `Request failed (${res.status})`);
  return body as T;
}
