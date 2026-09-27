import * as React from 'react';
import { Loader2, Printer } from 'lucide-react';

import { Button } from '@/components/ui/button';
import { api, fileUrl, type CheckName, type Officer, type Thresholds, type Verification } from '@/lib/api';
import { CHECK_LABEL, CHECKS, formatDate, shortId } from '../status';

const DECISION_TEXT = { approve: 'Approved', reject: 'Rejected', refer: 'Referred for manual review' };
const RESULT_TEXT = { pass: 'Pass', fail: 'Fail', borderline: 'Borderline', unavailable: 'Not run' };
const SCORE_MEANING: Record<CheckName, string> = {
  liveness: 'share of head-movement checks passed',
  antispoof: 'P(live person), not photo/screen/mask',
  deepfake: 'P(face-swapped or AI-generated)',
  match: 'ArcFace similarity, selfie vs ID portrait',
};
const STEP_TEXT = { straight: 'Look straight', left: 'Turn left', right: 'Turn right', up: 'Look up' };

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section className="mt-6 break-inside-avoid">
      <h2 className="mb-2 border-b border-neutral-300 pb-1 text-sm font-semibold tracking-wide text-neutral-700 uppercase">
        {title}
      </h2>
      {children}
    </section>
  );
}

function Figure({ src, label }: { src: string; label: string }) {
  return (
    <figure className="break-inside-avoid">
      <img src={src} alt={label} className="h-36 w-full rounded border border-neutral-300 bg-neutral-100 object-contain" />
      <figcaption className="mt-1 text-[11px] text-neutral-600">{label}</figcaption>
    </figure>
  );
}

/**
 * Printable audit report for one verification (Objective 4: decisions can be
 * evidenced to regulators). Always light, laid out for A4; "Save as PDF" is
 * the browser's print dialog.
 */
export default function ReportPage() {
  const id = React.useMemo(() => new URLSearchParams(location.search).get('id'), []);
  const [v, setV] = React.useState<Verification | null>(null);
  const [t, setT] = React.useState<Thresholds | null>(null);
  const [officer, setOfficer] = React.useState<Officer | null>(null);
  const [error, setError] = React.useState<string | null>(id ? null : 'No verification reference given.');
  const generated = React.useMemo(() => formatDate(new Date().toISOString()), []);

  React.useEffect(() => {
    document.documentElement.classList.remove('dark'); // reports are always printed light
    if (!id) return;
    Promise.all([
      api<Officer>('/auth/me'),
      api<Verification>(`/verifications/${encodeURIComponent(id)}`),
      api<{ thresholds: Thresholds }>('/settings'),
    ])
      .then(([o, data, s]) => {
        setOfficer(o);
        setV(data);
        setT(s.thresholds);
      })
      .catch((e) => setError(e.message));
  }, [id]);

  if (error) return <p className="p-8 text-red-700">{error}</p>;
  if (!v || !t || !officer)
    return (
      <div className="flex min-h-svh items-center justify-center bg-white">
        <Loader2 className="size-6 animate-spin text-neutral-500" />
      </div>
    );

  const created = formatDate(v.created_at);
  const reasonsFor = (k: string) => v.reasons.filter((r) => r.check === k);

  return (
    <div className="min-h-svh bg-neutral-100 py-8 text-neutral-900 print:bg-white print:py-0">
      <div className="mx-auto mb-4 flex max-w-[210mm] justify-end gap-2 px-4 print:hidden">
        <Button onClick={() => window.print()}>
          <Printer /> Print / Save as PDF
        </Button>
      </div>
      <article className="mx-auto max-w-[210mm] bg-white px-10 py-8 text-[13px] leading-relaxed shadow print:max-w-none print:px-0 print:py-0 print:shadow-none">
        <header className="flex items-start justify-between gap-6 border-b-2 border-neutral-800 pb-4">
          <div>
            <h1 className="text-xl font-bold">KYC verification audit report</h1>
            <p className="text-neutral-600">
              Reference <span className="font-mono">{v.id}</span> ({shortId(v.id)})
            </p>
          </div>
          <img src="/images/logo-full.png" alt="TrueSelf" className="h-8 w-auto" />
        </header>

        <dl className="mt-4 grid grid-cols-2 gap-x-8 gap-y-1">
          <dt className="text-neutral-600">Submitted</dt>
          <dd>{created.date} {created.time}</dd>
          <dt className="text-neutral-600">System decision</dt>
          <dd className="font-semibold">{DECISION_TEXT[v.decision]}</dd>
          <dt className="text-neutral-600">Final decision</dt>
          <dd className="font-semibold">
            {v.status === 'pending_review' ? 'Awaiting officer review' : DECISION_TEXT[v.final_decision]}
          </dd>
          <dt className="text-neutral-600">Report generated</dt>
          <dd>
            {generated.date} {generated.time} by {officer.name}
          </dd>
        </dl>

        <Section title="Checks">
          <table className="w-full border-collapse text-left">
            <thead>
              <tr className="border-b border-neutral-300 text-[11px] text-neutral-600 uppercase">
                <th className="py-1 pr-2">Check</th>
                <th className="py-1 pr-2">Score</th>
                <th className="py-1 pr-2">Approve / reject at</th>
                <th className="py-1 pr-2">Result</th>
                <th className="py-1">Reason</th>
              </tr>
            </thead>
            <tbody>
              {CHECKS.map((k) => {
                const rs = reasonsFor(k);
                const lower = k === 'deepfake';
                return (
                  <tr key={k} className="border-b border-neutral-200 align-top">
                    <td className="py-1.5 pr-2">
                      <div className="font-medium">{CHECK_LABEL[k]}</div>
                      <div className="text-[11px] text-neutral-500">{SCORE_MEANING[k]}</div>
                    </td>
                    <td className="py-1.5 pr-2 font-mono">{v.scores[k] == null ? '—' : v.scores[k]!.toFixed(3)}</td>
                    <td className="py-1.5 pr-2 font-mono text-[12px]">
                      {lower ? '≤' : '≥'} {t[k].approve} / {lower ? '≥' : '≤'} {t[k].reject}
                    </td>
                    <td className="py-1.5 pr-2">{RESULT_TEXT[rs[0]?.result ?? 'unavailable']}</td>
                    <td className="py-1.5">
                      {rs.map((r, i) => (
                        <div key={i}>{r.message}</div>
                      ))}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          {v.quality_issues.length ? (
            <div className="mt-3">
              <div className="font-medium">Capture quality</div>
              <ul className="list-disc pl-5">
                {v.quality_issues.map((q) => (
                  <li key={q}>{q}</li>
                ))}
              </ul>
            </div>
          ) : null}
        </Section>

        {v.liveness_detail?.steps.length ? (
          <Section title="Head-movement challenge">
            <table className="w-full border-collapse text-left">
              <thead>
                <tr className="border-b border-neutral-300 text-[11px] text-neutral-600 uppercase">
                  <th className="py-1 pr-2">Step</th>
                  <th className="py-1 pr-2">Result</th>
                  <th className="py-1 pr-2">Measured</th>
                  <th className="py-1 pr-2">Same person</th>
                  <th className="py-1">Problem</th>
                </tr>
              </thead>
              <tbody>
                {v.liveness_detail.steps.map((s, i) => (
                  <tr key={i} className="border-b border-neutral-200">
                    <td className="py-1 pr-2">{STEP_TEXT[s.action]}</td>
                    <td className="py-1 pr-2">{s.passed ? 'Pass' : 'Fail'}</td>
                    <td className="py-1 pr-2 font-mono">{s.measure == null ? '—' : s.measure.toFixed(2)}</td>
                    <td className="py-1 pr-2 font-mono">{s.similarity == null ? '—' : s.similarity.toFixed(2)}</td>
                    <td className="py-1">{s.problem ?? ''}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Section>
        ) : null}

        <Section title="Evidence">
          <div className="grid grid-cols-4 gap-3">
            <Figure src={fileUrl('uploads', v.selfie_file)} label="Selfie" />
            <Figure src={fileUrl('uploads', v.id_file)} label="ID document" />
            {Object.entries(v.heatmaps).map(([k, f]) => (
              <Figure key={k} src={fileUrl('heatmaps', f!)} label={`${CHECK_LABEL[k as CheckName]} heatmap (Grad-CAM)`} />
            ))}
          </div>
          {Object.keys(v.heatmaps).length ? (
            <p className="mt-2 text-[11px] text-neutral-600">
              Heatmaps show the face regions that most influenced each model's result (red = strongest).
            </p>
          ) : null}
        </Section>

        <Section title="Audit trail">
          <ol className="list-decimal pl-5">
            <li>{created.date} {created.time}: submitted by customer; system decision {DECISION_TEXT[v.decision].toLowerCase()}.</li>
            {v.review.decision ? (
              <li>
                {formatDate(v.review.reviewed_at!).date} {formatDate(v.review.reviewed_at!).time}: officer{' '}
                {v.review.reviewer ?? '(unknown)'} {v.review.decision === 'approve' ? 'approved' : 'rejected'} the customer.
                <div className="mt-1 whitespace-pre-wrap text-neutral-700">Notes: {v.review.notes}</div>
              </li>
            ) : (
              <li>Awaiting officer review.</li>
            )}
          </ol>
        </Section>

        <footer className="mt-8 border-t border-neutral-300 pt-2 text-[11px] text-neutral-500">
          Generated by TrueSelf. Scores are model outputs; thresholds are those in force when the report was generated.
        </footer>
      </article>
    </div>
  );
}
