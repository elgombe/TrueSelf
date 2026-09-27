import * as React from 'react';
import { ArrowLeft, ArrowRight, ArrowUp, Check, CircleAlert, FileText, Flame, Loader2, ScanFace, X } from 'lucide-react';
import { toast } from 'sonner';

import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Label } from '@/components/ui/label';
import { Skeleton } from '@/components/ui/skeleton';
import { Textarea } from '@/components/ui/textarea';
import { api, fileUrl, type CheckName, type LivenessStep, type Thresholds, type Verification } from '@/lib/api';
import { useExplainMode, type ExplainMode } from '@/lib/explain-mode';
import { cn } from '@/lib/utils';
import { REVIEWED_EVENT, Shell } from './Shell';
import { CHECK_LABEL, CHECKS, DecisionBadge, formatDate, RESULT_STYLE, shortId } from '../status';

const SCORE_HELP: Record<CheckName, string> = {
  liveness: 'Share of head-movement checks passed',
  antispoof: 'Probability the selfie is a live person, not a photo, screen or mask',
  deepfake: 'Probability the face is swapped or AI-generated',
  match: 'ArcFace similarity between selfie and ID portrait',
};

/** Score on a 0–1 track with the approve/reject thresholds marked. */
function ScoreBar({ check, score, t }: { check: CheckName; score: number | null; t?: Thresholds[CheckName] }) {
  const pct = (x: number) => `${Math.min(1, Math.max(0, x)) * 100}%`;
  const lowerIsBetter = check === 'deepfake';
  // Zones: green where approve, red where reject, amber between.
  const [good, bad] = lowerIsBetter ? ['left', 'right'] : ['right', 'left'];
  return (
    <div className="relative mt-2 h-2 rounded-full bg-muted">
      {t ? (
        <>
          <div
            className="absolute inset-y-0 rounded-full bg-success/25"
            style={good === 'right' ? { left: pct(t.approve), right: 0 } : { left: 0, width: pct(t.approve) }}
          />
          <div
            className="absolute inset-y-0 rounded-full bg-destructive/20"
            style={bad === 'left' ? { left: 0, width: pct(t.reject) } : { left: pct(t.reject), right: 0 }}
          />
        </>
      ) : null}
      {score != null ? (
        <div
          className="absolute top-1/2 size-3.5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-card bg-foreground shadow"
          style={{ left: pct(score) }}
        />
      ) : null}
    </div>
  );
}

function ChecksCard({ v, thresholds }: { v: Verification; thresholds: Thresholds | null }) {
  return (
    <Card>
      <CardHeader>
        <CardTitle>Checks</CardTitle>
        <CardDescription>Shaded bands show where each score approves (green) or rejects (red).</CardDescription>
      </CardHeader>
      <CardContent className="space-y-5">
        {CHECKS.map((k) => {
          const checkReasons = v.reasons.filter((r) => r.check === k);
          const reason = checkReasons[0];
          const style = RESULT_STYLE[reason?.result ?? 'unavailable'];
          const score = v.scores[k];
          return (
            <div key={k}>
              <div className="flex items-baseline justify-between gap-2">
                <div>
                  <span className="font-medium">{CHECK_LABEL[k]}</span>
                  <span className="ml-2 text-xs text-muted-foreground">{SCORE_HELP[k]}</span>
                </div>
                <div className="flex items-center gap-2">
                  <span className={cn('text-xs font-medium', style.className)}>{style.label}</span>
                  <span className="w-12 text-right font-mono text-sm tabular-nums">
                    {score == null ? '—' : score.toFixed(3)}
                  </span>
                </div>
              </div>
              <ScoreBar check={k} score={score} t={thresholds?.[k]} />
              {checkReasons.map((r, i) => (
                <p key={i} className={cn('mt-1.5 text-sm', i === 0 ? 'text-muted-foreground' : style.className)}>
                  {r.message}
                </p>
              ))}
            </div>
          );
        })}

        {v.quality_issues.length ? (
          <Alert className="border-warning/30 bg-warning/5">
            <CircleAlert className="text-warning!" />
            <AlertTitle>Capture quality</AlertTitle>
            <AlertDescription>
              <ul className="list-disc pl-4">
                {v.quality_issues.map((q) => <li key={q}>{q}</li>)}
              </ul>
            </AlertDescription>
          </Alert>
        ) : null}
      </CardContent>
    </Card>
  );
}

const STEP_LABEL: Record<LivenessStep['action'], { label: string; icon: React.ElementType; measure: string }> = {
  straight: { label: 'Look straight', icon: ScanFace, measure: 'yaw' },
  left: { label: 'Turn left', icon: ArrowLeft, measure: 'yaw' },
  right: { label: 'Turn right', icon: ArrowRight, measure: 'yaw' },
  up: { label: 'Look up', icon: ArrowUp, measure: 'pitch drop' },
};

function LivenessCard({ detail }: { detail: NonNullable<Verification['liveness_detail']> }) {
  const passed = detail.steps.filter((s) => s.passed).length;
  return (
    <Card>
      <CardHeader>
        <CardTitle>Head-movement challenge</CardTitle>
        <CardDescription>
          Random sequence issued by the server; each frame re-checked for direction and identity.{' '}
          <span className="font-medium text-foreground">
            {passed} of {detail.steps.length} passed
          </span>
          .
        </CardDescription>
      </CardHeader>
      <CardContent>
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          {detail.steps.map((s, i) => {
            const meta = STEP_LABEL[s.action];
            return (
              <figure key={i} className="space-y-1.5">
                <div className="relative overflow-hidden rounded-lg bg-muted ring-1 ring-foreground/10">
                  {s.file ? (
                    <a href={fileUrl('uploads', s.file)} target="_blank" rel="noreferrer">
                      <img src={fileUrl('uploads', s.file)} alt={meta.label} className="aspect-[3/4] w-full object-cover" />
                    </a>
                  ) : (
                    <div className="aspect-[3/4]" />
                  )}
                  <span
                    className={cn(
                      'absolute top-2 right-2 flex size-6 items-center justify-center rounded-full text-white shadow',
                      s.passed ? 'bg-success' : 'bg-destructive',
                    )}
                  >
                    {s.passed ? <Check className="size-4" /> : <X className="size-4" />}
                  </span>
                </div>
                <figcaption className="text-xs">
                  <div className="flex items-center gap-1 font-medium">
                    <meta.icon className="size-3.5" /> {i === 0 ? meta.label : `${i}. ${meta.label}`}
                  </div>
                  <div className="text-muted-foreground tabular-nums">
                    {s.measure != null ? `${meta.measure} ${s.measure.toFixed(2)}` : '—'}
                    {s.similarity != null ? ` · same person ${s.similarity.toFixed(2)}` : ''}
                  </div>
                  {s.problem ? <div className="text-destructive">{s.problem}</div> : null}
                </figcaption>
              </figure>
            );
          })}
        </div>
      </CardContent>
    </Card>
  );
}

function ImagesCard({ v, showHeatmaps = true }: { v: Verification; showHeatmaps?: boolean }) {
  const heatmaps = showHeatmaps ? Object.entries(v.heatmaps) : [];
  const Figure = ({ src, label, contain }: { src: string; label: string; contain?: boolean }) => (
    <figure className="space-y-1.5">
      <a href={src} target="_blank" rel="noreferrer" className="block overflow-hidden rounded-lg bg-muted ring-1 ring-foreground/10">
        <img src={src} alt={label} className={cn('aspect-square w-full', contain ? 'object-contain' : 'object-cover')} />
      </a>
      <figcaption className="text-xs text-muted-foreground">{label}</figcaption>
    </figure>
  );
  return (
    <Card>
      <CardHeader>
        <CardTitle>Evidence</CardTitle>
        <CardDescription>
          {showHeatmaps
            ? "Heatmaps highlight the face regions that drove each model's result."
            : "The customer's selfie and ID document."}
        </CardDescription>
      </CardHeader>
      <CardContent>
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <Figure src={fileUrl('uploads', v.selfie_file)} label="Selfie" />
          <Figure src={fileUrl('uploads', v.id_file)} label="ID document" contain />
          {heatmaps.map(([k, f]) => (
            <Figure key={k} src={fileUrl('heatmaps', f!)} label={`${CHECK_LABEL[k as CheckName]} heatmap`} />
          ))}
          {showHeatmaps && heatmaps.length === 0 ? (
            <div className="col-span-2 flex flex-col items-center justify-center gap-1 rounded-lg border border-dashed p-4 text-center text-xs text-muted-foreground">
              <Flame className="size-4" />
              Grad-CAM heatmaps appear once the anti-spoofing and deepfake models are trained.
            </div>
          ) : null}
        </div>
      </CardContent>
    </Card>
  );
}

function ReviewCard({
  v,
  onReviewed,
  mode,
  openedAt,
}: {
  v: Verification;
  onReviewed: (v: Verification) => void;
  mode: ExplainMode;
  openedAt: number;
}) {
  const [notes, setNotes] = React.useState('');
  const [busy, setBusy] = React.useState<null | 'approve' | 'reject'>(null);

  if (v.review.decision) {
    return (
      <Card>
        <CardHeader>
          <CardTitle>Officer review</CardTitle>
          <CardDescription>
            {v.review.reviewer ? `${v.review.reviewer} · ` : ''}
            {formatDate(v.review.reviewed_at!).date} · {formatDate(v.review.reviewed_at!).time}
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-3">
          <DecisionBadge decision={v.review.decision} />
          <p className="text-sm whitespace-pre-wrap">{v.review.notes}</p>
        </CardContent>
      </Card>
    );
  }

  const submit = async (decision: 'approve' | 'reject') => {
    setBusy(decision);
    try {
      const updated = await api<Verification>(`/verifications/${encodeURIComponent(v.id)}/review`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        // Study data (RQ5): explanation mode and time from opening the case to deciding.
        body: JSON.stringify({ decision, notes, mode, seconds: (Date.now() - openedAt) / 1000 }),
      });
      toast.success(decision === 'approve' ? 'Customer approved' : 'Customer rejected', {
        description: 'Your decision has been recorded in the audit log.',
      });
      onReviewed(updated);
      window.dispatchEvent(new Event(REVIEWED_EVENT));
    } catch (e) {
      toast.error('Review not saved', { description: (e as Error).message });
    } finally {
      setBusy(null);
    }
  };

  return (
    <Card className={cn(v.status === 'pending_review' && 'ring-2 ring-warning/40')}>
      <CardHeader>
        <CardTitle>Officer review</CardTitle>
        <CardDescription>
          {v.status === 'pending_review'
            ? 'This case was referred and needs your decision.'
            : 'Override the automatic decision if needed.'}
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-3">
        <div className="space-y-1.5">
          <Label htmlFor="notes">Notes for the audit log</Label>
          <Textarea
            id="notes"
            rows={4}
            value={notes}
            onChange={(e) => setNotes(e.target.value)}
            placeholder="What did you check, and why this decision?"
          />
        </div>
        <div className="grid grid-cols-2 gap-2">
          <Button
            className="bg-success text-white hover:bg-success/90"
            disabled={!notes.trim() || !!busy}
            onClick={() => submit('approve')}
          >
            {busy === 'approve' ? <Loader2 className="animate-spin" /> : <Check />} Approve
          </Button>
          <Button
            className="bg-destructive text-white hover:bg-destructive/90"
            disabled={!notes.trim() || !!busy}
            onClick={() => submit('reject')}
          >
            {busy === 'reject' ? <Loader2 className="animate-spin" /> : <X />} Reject
          </Button>
        </div>
      </CardContent>
    </Card>
  );
}

/** Decision-only study condition: what the system decided, without the why. */
function DecisionOnlyCard({ v }: { v: Verification }) {
  const text = {
    approve: 'The system approved this customer.',
    reject: 'The system rejected this customer.',
    refer: 'The system referred this case for a manual decision.',
  }[v.decision];
  return (
    <Card>
      <CardHeader>
        <CardTitle>System decision</CardTitle>
        <CardDescription>Decision-only mode: scores, reasons and heatmaps are hidden.</CardDescription>
      </CardHeader>
      <CardContent className="flex items-center gap-3">
        <DecisionBadge decision={v.decision} />
        <span className="text-sm">{text}</span>
      </CardContent>
    </Card>
  );
}

function AuditTrail({ v }: { v: Verification }) {
  const created = formatDate(v.created_at);
  const events = [
    { label: 'Submitted by customer', at: `${created.date} · ${created.time}`, dot: 'bg-primary' },
    {
      label: <>System decision: <DecisionBadge decision={v.decision} className="ml-1" /></>,
      at: `${created.date} · ${created.time}`,
      dot: RESULT_STYLE[v.decision === 'approve' ? 'pass' : v.decision === 'reject' ? 'fail' : 'borderline'].dot,
    },
  ];
  if (v.review.decision) {
    const r = formatDate(v.review.reviewed_at!);
    events.push({
      label: <>Officer decision: <DecisionBadge decision={v.review.decision} className="ml-1" /></>,
      at: `${v.review.reviewer ? `${v.review.reviewer} · ` : ''}${r.date} · ${r.time}`,
      dot: 'bg-foreground',
    });
  }
  return (
    <Card>
      <CardHeader>
        <CardTitle>Audit trail</CardTitle>
      </CardHeader>
      <CardContent>
        <ol className="relative space-y-4 border-l pl-5">
          {events.map((e, i) => (
            <li key={i} className="relative">
              <span className={cn('absolute top-1.5 -left-[25px] size-2.5 rounded-full ring-4 ring-card', e.dot)} />
              <div className="text-sm">{e.label}</div>
              <div className="text-xs text-muted-foreground">{e.at}</div>
            </li>
          ))}
        </ol>
      </CardContent>
    </Card>
  );
}

export default function CasePage() {
  const id = React.useMemo(() => new URLSearchParams(location.search).get('id'), []);
  const [v, setV] = React.useState<Verification | null>(null);
  const [thresholds, setThresholds] = React.useState<Thresholds | null>(null);
  const [error, setError] = React.useState<string | null>(id ? null : 'No verification reference given.');
  const mode = useExplainMode();
  const openedAt = React.useRef(0);

  React.useEffect(() => {
    if (!id) return;
    api<Verification>(`/verifications/${encodeURIComponent(id)}`)
      .then((data) => {
        openedAt.current = Date.now(); // the officer starts reading when the case appears
        setV(data);
      })
      .catch((e) => setError(e.message));
    api<{ thresholds: Thresholds }>('/settings').then((s) => setThresholds(s.thresholds)).catch(() => {});
  }, [id]);

  const back = (
    <div className="flex gap-2">
      {v && mode === 'full' ? (
        <Button variant="outline" size="sm" asChild>
          <a href={`/dashboard/report?id=${encodeURIComponent(v.id)}`} target="_blank" rel="noreferrer">
            <FileText /> Audit report
          </a>
        </Button>
      ) : null}
      <Button variant="outline" size="sm" asChild>
        <a href={v?.status === 'pending_review' ? '/dashboard/verifications?status=pending_review' : '/dashboard/verifications'}>
          <ArrowLeft /> Back
        </a>
      </Button>
    </div>
  );

  return (
    <Shell
      active={v?.status === 'pending_review' ? 'queue' : 'verifications'}
      title={v ? `Verification ${shortId(v.id)}` : 'Verification report'}
      description={v ? `Submitted ${formatDate(v.created_at).date} at ${formatDate(v.created_at).time}` : undefined}
      actions={back}
    >
      {error ? (
        <Alert variant="destructive">
          <CircleAlert />
          <AlertTitle>Could not load this verification</AlertTitle>
          <AlertDescription>{error}</AlertDescription>
        </Alert>
      ) : !v ? (
        <div className="grid gap-6 lg:grid-cols-3">
          <Skeleton className="h-80 lg:col-span-2" />
          <Skeleton className="h-80" />
        </div>
      ) : (
        <div className="grid items-start gap-6 lg:grid-cols-3">
          <div className="space-y-6 lg:col-span-2">
            {mode === 'full' ? (
              <>
                <ChecksCard v={v} thresholds={thresholds} />
                {v.liveness_detail?.steps.length ? <LivenessCard detail={v.liveness_detail} /> : null}
              </>
            ) : (
              <DecisionOnlyCard v={v} />
            )}
            <ImagesCard v={v} showHeatmaps={mode === 'full'} />
          </div>
          <div className="space-y-6 lg:sticky lg:top-20">
            <ReviewCard v={v} onReviewed={setV} mode={mode} openedAt={openedAt.current} />
            <AuditTrail v={v} />
          </div>
        </div>
      )}
    </Shell>
  );
}
