import { Badge } from '@/components/ui/badge';
import { cn } from '@/lib/utils';
import type { CheckName, CheckResult, Decision, Status } from '@/lib/api';

const DECISION: Record<Decision, { label: string; className: string }> = {
  approve: { label: 'Approved', className: 'bg-success/12 text-success' },
  reject: { label: 'Rejected', className: 'bg-destructive/10 text-destructive' },
  refer: { label: 'Manual review', className: 'bg-warning/15 text-warning' },
};

export function DecisionBadge({ decision, className }: { decision: Decision; className?: string }) {
  const d = DECISION[decision];
  return <Badge className={cn('rounded-md', d.className, className)}>{d.label}</Badge>;
}

export function StatusBadge({ status, decision }: { status: Status; decision: Decision }) {
  if (status === 'pending_review') {
    return (
      <Badge variant="outline" className="rounded-md border-warning/40 text-warning">
        Awaiting review
      </Badge>
    );
  }
  return (
    <span className="inline-flex items-center gap-1.5">
      <DecisionBadge decision={decision} />
      <span className="text-xs text-muted-foreground">
        {status === 'reviewed' ? 'by officer' : 'automatic'}
      </span>
    </span>
  );
}

/** Display order of the checks everywhere in the dashboard. */
export const CHECKS: CheckName[] = ['liveness', 'antispoof', 'deepfake', 'match'];

export const CHECK_LABEL: Record<CheckName, string> = {
  liveness: 'Liveness',
  antispoof: 'Anti-spoofing',
  deepfake: 'Deepfake',
  match: 'Face match',
};

export const RESULT_STYLE: Record<CheckResult, { label: string; className: string; dot: string }> = {
  pass: { label: 'Pass', className: 'text-success', dot: 'bg-success' },
  fail: { label: 'Fail', className: 'text-destructive', dot: 'bg-destructive' },
  borderline: { label: 'Borderline', className: 'text-warning', dot: 'bg-warning' },
  unavailable: { label: 'Not run', className: 'text-muted-foreground', dot: 'bg-muted-foreground/40' },
};

export function formatScore(score: number | null) {
  return score == null ? '—' : score.toFixed(2);
}

export function formatDate(iso: string) {
  const d = new Date(iso);
  return {
    date: d.toLocaleDateString(undefined, { day: '2-digit', month: 'short', year: 'numeric' }),
    time: d.toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' }),
  };
}

export function shortId(id: string) {
  return id.slice(0, 8).toUpperCase();
}
