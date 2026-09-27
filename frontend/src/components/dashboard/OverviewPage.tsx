import * as React from 'react';
import { ArrowRight, CircleAlert, CircleCheck, CircleX, ScanFace } from 'lucide-react';

import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Card, CardAction, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Skeleton } from '@/components/ui/skeleton';
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table';
import { api, type CheckName, type Thresholds, type Verification } from '@/lib/api';
import { useExplainMode } from '@/lib/explain-mode';
import { cn } from '@/lib/utils';
import { Shell } from './Shell';
import { CHECK_LABEL, CHECKS, DecisionBadge, formatDate, shortId, StatusBadge } from '../status';

function Stat({
  label,
  value,
  icon: Icon,
  tone,
}: {
  label: string;
  value: number | undefined;
  icon: React.ElementType;
  tone: string;
}) {
  return (
    <Card size="sm">
      <CardContent className="flex items-center gap-4">
        <div className={cn('flex size-10 items-center justify-center rounded-lg', tone)}>
          <Icon className="size-5" />
        </div>
        <div>
          <p className="text-xs text-muted-foreground">{label}</p>
          {value === undefined ? (
            <Skeleton className="mt-1 h-7 w-10" />
          ) : (
            <p className="font-heading text-2xl font-semibold tabular-nums">{value}</p>
          )}
        </div>
      </CardContent>
    </Card>
  );
}

/** The most informative reason a case was referred: failures, then quality, then borderline, then checks not run. */
function mainReason(v: Verification) {
  const rank = (r: Verification['reasons'][number]) =>
    r.result === 'fail' ? 0 : r.check === 'quality' ? 1 : r.result === 'borderline' ? 2 : r.result === 'unavailable' ? 3 : 4;
  return [...v.reasons].sort((a, b) => rank(a) - rank(b)).find((r) => r.result !== 'pass');
}

const THRESHOLD_HELP: Record<CheckName, string> = {
  liveness: 'Head-movement checks passed — higher is better',
  antispoof: 'P(live), not a photo/screen/mask — higher is better',
  deepfake: 'P(fake) — lower is better',
  match: 'ArcFace cosine similarity',
};

function ThresholdsCard({ thresholds }: { thresholds: Thresholds | null }) {
  return (
    <Card>
      <CardHeader>
        <CardTitle>Decision rules</CardTitle>
        <CardDescription>Every check must pass to approve. Any failure rejects; anything else is referred.</CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        {CHECKS.map((k) => (
          <div key={k} className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <p className="text-sm font-medium">{CHECK_LABEL[k]}</p>
              <p className="text-xs text-muted-foreground">{THRESHOLD_HELP[k]}</p>
            </div>
            {thresholds ? (
              <div className="flex gap-1.5">
                <Badge className="rounded-full bg-success/12 text-success">
                  approve {k === 'deepfake' ? '≤' : '≥'} {thresholds[k].approve}
                </Badge>
                <Badge className="rounded-full bg-destructive/10 text-destructive">
                  reject {k === 'deepfake' ? '≥' : '≤'} {thresholds[k].reject}
                </Badge>
              </div>
            ) : (
              <Skeleton className="h-5 w-40" />
            )}
          </div>
        ))}
      </CardContent>
    </Card>
  );
}

export default function OverviewPage() {
  const [rows, setRows] = React.useState<Verification[] | null>(null);
  const [thresholds, setThresholds] = React.useState<Thresholds | null>(null);
  const [error, setError] = React.useState<string | null>(null);

  React.useEffect(() => {
    api<Verification[]>('/verifications').then(setRows).catch((e) => setError(e.message));
    api<{ thresholds: Thresholds }>('/settings')
      .then((s) => setThresholds(s.thresholds))
      .catch(() => {});
  }, []);

  const count = (fn: (v: Verification) => boolean) => rows?.filter(fn).length;
  const showWhy = useExplainMode() === 'full'; // decision-only study mode hides reasons
  const pending = rows?.filter((v) => v.status === 'pending_review') ?? [];

  return (
    <Shell
      active="overview"
      title="Overview"
      description="Every onboarding attempt is checked for liveness, deepfakes and a match with the ID document."
    >
      {error ? (
        <Alert variant="destructive" className="mb-6">
          <CircleAlert />
          <AlertTitle>Could not load verifications</AlertTitle>
          <AlertDescription>{error}</AlertDescription>
        </Alert>
      ) : null}

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Stat label="Total verifications" value={rows?.length} icon={ScanFace} tone="bg-primary/10 text-primary" />
        <Stat label="Approved" value={count((v) => v.final_decision === 'approve' && v.status !== 'pending_review')} icon={CircleCheck} tone="bg-success/12 text-success" />
        <Stat label="Rejected" value={count((v) => v.final_decision === 'reject' && v.status !== 'pending_review')} icon={CircleX} tone="bg-destructive/10 text-destructive" />
        <Stat label="Awaiting review" value={rows ? pending.length : undefined} icon={CircleAlert} tone="bg-warning/15 text-warning" />
      </div>

      <div className="mt-6 grid gap-6 lg:grid-cols-5">
        <Card className="lg:col-span-3">
          <CardHeader>
            <CardTitle>Review queue</CardTitle>
            <CardDescription>Referred cases waiting for an officer.</CardDescription>
            <CardAction>
              <Button variant="ghost" size="sm" asChild>
                <a href="/dashboard/verifications?status=pending_review">
                  View all <ArrowRight />
                </a>
              </Button>
            </CardAction>
          </CardHeader>
          <CardContent>
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Date</TableHead>
                  <TableHead>Reference</TableHead>
                  {showWhy ? <TableHead>Why</TableHead> : null}
                </TableRow>
              </TableHeader>
              <TableBody>
                {!rows
                  ? Array.from({ length: 4 }).map((_, i) => (
                      <TableRow key={i}>
                        <TableCell colSpan={3}><Skeleton className="h-8 w-full" /></TableCell>
                      </TableRow>
                    ))
                  : pending.slice(0, 6).map((v) => {
                      const d = formatDate(v.created_at);
                      const why = mainReason(v);
                      return (
                        <TableRow key={v.id} className="cursor-pointer" onClick={() => (location.href = `/dashboard/case?id=${v.id}`)}>
                          <TableCell>
                            <div className="text-sm">{d.date}</div>
                            <div className="text-xs text-muted-foreground">{d.time}</div>
                          </TableCell>
                          <TableCell className="font-mono text-xs">{shortId(v.id)}</TableCell>
                          {showWhy ? (
                            <TableCell className="max-w-64 truncate text-sm text-muted-foreground">
                              {why?.message ?? '—'}
                            </TableCell>
                          ) : null}
                        </TableRow>
                      );
                    })}
              </TableBody>
            </Table>
            {rows && pending.length === 0 ? (
              <p className="py-8 text-center text-sm text-muted-foreground">Nothing to review.</p>
            ) : null}
          </CardContent>
        </Card>

        <Card className="lg:col-span-2">
          <CardHeader>
            <CardTitle>Recent activity</CardTitle>
            <CardDescription>Latest onboarding attempts.</CardDescription>
          </CardHeader>
          <CardContent className="space-y-1">
            {!rows
              ? Array.from({ length: 4 }).map((_, i) => <Skeleton key={i} className="h-10 w-full" />)
              : rows.slice(0, 6).map((v) => {
                  const d = formatDate(v.created_at);
                  return (
                    <a
                      key={v.id}
                      href={`/dashboard/case?id=${v.id}`}
                      className="-mx-2 flex items-center justify-between gap-3 rounded-md px-2 py-2 hover:bg-muted"
                    >
                      <div>
                        <div className="text-sm">{d.date}</div>
                        <div className="text-xs text-muted-foreground">{d.time}</div>
                      </div>
                      {v.status === 'pending_review' ? (
                        <StatusBadge status={v.status} decision={v.final_decision} />
                      ) : (
                        <DecisionBadge decision={v.final_decision} />
                      )}
                    </a>
                  );
                })}
            {rows && rows.length === 0 ? (
              <p className="py-8 text-center text-sm text-muted-foreground">No verifications yet.</p>
            ) : null}
          </CardContent>
        </Card>

        <div className="lg:col-span-5">
          {showWhy ? <ThresholdsCard thresholds={thresholds} /> : null}
        </div>
      </div>
    </Shell>
  );
}
