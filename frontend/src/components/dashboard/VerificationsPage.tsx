import * as React from 'react';
import { ChevronRight, CircleAlert, Search } from 'lucide-react';

import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert';
import { Card, CardContent } from '@/components/ui/card';
import { Input } from '@/components/ui/input';
import { Skeleton } from '@/components/ui/skeleton';
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table';
import { Tabs, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { api, type CheckName, type Verification } from '@/lib/api';
import { useExplainMode } from '@/lib/explain-mode';
import { cn } from '@/lib/utils';
import { Shell } from './Shell';
import { CHECK_LABEL, CHECKS, DecisionBadge, formatDate, formatScore, RESULT_STYLE, shortId, StatusBadge } from '../status';

const FILTERS = [
  { value: 'all', label: 'All' },
  { value: 'pending_review', label: 'Awaiting review' },
  { value: 'auto', label: 'Automatic' },
  { value: 'reviewed', label: 'Reviewed' },
] as const;
type Filter = (typeof FILTERS)[number]['value'];

function ScoreCell({ v, check }: { v: Verification; check: CheckName }) {
  const result = v.reasons.find((r) => r.check === check)?.result ?? 'unavailable';
  const style = RESULT_STYLE[result];
  return (
    <span className={cn('inline-flex items-center gap-1.5 tabular-nums', style.className)}>
      <span className={cn('size-1.5 rounded-full', style.dot)} />
      {formatScore(v.scores[check])}
    </span>
  );
}

export default function VerificationsPage() {
  const [filter, setFilter] = React.useState<Filter>(() => {
    const s = new URLSearchParams(location.search).get('status');
    return FILTERS.some((f) => f.value === s) ? (s as Filter) : 'all';
  });
  const [query, setQuery] = React.useState('');
  const checks = useExplainMode() === 'full' ? CHECKS : []; // decision-only study mode hides the scores
  const [rows, setRows] = React.useState<Verification[] | null>(null);
  const [error, setError] = React.useState<string | null>(null);

  React.useEffect(() => {
    api<Verification[]>('/verifications').then(setRows).catch((e) => setError(e.message));
  }, []);

  const changeFilter = (value: string) => {
    setFilter(value as Filter);
    const url = new URL(location.href);
    if (value === 'all') url.searchParams.delete('status');
    else url.searchParams.set('status', value);
    history.replaceState(null, '', url);
  };

  const q = query.trim().toLowerCase();
  const visible = (rows ?? []).filter(
    (v) => (filter === 'all' || v.status === filter) && (!q || v.id.toLowerCase().includes(q)),
  );
  const countFor = (f: Filter) => rows?.filter((v) => f === 'all' || v.status === f).length;

  return (
    <Shell
      active={filter === 'pending_review' ? 'queue' : 'verifications'}
      title={filter === 'pending_review' ? 'Review queue' : 'Verifications'}
      description="Scores from each check, the system's decision and any officer review."
    >
      {error ? (
        <Alert variant="destructive" className="mb-6">
          <CircleAlert />
          <AlertTitle>Could not load verifications</AlertTitle>
          <AlertDescription>{error}</AlertDescription>
        </Alert>
      ) : null}

      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <Tabs value={filter} onValueChange={changeFilter} className="max-w-full overflow-x-auto">
          <TabsList>
            {FILTERS.map((f) => (
              <TabsTrigger key={f.value} value={f.value} className="gap-1.5">
                {f.label}
                {rows ? <span className="text-xs text-muted-foreground tabular-nums">{countFor(f.value)}</span> : null}
              </TabsTrigger>
            ))}
          </TabsList>
        </Tabs>
        <div className="relative w-full sm:w-64">
          <Search className="pointer-events-none absolute top-1/2 left-2.5 size-4 -translate-y-1/2 text-muted-foreground" />
          <Input
            placeholder="Search reference…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            className="bg-card pl-8"
          />
        </div>
      </div>

      <Card className="py-0">
        <CardContent className="px-0">
          <Table>
            <TableHeader>
              <TableRow className="hover:bg-transparent">
                <TableHead className="pl-4">Date</TableHead>
                <TableHead>Reference</TableHead>
                {checks.map((k) => (
                  <TableHead key={k}>{CHECK_LABEL[k]}</TableHead>
                ))}
                <TableHead>System decision</TableHead>
                <TableHead>Outcome</TableHead>
                <TableHead className="w-8" />
              </TableRow>
            </TableHeader>
            <TableBody>
              {!rows && !error
                ? Array.from({ length: 6 }).map((_, i) => (
                    <TableRow key={i}>
                      <TableCell colSpan={5 + checks.length} className="px-4"><Skeleton className="h-8 w-full" /></TableCell>
                    </TableRow>
                  ))
                : visible.map((v) => {
                    const d = formatDate(v.created_at);
                    return (
                      <TableRow
                        key={v.id}
                        className="cursor-pointer"
                        onClick={() => (location.href = `/dashboard/case?id=${v.id}`)}
                      >
                        <TableCell className="pl-4">
                          <div>{d.date}</div>
                          <div className="text-xs text-muted-foreground">{d.time}</div>
                        </TableCell>
                        <TableCell className="font-mono text-xs">{shortId(v.id)}</TableCell>
                        {checks.map((k) => (
                          <TableCell key={k}><ScoreCell v={v} check={k} /></TableCell>
                        ))}
                        <TableCell><DecisionBadge decision={v.decision} /></TableCell>
                        <TableCell><StatusBadge status={v.status} decision={v.final_decision} /></TableCell>
                        <TableCell><ChevronRight className="size-4 text-muted-foreground" /></TableCell>
                      </TableRow>
                    );
                  })}
            </TableBody>
          </Table>
          {rows && visible.length === 0 ? (
            <p className="py-12 text-center text-sm text-muted-foreground">No verifications match.</p>
          ) : null}
        </CardContent>
      </Card>
    </Shell>
  );
}
