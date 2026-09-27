import * as React from 'react';
import {
  ClipboardCheck,
  Download,
  Eye,
  EyeOff,
  ExternalLink,
  LayoutDashboard,
  Loader2,
  LogOut,
  ScanFace,
  ShieldCheck,
} from 'lucide-react';

import {
  Sidebar,
  SidebarContent,
  SidebarFooter,
  SidebarGroup,
  SidebarGroupContent,
  SidebarGroupLabel,
  SidebarHeader,
  SidebarInset,
  SidebarMenu,
  SidebarMenuBadge,
  SidebarMenuButton,
  SidebarMenuItem,
  SidebarProvider,
  SidebarTrigger,
} from '@/components/ui/sidebar';
import { Button } from '@/components/ui/button';
import { Separator } from '@/components/ui/separator';
import { Toaster } from '@/components/ui/sonner';
import { TooltipProvider } from '@/components/ui/tooltip';
import { api, API_URL, type Officer, type Verification } from '@/lib/api';
import { setExplainMode, useExplainMode } from '@/lib/explain-mode';

export type NavKey = 'overview' | 'verifications' | 'queue';

const NAV: { key: NavKey; label: string; href: string; icon: React.ElementType }[] = [
  { key: 'overview', label: 'Overview', href: '/dashboard', icon: LayoutDashboard },
  { key: 'verifications', label: 'Verifications', href: '/dashboard/verifications', icon: ScanFace },
  {
    key: 'queue',
    label: 'Review queue',
    href: '/dashboard/verifications?status=pending_review',
    icon: ClipboardCheck,
  },
];

/** Fired after an officer records a review, so the queue count refreshes. */
export const REVIEWED_EVENT = 'trueself:reviewed';

/** The signed-in officer; api() redirects to sign-in if there is none. */
function useOfficer() {
  const [officer, setOfficer] = React.useState<Officer | null>(null);
  React.useEffect(() => {
    api<Officer>('/auth/me').then(setOfficer).catch(() => {});
  }, []);
  return officer;
}

async function signOut() {
  await api('/auth/logout', { method: 'POST' }).catch(() => {});
  location.href = '/dashboard/login';
}

function usePendingCount(enabled: boolean) {
  const [count, setCount] = React.useState<number | null>(null);
  React.useEffect(() => {
    if (!enabled) return;
    const load = () =>
      api<Verification[]>('/verifications?status=pending_review')
        .then((rows) => setCount(rows.length))
        .catch(() => setCount(null));
    load();
    window.addEventListener(REVIEWED_EVENT, load);
    return () => window.removeEventListener(REVIEWED_EVENT, load);
  }, [enabled]);
  return count;
}

export function Shell({
  active,
  title,
  description,
  actions,
  children,
}: {
  active: NavKey;
  title: string;
  description?: string;
  actions?: React.ReactNode;
  children: React.ReactNode;
}) {
  const officer = useOfficer();
  const pending = usePendingCount(officer !== null);
  const mode = useExplainMode();

  // Render nothing of the dashboard (no sidebar, header or titles) until the
  // server confirms a signed-in officer; api() redirects to sign-in otherwise.
  if (!officer) {
    return (
      <div className="flex min-h-svh items-center justify-center" role="status" aria-label="Checking sign-in">
        <Loader2 className="size-6 animate-spin text-muted-foreground" />
      </div>
    );
  }

  return (
    <TooltipProvider>
      <SidebarProvider>
        <Sidebar collapsible="icon">
          <SidebarHeader className="px-4 py-5 group-data-[collapsible=icon]:px-2">
            <a href="/dashboard" className="flex items-center">
              <img
                src="/images/logo-full.png"
                alt="TrueSelf"
                className="h-7 w-auto group-data-[collapsible=icon]:hidden dark:h-8 dark:rounded-md dark:bg-white dark:px-1.5 dark:py-1"
              />
              <img
                src="/images/logo-mark.png"
                alt="TrueSelf"
                className="hidden size-8 group-data-[collapsible=icon]:block dark:rounded-md dark:bg-white dark:p-0.5"
              />
            </a>
          </SidebarHeader>
          <SidebarContent>
            <SidebarGroup>
              <SidebarGroupLabel>Compliance</SidebarGroupLabel>
              <SidebarGroupContent>
                <SidebarMenu className="gap-1">
                  {NAV.map((item) => (
                    <SidebarMenuItem key={item.key}>
                      <SidebarMenuButton
                        asChild
                        size="lg"
                        isActive={item.key === active}
                        tooltip={item.label}
                        className="h-10 data-[active=true]:bg-sidebar-primary data-[active=true]:text-sidebar-primary-foreground data-[active=true]:shadow-sm data-[active=true]:shadow-primary/30"
                      >
                        <a href={item.href}>
                          <item.icon />
                          <span>{item.label}</span>
                        </a>
                      </SidebarMenuButton>
                      {item.key === 'queue' && pending ? (
                        <SidebarMenuBadge className="top-2.5 rounded-full bg-warning/15 text-warning peer-data-[active=true]/menu-button:bg-white/20 peer-data-[active=true]/menu-button:text-white">
                          {pending}
                        </SidebarMenuBadge>
                      ) : null}
                    </SidebarMenuItem>
                  ))}
                </SidebarMenu>
              </SidebarGroupContent>
            </SidebarGroup>
          </SidebarContent>
          <SidebarFooter>
            {/* Explainability study (RQ5): switch what officers see, export their reviews. */}
            <SidebarGroupLabel>Study</SidebarGroupLabel>
            <SidebarMenu>
              <SidebarMenuItem>
                <SidebarMenuButton
                  tooltip={mode === 'full' ? 'Showing full explanations' : 'Showing decision only'}
                  onClick={() => setExplainMode(mode === 'full' ? 'minimal' : 'full')}
                >
                  {mode === 'full' ? <Eye /> : <EyeOff />}
                  <span>{mode === 'full' ? 'Full explanations' : 'Decision only'}</span>
                </SidebarMenuButton>
              </SidebarMenuItem>
              <SidebarMenuItem>
                <SidebarMenuButton asChild tooltip="Export reviews (CSV)">
                  <a href={`${API_URL}/api/study/export.csv`}>
                    <Download />
                    <span>Export reviews (CSV)</span>
                  </a>
                </SidebarMenuButton>
              </SidebarMenuItem>
              <SidebarMenuItem>
                <SidebarMenuButton asChild tooltip="Customer portal">
                  <a href="/" target="_blank" rel="noreferrer">
                    <ExternalLink />
                    <span>Customer portal</span>
                  </a>
                </SidebarMenuButton>
              </SidebarMenuItem>
            </SidebarMenu>
          </SidebarFooter>
        </Sidebar>

        <SidebarInset className="bg-background">
          <header className="sticky top-0 z-10 flex h-14 items-center gap-2 border-b bg-background/80 px-4 backdrop-blur md:px-8">
            <SidebarTrigger className="-ml-1" />
            <Separator orientation="vertical" className="mr-1 h-4!" />
            <span className="text-sm text-muted-foreground">Your KYC portal</span>
            <div className="ml-auto flex items-center gap-2">
              <span
                className="hidden items-center gap-1.5 rounded-full bg-primary px-3 py-1 text-xs font-medium text-primary-foreground sm:inline-flex"
                title={officer.email}
              >
                <ShieldCheck className="size-3.5" />
                {officer.name}
              </span>
              <Button variant="ghost" size="sm" onClick={signOut}>
                <LogOut /> <span className="hidden sm:inline">Sign out</span>
              </Button>
            </div>
          </header>

          <div className="mx-auto w-full max-w-6xl px-4 py-6 md:px-8 md:py-8">
            <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
              <div>
                <h1 className="font-heading text-2xl font-semibold tracking-tight text-brand">{title}</h1>
                {description ? <p className="mt-1 text-sm text-muted-foreground">{description}</p> : null}
              </div>
              {actions}
            </div>
            {children}
          </div>
        </SidebarInset>
      </SidebarProvider>
      <Toaster richColors position="top-right" />
    </TooltipProvider>
  );
}
