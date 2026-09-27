import * as React from 'react';
import { CircleAlert, Loader2, LogIn } from 'lucide-react';

import { Alert, AlertDescription } from '@/components/ui/alert';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardFooter, CardHeader, CardTitle } from '@/components/ui/card';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { api, type Officer } from '@/lib/api';

/** Only return to dashboard pages after sign-in (no open redirect). */
function safeNext() {
  const next = new URLSearchParams(location.search).get('next') || '/dashboard';
  return next.startsWith('/dashboard') && !next.startsWith('//') ? next : '/dashboard';
}

export default function LoginPage() {
  const [email, setEmail] = React.useState('');
  const [password, setPassword] = React.useState('');
  const [busy, setBusy] = React.useState(false);
  const [error, setError] = React.useState<string | null>(null);

  // Already signed in? Go straight through.
  React.useEffect(() => {
    api<Officer>('/auth/me').then(() => location.replace(safeNext())).catch(() => {});
  }, []);

  const submit = async (e: React.SyntheticEvent<HTMLFormElement>) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await api<Officer>('/auth/login', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ email, password }),
      });
      location.replace(safeNext());
    } catch (err) {
      setError((err as Error).message);
      setPassword('');
      setBusy(false);
    }
  };

  return (
    <div className="flex min-h-svh items-center justify-center bg-gradient-to-b from-primary/8 via-background to-background px-4">
      <div className="w-full max-w-sm space-y-6">
        <div className="flex justify-center">
          <img src="/images/logo-full.png" alt="TrueSelf" className="h-9 w-auto dark:rounded-md dark:bg-white dark:px-2 dark:py-1" />
        </div>
        <Card className="shadow-xl shadow-brand/5">
          <form onSubmit={submit}>
            <CardHeader>
              <CardTitle className="text-lg">Compliance sign-in</CardTitle>
              <CardDescription>For compliance officers only. Access is logged.</CardDescription>
            </CardHeader>
            <CardContent className="space-y-4 py-4">
              <div className="space-y-1.5">
                <Label htmlFor="email">Email</Label>
                <Input id="email" type="email" autoComplete="username" required autoFocus
                  value={email} onChange={(e) => setEmail(e.target.value)} />
              </div>
              <div className="space-y-1.5">
                <Label htmlFor="password">Password</Label>
                <Input id="password" type="password" autoComplete="current-password" required
                  value={password} onChange={(e) => setPassword(e.target.value)} />
              </div>
              {error ? (
                <Alert variant="destructive">
                  <CircleAlert />
                  <AlertDescription>{error}</AlertDescription>
                </Alert>
              ) : null}
            </CardContent>
            <CardFooter>
              <Button type="submit" className="w-full" disabled={busy}>
                {busy ? <Loader2 className="animate-spin" /> : <LogIn />} Sign in
              </Button>
            </CardFooter>
          </form>
        </Card>
        <p className="text-center text-xs text-muted-foreground">
          No account? Ask your administrator. Accounts are created on the server.
        </p>
      </div>
    </div>
  );
}
