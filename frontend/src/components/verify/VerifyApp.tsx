import * as React from 'react';
import { CircleAlert, RotateCcw } from 'lucide-react';

import { Button } from '@/components/ui/button';
import { Card, CardContent } from '@/components/ui/card';
import VerifyFlow from './VerifyFlow';

/** Never leave the customer with a blank page: show the error and a way out. */
class ErrorBoundary extends React.Component<{ children: React.ReactNode }, { error: Error | null }> {
  state = { error: null as Error | null };

  static getDerivedStateFromError(error: Error) {
    return { error };
  }

  componentDidCatch(error: Error, info: React.ErrorInfo) {
    console.error('TrueSelf verification crashed', error, info.componentStack);
  }

  render() {
    const { error } = this.state;
    if (!error) return this.props.children;
    return (
      <Card className="w-full max-w-md">
        <CardContent className="space-y-3 text-center">
          <CircleAlert className="mx-auto size-8 text-destructive" />
          <p className="font-medium">Something went wrong on this page.</p>
          <p className="text-sm text-muted-foreground">
            Reload to try again. If it keeps happening, update your browser or try another one.
          </p>
          <Button onClick={() => location.reload()}>
            <RotateCcw /> Reload
          </Button>
          {/* Technical detail for support / debugging on devices without a console */}
          <details className="text-left text-xs text-muted-foreground">
            <summary className="cursor-pointer">Technical details</summary>
            <pre className="mt-2 overflow-x-auto whitespace-pre-wrap break-words">
              {error.name}: {error.message}
              {'\n'}
              {navigator.userAgent}
            </pre>
          </details>
        </CardContent>
      </Card>
    );
  }
}

export default function VerifyApp() {
  return (
    <ErrorBoundary>
      <VerifyFlow />
    </ErrorBoundary>
  );
}
