import * as React from 'react';

/**
 * Explainability study (RQ5): officers review cases either with the full
 * explanation (scores, thresholds, reasons, heatmaps, head-movement frames) or
 * with the decision only. Stored per browser; the mode is saved with each review.
 */
export type ExplainMode = 'full' | 'minimal';

const KEY = 'trueself.explainMode';
const EVENT = 'trueself:explain-mode';

export function getExplainMode(): ExplainMode {
  try {
    return localStorage.getItem(KEY) === 'minimal' ? 'minimal' : 'full';
  } catch {
    return 'full';
  }
}

export function setExplainMode(mode: ExplainMode) {
  try {
    localStorage.setItem(KEY, mode);
  } catch {
    /* private mode / storage blocked: the switch still works for this page */
  }
  window.dispatchEvent(new CustomEvent(EVENT, { detail: mode }));
}

export function useExplainMode(): ExplainMode {
  const [mode, setMode] = React.useState<ExplainMode>(getExplainMode);
  React.useEffect(() => {
    const onLocal = (e: Event) => setMode((e as CustomEvent<ExplainMode>).detail);
    const onStorage = (e: StorageEvent) => e.key === KEY && setMode(getExplainMode());
    window.addEventListener(EVENT, onLocal);
    window.addEventListener('storage', onStorage);
    return () => {
      window.removeEventListener(EVENT, onLocal);
      window.removeEventListener('storage', onStorage);
    };
  }, []);
  return mode;
}
