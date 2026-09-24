import * as React from 'react';
import { Camera, Loader2 } from 'lucide-react';

import { Button } from '@/components/ui/button';
import { captureFrame, openCamera } from './liveness';

/**
 * In-page rear camera for the ID photo. Opening the phone's camera app via
 * <input capture> sends the browser to the background, and low-memory phones
 * often discard the tab, losing the photo; capturing here avoids that.
 */
export function IdCamera({ onCapture, onError }: { onCapture: (f: File) => void; onError: (msg: string) => void }) {
  const videoRef = React.useRef<HTMLVideoElement>(null);
  const [ready, setReady] = React.useState(false);
  const [busy, setBusy] = React.useState(false);

  React.useEffect(() => {
    let cancelled = false;
    let stream: MediaStream | null = null;
    openCamera({ facingMode: { ideal: 'environment' }, width: { ideal: 1920 }, height: { ideal: 1080 } })
      .then(async (s) => {
        stream = s;
        if (cancelled) return s.getTracks().forEach((t) => t.stop());
        const video = videoRef.current!;
        video.srcObject = s;
        await video.play().catch(() => {});
        setReady(true);
      })
      .catch((e: Error) => !cancelled && onError(`${e.message} You can also upload a photo instead.`));
    return () => {
      cancelled = true;
      stream?.getTracks().forEach((t) => t.stop());
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const capture = async () => {
    setBusy(true);
    try {
      const blob = await captureFrame(videoRef.current!);
      onCapture(new File([blob], 'id-document.jpg', { type: 'image/jpeg' }));
    } catch {
      onError('Could not take the photo. Please try again.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-3">
      <div className="relative aspect-[3/4] overflow-hidden rounded-xl bg-brand sm:aspect-[4/3]">
        <video ref={videoRef} autoPlay playsInline muted className="size-full object-cover" />
        {/* ID-card guide (ISO/IEC 7810 ID-1 aspect ratio) with a dimmed surround */}
        <div className="pointer-events-none absolute inset-0 flex items-center justify-center p-5">
          <div className="aspect-[1.586] w-full rounded-xl border-[3px] border-white/90 shadow-[0_0_0_9999px_rgba(8,20,48,0.55)]" />
        </div>
        <p className="absolute inset-x-0 top-0 p-4 text-center text-sm font-medium text-white drop-shadow">
          {ready ? 'Fit your ID inside the frame' : 'Starting camera…'}
        </p>
      </div>
      <Button className="w-full" size="lg" onClick={capture} disabled={!ready || busy}>
        {busy ? <Loader2 className="animate-spin" /> : <Camera />} Take photo
      </Button>
    </div>
  );
}
