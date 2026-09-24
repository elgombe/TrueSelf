import * as React from 'react';
import {
  Camera,
  Check,
  CircleAlert,
  Clock,
  IdCard,
  Loader2,
  Lock,
  RotateCcw,
  ShieldCheck,
  Upload,
  X,
} from 'lucide-react';

import { Alert, AlertDescription } from '@/components/ui/alert';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardFooter, CardHeader, CardTitle } from '@/components/ui/card';
import { api, type Decision, type VerifyResponse } from '@/lib/api';
import { cn } from '@/lib/utils';

type Step = 0 | 1 | 2;
const STEPS = ['ID document', 'Selfie', 'Result'];

function Stepper({ step }: { step: Step }) {
  return (
    <ol className="flex items-center gap-2">
      {STEPS.map((label, i) => {
        const done = i < step;
        const current = i === step;
        return (
          <li key={label} className="flex flex-1 items-center gap-2">
            <span
              className={cn(
                'flex size-7 shrink-0 items-center justify-center rounded-full text-xs font-semibold transition-colors',
                done && 'bg-success text-white',
                current && 'bg-primary text-primary-foreground shadow-md shadow-primary/30',
                !done && !current && 'bg-muted text-muted-foreground',
              )}
            >
              {done ? <Check className="size-4" /> : i + 1}
            </span>
            <span className={cn('text-xs font-medium', current ? 'text-foreground' : 'text-muted-foreground', 'hidden sm:inline')}>
              {label}
            </span>
            {i < STEPS.length - 1 ? <span className={cn('h-px flex-1', done ? 'bg-success' : 'bg-border')} /> : null}
          </li>
        );
      })}
    </ol>
  );
}

function IdStep({ file, onFile, onNext }: { file: File | null; onFile: (f: File | null) => void; onNext: () => void }) {
  const inputRef = React.useRef<HTMLInputElement>(null);
  const preview = React.useMemo(() => (file ? URL.createObjectURL(file) : null), [file]);
  React.useEffect(() => () => void (preview && URL.revokeObjectURL(preview)), [preview]);

  return (
    <>
      <CardHeader>
        <CardTitle className="text-lg">Photograph your national ID</CardTitle>
        <CardDescription>Place it on a flat, dark surface in good light. Make sure your photo on the card is clear.</CardDescription>
      </CardHeader>
      <CardContent>
        <input
          ref={inputRef}
          type="file"
          accept="image/*"
          capture="environment"
          className="hidden"
          onChange={(e) => onFile(e.target.files?.[0] ?? null)}
        />
        {preview ? (
          <div className="overflow-hidden rounded-xl ring-1 ring-foreground/10">
            <img src={preview} alt="Your ID document" className="aspect-[1.586] w-full bg-muted object-contain" />
          </div>
        ) : (
          <button
            type="button"
            onClick={() => inputRef.current?.click()}
            className="flex aspect-[1.586] w-full flex-col items-center justify-center gap-3 rounded-xl border-2 border-dashed border-primary/30 bg-primary/5 text-center transition-colors hover:border-primary/60 hover:bg-primary/10"
          >
            <span className="flex size-12 items-center justify-center rounded-full bg-primary/10 text-primary">
              <IdCard className="size-6" />
            </span>
            <span className="text-sm font-medium">Take a photo or upload</span>
            <span className="text-xs text-muted-foreground">JPG or PNG, up to 10 MB</span>
          </button>
        )}
      </CardContent>
      <CardFooter className="gap-2">
        {file ? (
          <Button variant="outline" onClick={() => inputRef.current?.click()}>
            <RotateCcw /> Retake
          </Button>
        ) : (
          <Button variant="outline" onClick={() => inputRef.current?.click()}>
            <Upload /> Choose photo
          </Button>
        )}
        <Button className="ml-auto" disabled={!file} onClick={onNext}>
          Continue
        </Button>
      </CardFooter>
    </>
  );
}

function SelfieStep({
  selfie,
  onSelfie,
  onBack,
  onSubmit,
  submitting,
  error,
}: {
  selfie: Blob | null;
  onSelfie: (b: Blob | null) => void;
  onBack: () => void;
  onSubmit: () => void;
  submitting: boolean;
  error: string | null;
}) {
  const videoRef = React.useRef<HTMLVideoElement>(null);
  const streamRef = React.useRef<MediaStream | null>(null);
  const [cameraOn, setCameraOn] = React.useState(false);
  const [cameraError, setCameraError] = React.useState<string | null>(null);
  const preview = React.useMemo(() => (selfie ? URL.createObjectURL(selfie) : null), [selfie]);
  React.useEffect(() => () => void (preview && URL.revokeObjectURL(preview)), [preview]);

  const stop = React.useCallback(() => {
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    setCameraOn(false);
  }, []);
  React.useEffect(() => stop, [stop]);

  const start = async () => {
    setCameraError(null);
    onSelfie(null);
    try {
      // The selfie must come from the live camera, never an uploaded file.
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 960 } },
        audio: false,
      });
      streamRef.current = stream;
      setCameraOn(true);
      requestAnimationFrame(() => {
        if (videoRef.current) videoRef.current.srcObject = stream;
      });
    } catch {
      setCameraError('We could not open your camera. Allow camera access in your browser and try again.');
    }
  };

  const capture = () => {
    const video = videoRef.current;
    if (!video) return;
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext('2d')!.drawImage(video, 0, 0);
    canvas.toBlob((b) => {
      onSelfie(b);
      stop();
    }, 'image/jpeg', 0.92);
  };

  return (
    <>
      <CardHeader>
        <CardTitle className="text-lg">Take a selfie</CardTitle>
        <CardDescription>Look straight at the camera with your face inside the oval. Remove glasses, hats and masks.</CardDescription>
      </CardHeader>
      <CardContent className="space-y-3">
        <div className="relative aspect-[3/4] overflow-hidden rounded-xl bg-brand/95">
          {cameraOn ? (
            <video ref={videoRef} autoPlay playsInline muted className="size-full -scale-x-100 object-cover" />
          ) : preview ? (
            <img src={preview} alt="Your selfie" className="size-full -scale-x-100 object-cover" />
          ) : (
            <div className="flex size-full flex-col items-center justify-center gap-3 text-white/80">
              <Camera className="size-8" />
              <span className="text-sm">Your camera preview will appear here</span>
            </div>
          )}
          {cameraOn ? (
            <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
              <div className="aspect-[3/4] w-3/5 rounded-[50%] border-[3px] border-white/90 shadow-[0_0_0_9999px_rgba(8,20,48,0.55)]" />
            </div>
          ) : null}
        </div>
        {cameraError ? (
          <Alert variant="destructive">
            <CircleAlert />
            <AlertDescription>{cameraError}</AlertDescription>
          </Alert>
        ) : null}
        {error ? (
          <Alert variant="destructive">
            <CircleAlert />
            <AlertDescription>{error}</AlertDescription>
          </Alert>
        ) : null}
      </CardContent>
      <CardFooter className="flex-wrap gap-2">
        <Button variant="ghost" onClick={() => { stop(); onBack(); }} disabled={submitting}>
          Back
        </Button>
        <div className="ml-auto flex gap-2">
          {cameraOn ? (
            <Button onClick={capture}>
              <Camera /> Capture
            </Button>
          ) : selfie ? (
            <>
              <Button variant="outline" onClick={start} disabled={submitting}>
                <RotateCcw /> Retake
              </Button>
              <Button onClick={onSubmit} disabled={submitting}>
                {submitting ? <Loader2 className="animate-spin" /> : <ShieldCheck />}
                {submitting ? 'Verifying…' : 'Verify me'}
              </Button>
            </>
          ) : (
            <Button onClick={start}>
              <Camera /> Open camera
            </Button>
          )}
        </div>
      </CardFooter>
    </>
  );
}

const RESULT: Record<Decision, { icon: React.ElementType; title: string; body: string; tone: string }> = {
  approve: {
    icon: Check,
    title: 'You are verified',
    body: 'Your identity has been confirmed. You can continue opening your account.',
    tone: 'bg-success/12 text-success',
  },
  refer: {
    icon: Clock,
    title: 'We need to take a closer look',
    body: 'A member of our team will review your application and contact you. You do not need to do anything now.',
    tone: 'bg-warning/15 text-warning',
  },
  reject: {
    icon: X,
    title: 'We could not verify you',
    body: 'If you believe this is a mistake, contact support with the reference below and ask for a manual review.',
    tone: 'bg-destructive/10 text-destructive',
  },
};

function ResultStep({ result, onRestart }: { result: VerifyResponse; onRestart: () => void }) {
  const r = RESULT[result.decision];
  return (
    <>
      <CardContent className="flex flex-col items-center pt-4 text-center">
        <span className={cn('flex size-16 items-center justify-center rounded-full', r.tone)}>
          <r.icon className="size-8" />
        </span>
        <h2 className="mt-4 font-heading text-xl font-semibold text-brand">{r.title}</h2>
        <p className="mt-2 max-w-sm text-sm text-muted-foreground">{r.body}</p>

        <div className="mt-6 w-full rounded-lg bg-muted/60 p-4 text-left">
          <p className="mb-2 text-xs font-medium tracking-wide text-muted-foreground uppercase">What we found</p>
          <ul className="space-y-1.5 text-sm">
            {result.reasons.map((reason) => (
              <li key={reason} className="flex gap-2">
                <span className="mt-2 size-1.5 shrink-0 rounded-full bg-muted-foreground/50" />
                {reason}
              </li>
            ))}
          </ul>
        </div>
        <p className="mt-4 text-xs text-muted-foreground">
          Reference <span className="font-mono text-foreground">{result.id}</span>
        </p>
      </CardContent>
      <CardFooter>
        <Button variant="outline" className="w-full" onClick={onRestart}>
          Start again
        </Button>
      </CardFooter>
    </>
  );
}

export default function VerifyFlow() {
  const [step, setStep] = React.useState<Step>(0);
  const [idFile, setIdFile] = React.useState<File | null>(null);
  const [selfie, setSelfie] = React.useState<Blob | null>(null);
  const [submitting, setSubmitting] = React.useState(false);
  const [error, setError] = React.useState<string | null>(null);
  const [result, setResult] = React.useState<VerifyResponse | null>(null);

  const submit = async () => {
    if (!idFile || !selfie) return;
    setSubmitting(true);
    setError(null);
    const form = new FormData();
    form.append('id_document', idFile);
    form.append('selfie', selfie, 'selfie.jpg');
    try {
      setResult(await api<VerifyResponse>('/verify', { method: 'POST', body: form }));
      setStep(2);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setSubmitting(false);
    }
  };

  const restart = () => {
    setIdFile(null);
    setSelfie(null);
    setResult(null);
    setError(null);
    setStep(0);
  };

  return (
    <div className="w-full max-w-md space-y-5">
      <Stepper step={step} />
      <Card className="shadow-xl shadow-brand/5">
        {step === 0 ? (
          <IdStep file={idFile} onFile={setIdFile} onNext={() => setStep(1)} />
        ) : step === 1 ? (
          <SelfieStep
            selfie={selfie}
            onSelfie={setSelfie}
            onBack={() => setStep(0)}
            onSubmit={submit}
            submitting={submitting}
            error={error}
          />
        ) : result ? (
          <ResultStep result={result} onRestart={restart} />
        ) : null}
      </Card>
      <p className="flex items-center justify-center gap-1.5 text-xs text-muted-foreground">
        <Lock className="size-3" />
        Your images are used only to verify your identity.
      </p>
    </div>
  );
}
