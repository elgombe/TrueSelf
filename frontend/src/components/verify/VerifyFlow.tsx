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
import { IdCamera } from './IdCamera';
import { LivenessCamera, type LivenessResult } from './LivenessCamera';

type Step = 0 | 1 | 2;
const STEPS = ['ID document', 'Liveness', 'Result'];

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
  const [cameraOn, setCameraOn] = React.useState(false);
  const [error, setError] = React.useState<string | null>(null);
  const preview = React.useMemo(() => (file ? URL.createObjectURL(file) : null), [file]);
  React.useEffect(() => () => void (preview && URL.revokeObjectURL(preview)), [preview]);

  const startCamera = () => {
    setError(null);
    onFile(null);
    setCameraOn(true);
  };
  // No `capture` attribute: that launches the camera app, and low-memory phones
  // often discard the backgrounded tab. Upload is the gallery/file fallback.
  const upload = () => {
    setError(null);
    setCameraOn(false);
    inputRef.current?.click();
  };

  return (
    <>
      <CardHeader>
        <CardTitle className="text-lg">Photograph your national ID</CardTitle>
        <CardDescription>Place it on a flat, dark surface in good light. Make sure your photo on the card is clear.</CardDescription>
      </CardHeader>
      <CardContent className="space-y-3">
        <input
          ref={inputRef}
          type="file"
          accept="image/*"
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) onFile(f);
            e.target.value = ''; // allow choosing the same file again
          }}
        />
        {cameraOn ? (
          <IdCamera
            onCapture={(f) => {
              setCameraOn(false);
              onFile(f);
            }}
            onError={(msg) => {
              setCameraOn(false);
              setError(msg);
            }}
          />
        ) : preview ? (
          <div className="overflow-hidden rounded-xl ring-1 ring-foreground/10">
            <img src={preview} alt="Your ID document" className="aspect-[1.586] w-full bg-muted object-contain" />
          </div>
        ) : (
          <button
            type="button"
            onClick={startCamera}
            className="flex aspect-[1.586] w-full flex-col items-center justify-center gap-3 rounded-xl border-2 border-dashed border-primary/30 bg-primary/5 text-center transition-colors hover:border-primary/60 hover:bg-primary/10"
          >
            <span className="flex size-12 items-center justify-center rounded-full bg-primary/10 text-primary">
              <IdCard className="size-6" />
            </span>
            <span className="text-sm font-medium">Take a photo of your ID</span>
            <span className="text-xs text-muted-foreground">Uses your phone's back camera</span>
          </button>
        )}
        {error ? (
          <Alert variant="destructive">
            <CircleAlert />
            <AlertDescription>{error}</AlertDescription>
          </Alert>
        ) : null}
      </CardContent>
      <CardFooter className="flex-wrap gap-2">
        {file ? (
          <Button variant="outline" onClick={startCamera}>
            <RotateCcw /> Retake
          </Button>
        ) : cameraOn ? (
          <Button variant="ghost" onClick={() => setCameraOn(false)}>
            Cancel
          </Button>
        ) : null}
        <Button variant="ghost" onClick={upload}>
          <Upload /> Upload instead
        </Button>
        <Button className="ml-auto" disabled={!file} onClick={onNext}>
          Continue
        </Button>
      </CardFooter>
    </>
  );
}

const HOW_IT_WORKS = [
  'Look straight at the camera with your face in the oval',
  'Follow the arrows: turn left, right or look up, in the order shown',
  'Each photo is taken automatically when you hold the position',
];

function SelfieStep({
  capture,
  onCapture,
  onBack,
  onSubmit,
  submitting,
  error,
}: {
  capture: LivenessResult | null;
  onCapture: (r: LivenessResult | null) => void;
  onBack: () => void;
  onSubmit: () => void;
  submitting: boolean;
  error: string | null;
}) {
  const [attempt, setAttempt] = React.useState(0); // bump to remount the camera with a new challenge
  const [capturing, setCapturing] = React.useState(false);
  const [cameraError, setCameraError] = React.useState<string | null>(null);
  const preview = React.useMemo(() => (capture ? URL.createObjectURL(capture.selfie) : null), [capture]);
  React.useEffect(() => () => void (preview && URL.revokeObjectURL(preview)), [preview]);

  const start = () => {
    setCameraError(null);
    onCapture(null);
    setAttempt((a) => a + 1);
    setCapturing(true);
  };

  return (
    <>
      <CardHeader>
        <CardTitle className="text-lg">Liveness check</CardTitle>
        <CardDescription>
          We'll ask you to move your head in a random order to confirm you're a real person. Remove glasses, hats and
          masks.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-3">
        {capturing ? (
          <LivenessCamera
            key={attempt}
            onComplete={(r) => {
              setCapturing(false);
              onCapture(r);
            }}
            onError={(msg) => {
              setCapturing(false);
              setCameraError(msg);
            }}
          />
        ) : preview ? (
          <div className="relative aspect-[3/4] overflow-hidden rounded-xl bg-brand">
            <img src={preview} alt="Your selfie" className="size-full -scale-x-100 object-cover" />
            <div className="absolute inset-x-0 bottom-0 flex items-center gap-2 bg-gradient-to-t from-black/70 to-transparent p-4 pt-10 text-sm font-medium text-white">
              <span className="flex size-6 items-center justify-center rounded-full bg-success">
                <Check className="size-4" />
              </span>
              Liveness check complete
            </div>
          </div>
        ) : (
          <div className="rounded-xl bg-muted/60 p-4">
            <p className="mb-3 text-sm font-medium">How it works</p>
            <ol className="space-y-2.5">
              {HOW_IT_WORKS.map((text, i) => (
                <li key={text} className="flex gap-3 text-sm text-muted-foreground">
                  <span className="flex size-5 shrink-0 items-center justify-center rounded-full bg-primary/10 text-xs font-semibold text-primary">
                    {i + 1}
                  </span>
                  {text}
                </li>
              ))}
            </ol>
          </div>
        )}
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
        <Button
          variant="ghost"
          onClick={() => {
            setCapturing(false);
            onBack();
          }}
          disabled={submitting}
        >
          Back
        </Button>
        <div className="ml-auto flex gap-2">
          {capturing ? null : capture ? (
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
              <Camera /> {cameraError ? 'Try again' : 'Start liveness check'}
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
  const [capture, setCapture] = React.useState<LivenessResult | null>(null);
  const [submitting, setSubmitting] = React.useState(false);
  const [error, setError] = React.useState<string | null>(null);
  const [result, setResult] = React.useState<VerifyResponse | null>(null);

  const submit = async () => {
    if (!idFile || !capture) return;
    setSubmitting(true);
    setError(null);
    const form = new FormData();
    form.append('id_document', idFile);
    form.append('selfie', capture.selfie, 'selfie.jpg');
    form.append('challenge_id', capture.challengeId);
    capture.frames.forEach((f, i) => form.append('frames', f, `${i + 1}_${capture.steps[i]}.jpg`));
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
    setCapture(null);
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
            capture={capture}
            onCapture={setCapture}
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
