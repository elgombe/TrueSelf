import * as React from 'react';
import { ArrowLeft, ArrowRight, ArrowUp, Check, Loader2, ScanFace } from 'lucide-react';

import { api } from '@/lib/api';
import { cn } from '@/lib/utils';
import {
  ACTION_TEXT,
  captureFrame,
  FRONTAL,
  loadLandmarker,
  poseFromLandmarks,
  TURN,
  UP,
  type Action,
  type Pose,
} from './liveness';

export type LivenessResult = { challengeId: string; selfie: Blob; frames: Blob[]; steps: Action[] };

const HOLD_MS = { straight: 700, move: 300 }; // how long a pose must be held
const STEP_TIMEOUT_MS = 12000;

const ICON: Record<Action, React.ElementType> = { left: ArrowLeft, right: ArrowRight, up: ArrowUp };

type Phase =
  | { kind: 'loading' }
  | { kind: 'straight' }
  | { kind: 'step'; index: number }
  | { kind: 'done' };

/** Where the face must sit: the visible (object-cover, 3:4) part of the frame. */
function placement(pose: Pose, video: HTMLVideoElement) {
  const a = video.videoWidth / video.videoHeight;
  const fx = a > 3 / 4 ? 3 / 4 / a : 1; // visible fraction of the width
  const fy = a > 3 / 4 ? 1 : a / (3 / 4);
  const size = pose.eyeDist / (video.videoWidth * fx);
  if (size < 0.12) return 'Move a little closer';
  if (size > 0.42) return 'Move back a little';
  if (Math.abs(pose.nose.x - 0.5) > 0.22 * fx || Math.abs(pose.nose.y - 0.5) > 0.22 * fy)
    return 'Centre your face in the oval';
  return null;
}

export function LivenessCamera({
  onComplete,
  onError,
}: {
  onComplete: (r: LivenessResult) => void;
  onError: (message: string) => void;
}) {
  const videoRef = React.useRef<HTMLVideoElement>(null);
  const [phase, setPhase] = React.useState<Phase>({ kind: 'loading' });
  const [hint, setHint] = React.useState<string | null>(null);
  const [hold, setHold] = React.useState(0); // 0–1 progress of the current hold
  const [flash, setFlash] = React.useState(false);
  const [steps, setSteps] = React.useState<Action[]>([]);

  React.useEffect(() => {
    let cancelled = false;
    let raf = 0;
    // Holder object: TS can't see the closure assigning a plain `let`.
    const cam: { stream: MediaStream | null } = { stream: null };
    const release = () => cam.stream?.getTracks().forEach((t) => t.stop());

    (async () => {
      let challenge: { id: string; steps: Action[] };
      let landmarker: Awaited<ReturnType<typeof loadLandmarker>>;
      // The selfie must come from the live camera, never an uploaded file.
      const camera = navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 960 } },
        audio: false,
      });
      // Keep a handle as soon as it opens so cleanup can always release it,
      // and release it straight away if this attempt was already abandoned.
      let abandoned = false;
      camera
        .then((s) => {
          cam.stream = s;
          if (cancelled || abandoned) release();
        })
        .catch(() => {});
      try {
        [challenge, landmarker] = await Promise.all([
          api<{ id: string; steps: Action[] }>('/liveness/challenge', { method: 'POST' }),
          loadLandmarker(),
          camera,
        ]);
      } catch (e) {
        abandoned = true;
        release();
        const msg =
          e instanceof DOMException
            ? 'We could not open your camera. Allow camera access in your browser and try again.'
            : (e as Error).message;
        if (!cancelled) onError(msg);
        return;
      }
      if (cancelled) return release();

      const video = videoRef.current!;
      video.srcObject = cam.stream;
      await video.play().catch(() => {});
      setSteps(challenge.steps);

      // --- capture state machine (refs, not React state, for per-frame speed)
      let stage: 'straight' | number = 'straight';
      let holdStart = 0;
      let stepStart = performance.now();
      let baselinePitch = 0;
      let busy = false;
      let lastHint: string | null = null;
      let lastTs = -1;
      let selfie: Blob;
      const frames: Blob[] = [];
      setPhase({ kind: 'straight' });

      const showHint = (h: string | null) => {
        if (h !== lastHint) setHint((lastHint = h));
      };

      const capture = async (onDone: () => void) => {
        busy = true;
        setHold(1);
        setFlash(true);
        setTimeout(() => setFlash(false), 350);
        try {
          const blob = await captureFrame(video);
          if (stage === 'straight') selfie = blob;
          else frames.push(blob);
        } finally {
          holdStart = 0;
          setHold(0);
          setTimeout(() => {
            busy = false;
            onDone();
          }, 450);
        }
      };

      const tick = () => {
        if (cancelled) return;
        raf = requestAnimationFrame(tick);
        if (busy || video.readyState < 2 || video.currentTime === lastTs) return;
        lastTs = video.currentTime;
        const now = performance.now();

        if (stage !== 'straight' && now - stepStart > STEP_TIMEOUT_MS) {
          cancelAnimationFrame(raf);
          release();
          onError("We didn't see that movement in time. Let's try again.");
          return;
        }

        const res = landmarker.detectForVideo(video, now);
        if (res.faceLandmarks.length === 0) return showHint('Position your face in the oval'), void (holdStart = 0);
        if (res.faceLandmarks.length > 1) return showHint('Only one person should be in view'), void (holdStart = 0);
        const pose = poseFromLandmarks(res.faceLandmarks[0], video.videoWidth, video.videoHeight);

        let ok: boolean;
        let holdMs = HOLD_MS.move;
        if (stage === 'straight') {
          const where = placement(pose, video);
          showHint(where ?? (Math.abs(pose.yaw) > FRONTAL ? 'Look straight at the camera' : 'Hold still…'));
          ok = !where && Math.abs(pose.yaw) <= FRONTAL;
          holdMs = HOLD_MS.straight;
          if (ok) baselinePitch = pose.pitch;
        } else {
          const action = challenge.steps[stage];
          ok =
            action === 'left' ? pose.yaw >= TURN : action === 'right' ? pose.yaw <= -TURN : baselinePitch - pose.pitch >= UP;
          showHint(ok ? 'Hold it…' : null);
        }

        if (!ok) {
          holdStart = 0;
          setHold(0);
          return;
        }
        holdStart ||= now;
        const progress = Math.min(1, (now - holdStart) / holdMs);
        setHold(Math.round(progress * 20) / 20); // quantised: re-render only on visible change
        if (progress < 1) return;

        capture(() => {
          const next = stage === 'straight' ? 0 : stage + 1;
          if (next >= challenge.steps.length) {
            cancelAnimationFrame(raf);
            release();
            setPhase({ kind: 'done' });
            onComplete({ challengeId: challenge.id, selfie, frames, steps: challenge.steps });
            return;
          }
          stage = next;
          stepStart = performance.now();
          showHint(null);
          setPhase({ kind: 'step', index: next });
        });
      };
      raf = requestAnimationFrame(tick);
    })();

    return () => {
      cancelled = true;
      cancelAnimationFrame(raf);
      release();
    };
    // Runs once per mount; the parent remounts (key) to retry.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const current = phase.kind === 'step' ? steps[phase.index] : null;
  const Icon = current ? ICON[current] : ScanFace;
  const instruction =
    phase.kind === 'loading'
      ? 'Starting camera…'
      : phase.kind === 'straight'
        ? 'Look straight at the camera'
        : phase.kind === 'step'
          ? ACTION_TEXT[current!]
          : 'All done';
  const completed = phase.kind === 'step' ? phase.index + 1 : phase.kind === 'done' ? steps.length + 1 : 0;

  return (
    <div className="relative aspect-[3/4] overflow-hidden rounded-xl bg-brand">
      <video ref={videoRef} autoPlay playsInline muted className="size-full -scale-x-100 object-cover" />

      {/* Oval guide with a dimmed surround */}
      <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
        <div
          className={cn(
            'aspect-[3/4] w-3/5 rounded-[50%] border-[3px] shadow-[0_0_0_9999px_rgba(8,20,48,0.55)] transition-colors duration-200',
            flash ? 'border-success' : hold > 0 ? 'border-primary' : 'border-white/90',
          )}
        />
      </div>

      {/* Instruction */}
      <div className="absolute inset-x-0 top-0 p-4" aria-live="polite">
        <div className="flex items-center gap-3 rounded-xl bg-black/45 px-4 py-3 text-white backdrop-blur-sm">
          {phase.kind === 'loading' ? (
            <Loader2 className="size-6 shrink-0 animate-spin" />
          ) : (
            <Icon className={cn('size-6 shrink-0', current && 'animate-pulse')} />
          )}
          <div className="min-w-0 flex-1">
            <p className="text-sm font-medium">{instruction}</p>
            {hint ? <p className="text-xs text-white/75">{hint}</p> : null}
          </div>
        </div>
        <div className="mx-1 mt-2 h-1 overflow-hidden rounded-full bg-white/20">
          <div className="h-full bg-primary transition-[width] duration-100" style={{ width: `${hold * 100}%` }} />
        </div>
      </div>

      {/* Step dots: straight + each movement */}
      {steps.length ? (
        <div className="absolute inset-x-0 bottom-4 flex justify-center gap-2">
          {['straight', ...steps].map((s, i) => (
            <span
              key={s}
              className={cn(
                'flex size-7 items-center justify-center rounded-full text-white transition-colors',
                i < completed ? 'bg-success' : i === completed ? 'bg-primary ring-2 ring-white/70' : 'bg-white/25',
              )}
              title={s}
            >
              {i < completed ? (
                <Check className="size-4" />
              ) : s === 'straight' ? (
                <ScanFace className="size-4" />
              ) : (
                React.createElement(ICON[s as Action], { className: 'size-4' })
              )}
            </span>
          ))}
        </div>
      ) : null}
    </div>
  );
}
