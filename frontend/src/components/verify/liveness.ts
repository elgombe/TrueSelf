import { FaceLandmarker, FilesetResolver, type NormalizedLandmark } from '@mediapipe/tasks-vision';

export type Action = 'left' | 'right' | 'up';

export const ACTION_TEXT: Record<Action, string> = {
  left: 'Slowly turn your head to the left',
  right: 'Slowly turn your head to the right',
  up: 'Tilt your head up',
};

// Browser thresholds are a little stricter than the server's
// (backend/app/pipeline/active_liveness.py) so frames captured here pass there.
// MediaPipe's landmarks read ~1.1–1.5x larger yaw than the server's, hence the margin.
export const TURN = 0.35; // |yaw ratio| for left/right (server: 0.20)
export const FRONTAL = 0.08; // |yaw ratio| for the straight selfie (server: 0.12)
export const UP = 0.15; // drop in pitch ratio for "up" (server: 0.10)

let landmarker: Promise<FaceLandmarker> | null = null;

/** Load the self-hosted MediaPipe face landmarker once (GPU, falling back to CPU). */
export function loadLandmarker() {
  landmarker ??= (async () => {
    const fileset = await FilesetResolver.forVisionTasks('/mediapipe/wasm');
    const options = (delegate: 'GPU' | 'CPU') => ({
      baseOptions: { modelAssetPath: '/mediapipe/face_landmarker.task', delegate },
      runningMode: 'VIDEO' as const,
      numFaces: 2,
    });
    try {
      return await FaceLandmarker.createFromOptions(fileset, options('GPU'));
    } catch {
      return FaceLandmarker.createFromOptions(fileset, options('CPU'));
    }
  })();
  landmarker.catch(() => (landmarker = null));
  return landmarker;
}

export type Pose = {
  yaw: number; // > 0 when the person turns to THEIR left
  pitch: number; // falls when the person looks up
  nose: { x: number; y: number }; // normalised 0–1 in the raw (unmirrored) frame
  eyeDist: number; // pixels
};

/**
 * Same formulas as the server, on the same 5 points (eyes, nose tip, mouth
 * corners), in raw unmirrored pixel coordinates.
 */
export function poseFromLandmarks(lm: NormalizedLandmark[], width: number, height: number): Pose {
  const px = (i: number) => ({ x: lm[i].x * width, y: lm[i].y * height });
  const mid = (a: { x: number; y: number }, b: { x: number; y: number }) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });
  const eyeA = mid(px(33), px(133)); // eye on the image's left
  const eyeB = mid(px(362), px(263)); // eye on the image's right
  const nose = px(1);
  const mouth = mid(px(61), px(291));
  const eyeMid = mid(eyeA, eyeB);
  const eyeDist = Math.hypot(eyeB.x - eyeA.x, eyeB.y - eyeA.y);
  return {
    yaw: (nose.x - eyeMid.x) / eyeDist,
    pitch: (nose.y - eyeMid.y) / Math.max(mouth.y - eyeMid.y, 1e-6),
    nose: { x: lm[1].x, y: lm[1].y },
    eyeDist,
  };
}

/**
 * getUserMedia with customer-friendly errors. Browsers remove
 * navigator.mediaDevices entirely on insecure (plain http) pages.
 */
export async function openCamera(video: MediaTrackConstraints): Promise<MediaStream> {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error(
      window.isSecureContext
        ? 'This browser cannot use the camera. Please try Chrome or Safari.'
        : 'The camera only works on a secure connection. Open this page using https:// and try again.',
    );
  }
  try {
    return await navigator.mediaDevices.getUserMedia({ video, audio: false });
  } catch (e) {
    const name = e instanceof DOMException ? e.name : '';
    throw new Error(
      name === 'NotAllowedError'
        ? 'Camera access was blocked. Allow camera access for this site in your browser settings and try again.'
        : name === 'NotFoundError' || name === 'OverconstrainedError'
          ? 'No suitable camera was found on this device.'
          : name === 'NotReadableError'
            ? 'Your camera is being used by another app. Close it and try again.'
            : 'We could not open your camera. Please try again.',
    );
  }
}

export function captureFrame(video: HTMLVideoElement): Promise<Blob> {
  const canvas = document.createElement('canvas');
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext('2d')!.drawImage(video, 0, 0);
  return new Promise((resolve, reject) =>
    canvas.toBlob((b) => (b ? resolve(b) : reject(new Error('Could not capture frame'))), 'image/jpeg', 0.92),
  );
}
