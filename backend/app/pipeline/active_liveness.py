"""Active liveness: verify a randomised head-movement challenge.

The browser asks the customer to turn their head in a server-chosen random
order and captures one frame per movement. A printed photo cannot turn, and a
pre-recorded video cannot know the order in advance. The browser's own checks
can be bypassed, so every frame is re-checked here.

Head pose is measured from the 5 facial keypoints in raw (unmirrored) camera
coordinates, using exactly the same formulas as the browser:

  yaw ratio   r = (nose.x - eye_mid.x) / eye_distance
                  > 0 when the person turns to THEIR left
  pitch ratio p = (nose.y - eye_mid.y) / (mouth_mid.y - eye_mid.y)
                  drops when the person looks up (relative to their own
                  straight-ahead frame, since the baseline varies by face)

Geometrically r ~= 0.45 * tan(yaw), so 0.20 is about 24 degrees. The
browser's MediaPipe landmarks read yaw ~1.1-1.5x larger, so the browser
waits for 0.35 before capturing; that margin keeps its frames passing here.
"""

import random

import numpy as np

ACTIONS = ("left", "right", "up")
MIN_TURN = 0.20  # |r| needed for a left/right turn (~24 deg)
MAX_FRONTAL = 0.12  # |r| allowed for the straight-ahead selfie (~15 deg)
MIN_UP = 0.10  # drop in p needed for "look up"
MIN_SAME_PERSON = 0.30  # ArcFace similarity between each frame and the selfie

ACTION_TEXT = {"straight": "look straight", "left": "turn left", "right": "turn right", "up": "look up"}


def new_challenge():
    """Random order of all three movements (6 possible sequences)."""
    steps = list(ACTIONS)
    random.shuffle(steps)
    return steps


def head_pose(kps):
    kps = np.asarray(kps, dtype=float)
    left_eye, right_eye, nose, mouth_l, mouth_r = kps
    eye_mid = (left_eye + right_eye) / 2
    mouth_mid = (mouth_l + mouth_r) / 2
    eye_dist = np.linalg.norm(right_eye - left_eye)
    yaw = (nose[0] - eye_mid[0]) / eye_dist
    pitch = (nose[1] - eye_mid[1]) / max(mouth_mid[1] - eye_mid[1], 1e-6)
    return float(yaw), float(pitch)


def _check_step(action, face, baseline_pitch):
    yaw, pitch = head_pose(face.kps)
    if action == "left":
        return yaw >= MIN_TURN, round(yaw, 3)
    if action == "right":
        return yaw <= -MIN_TURN, round(yaw, 3)
    drop = baseline_pitch - pitch
    return drop >= MIN_UP, round(drop, 3)


def verify_challenge(steps, selfie_face, frames, analyzer):
    """Check the straight-ahead selfie and each challenge frame.

    steps:       the movements the server issued, in order
    selfie_face: DetectedFace of the straight-ahead selfie (or None)
    frames:      PIL images, one per movement, in the same order
    Returns {"score", "steps": [...], "messages": [...]} where score is the
    fraction of checks passed ("straight" selfie + each movement).
    """
    if selfie_face is None:
        return {"score": 0.0, "steps": [], "messages": ["No face was found in the straight-ahead selfie."]}
    if len(frames) != len(steps):
        return {
            "score": 0.0,
            "steps": [],
            "messages": [f"Expected {len(steps)} head-movement frames, received {len(frames)}."],
        }

    selfie_yaw, baseline_pitch = head_pose(selfie_face.kps)
    results = [{
        "action": "straight",
        "passed": abs(selfie_yaw) <= MAX_FRONTAL,
        "measure": round(selfie_yaw, 3),
        "similarity": None,
        "problem": None if abs(selfie_yaw) <= MAX_FRONTAL else "not looking straight at the camera",
    }]

    for action, img in zip(steps, frames):
        faces = analyzer.detect(img)
        step = {"action": action, "passed": False, "measure": None, "similarity": None, "problem": None}
        if not faces:
            step["problem"] = "no face"
        elif len(faces) > 1:
            step["problem"] = "more than one face"
        else:
            face = faces[0]
            similarity = float(np.dot(face.embedding, selfie_face.embedding))
            moved, measure = _check_step(action, face, baseline_pitch)
            step.update(measure=measure, similarity=round(similarity, 3))
            if similarity < MIN_SAME_PERSON:
                step["problem"] = "different person"
            elif not moved:
                step["problem"] = "movement not detected"
            else:
                step["passed"] = True
        results.append(step)

    messages = [
        f"Head-movement check '{ACTION_TEXT[s['action']]}' failed: {s['problem']}."
        for s in results
        if not s["passed"]
    ]
    score = sum(s["passed"] for s in results) / len(results)
    return {"score": score, "steps": results, "messages": messages}
