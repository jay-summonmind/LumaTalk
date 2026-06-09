export type BlendshapeState = Record<string, number>;

export type TimestampedViseme = {
  startMs: number;
  endMs: number;
  viseme: string;
  energy?: number;
  blendshapes: BlendshapeState;
};

export type AnimationFrameLike = {
  timestampMs: number;
  index: number;
};

export type AnimationFrameResolution<TFrame extends AnimationFrameLike> = {
  selected?: TFrame;
  selectedPosition: number;
};

export type AnimationDiagnostics = {
  audioTimeMs: number;
  activeViseme: string;
  rms: number;
  vadActive: boolean;
  jawOpen: number;
  driftMs: number;
};

export type NaturalMotionState = {
  breath: number;
  headX: number;
  headY: number;
  headRotate: number;
  blink: number;
  eyeFocus: number;
};

export type AnimationControllerConfig = {
  rmsThreshold: number;
  vadThreshold: number;
  smoothingSpeed: number;
  coarticulationMs: number;
  latencyBufferMs: number;
  maxJawOpen: number;
  blinkMinMs: number;
  blinkMaxMs: number;
};

export const neutralBlendshape: BlendshapeState = {
  jawOpen: 0,
  mouthClose: 0.72,
  mouthFunnel: 0,
  mouthPucker: 0,
  mouthSmile: 0,
  mouthWide: 0,
  mouthPress: 0,
};

export const defaultAnimationConfig: AnimationControllerConfig = {
  rmsThreshold: 0.004,
  vadThreshold: 0.007,
  smoothingSpeed: 0.42,
  coarticulationMs: 62,
  latencyBufferMs: 35,
  maxJawOpen: 0.86,
  blinkMinMs: 2800,
  blinkMaxMs: 7600,
};

function clamp(value: number, min = 0, max = 1) {
  return Math.min(max, Math.max(min, value));
}

function smoothstep(value: number) {
  const x = clamp(value);
  return x * x * (3 - 2 * x);
}

function mixBlendshape(
  left: BlendshapeState,
  right: BlendshapeState,
  amount: number,
): BlendshapeState {
  const keys = new Set([...Object.keys(left), ...Object.keys(right)]);
  const mixed: BlendshapeState = {};
  for (const key of keys) {
    mixed[key] = (left[key] ?? 0) * (1 - amount) + (right[key] ?? 0) * amount;
  }
  return mixed;
}

function energyJawGain(energy = 0) {
  return clamp(energy / 0.12, 0, 1);
}

function seededNoise(value: number) {
  const seed = Math.sin(value * 12.9898) * 43758.5453;
  return seed - Math.floor(seed);
}

function smoothNoise(value: number) {
  const base = Math.floor(value);
  const local = value - base;
  const eased = smoothstep(local);
  return seededNoise(base) * (1 - eased) + seededNoise(base + 1) * eased;
}

export function normalizeServerVisemes(value: unknown): TimestampedViseme[] {
  if (!Array.isArray(value)) {
    return [];
  }

  return value
    .flatMap((item): TimestampedViseme[] => {
      if (!item || typeof item !== "object") {
        return [];
      }
      const raw = item as Record<string, unknown>;
      const startMs = Number(raw.start_ms ?? raw.startMs ?? 0);
      const endMs = Number(raw.end_ms ?? raw.endMs ?? startMs);
      if (!Number.isFinite(startMs) || !Number.isFinite(endMs)) {
        return [];
      }
      const blendshapes =
        raw.blendshapes && typeof raw.blendshapes === "object"
          ? (raw.blendshapes as BlendshapeState)
          : neutralBlendshape;
      return [{
        startMs,
        endMs,
        viseme: String(raw.viseme ?? "neutral"),
        energy: Number(raw.energy ?? 0),
        blendshapes,
      }];
    })
    .sort((left, right) => left.startMs - right.startMs);
}

export function resolveBlendshapeAtAudioTime(
  audioTimeMs: number,
  visemes: TimestampedViseme[],
  config: AnimationControllerConfig = defaultAnimationConfig,
): BlendshapeState {
  if (!Number.isFinite(audioTimeMs) || visemes.length === 0) {
    return neutralBlendshape;
  }

  // Apply a small playback latency buffer so the animation looks ahead
  // and stays synchronized with streamed or slightly-delayed audio playback.
  const lookupTime = audioTimeMs + (config.latencyBufferMs ?? 0);

  const activeIndex = visemes.findIndex(
    (viseme) => lookupTime >= viseme.startMs && lookupTime <= viseme.endMs,
  );

  if (activeIndex < 0) {
    const next = visemes.find((viseme) => viseme.startMs > lookupTime);
    const prev = visemes.slice().reverse().find((viseme) => viseme.endMs < lookupTime);
    if (prev && next) {
      const gap = Math.max(1, next.startMs - prev.endMs);
      const gapPosition = clamp((lookupTime - prev.endMs) / gap);
      if (gap <= 260) {
        return mixBlendshape(prev.blendshapes, next.blendshapes, smoothstep(gapPosition));
      }
      if (lookupTime - prev.endMs <= 140) {
        return mixBlendshape(prev.blendshapes, neutralBlendshape, smoothstep((lookupTime - prev.endMs) / 140));
      }
      if (next.startMs - lookupTime <= 140) {
        return mixBlendshape(neutralBlendshape, next.blendshapes, smoothstep(1 - (next.startMs - lookupTime) / 140));
      }
    }
    // If there's a next viseme close in time, smoothly co-articulate into it.
    const gapToNext = next ? next.startMs - lookupTime : Infinity;
    if (next && gapToNext <= Math.max(config.coarticulationMs, config.latencyBufferMs ?? 0)) {
      return mixBlendshape(
        neutralBlendshape,
        next.blendshapes,
        smoothstep(1 - gapToNext / Math.max(config.coarticulationMs, 1)),
      );
    }
    // If we're just after a viseme, allow a short tail blending back to neutral.
    if (prev && lookupTime - prev.endMs <= config.coarticulationMs) {
      const sinceEnd = lookupTime - prev.endMs;
      return mixBlendshape(prev.blendshapes, neutralBlendshape, smoothstep(sinceEnd / config.coarticulationMs));
    }
    return neutralBlendshape;
  }

  const current = visemes[activeIndex];
  const previous = visemes[activeIndex - 1];
  const next = visemes[activeIndex + 1];
  const energy = current.energy ?? 0;
  if (current.viseme === "sil" || energy < config.rmsThreshold) {
    return mixBlendshape(current.blendshapes, neutralBlendshape, 0.72);
  }

  const sinceStart = lookupTime - current.startMs;
  const untilEnd = current.endMs - lookupTime;
  let resolved = current.blendshapes;

  if (previous && sinceStart < config.coarticulationMs) {
    const amount = smoothstep(sinceStart / config.coarticulationMs);
    resolved = mixBlendshape(previous.blendshapes, resolved, amount);
  }

  if (next && untilEnd < config.coarticulationMs) {
    const amount = smoothstep(1 - untilEnd / config.coarticulationMs);
    resolved = mixBlendshape(resolved, next.blendshapes, amount * 0.52);
  }

  return {
    ...resolved,
    jawOpen: clamp(
      (resolved.jawOpen ?? 0) * 0.58 + energyJawGain(energy) * 0.48,
      0,
      config.maxJawOpen,
    ),
  };
}

export class AudioClock {
  constructor(private readonly audio: HTMLAudioElement | null) {}

  currentTimeMs() {
    return (this.audio?.currentTime ?? 0) * 1000;
  }

  paused() {
    return !this.audio || this.audio.paused || this.audio.ended;
  }
}

export class TimestampedVisemeQueue {
  constructor(private readonly visemes: TimestampedViseme[]) {}

  activeAt(audioTimeMs: number) {
    return this.visemes.find(
      (viseme) => audioTimeMs >= viseme.startMs && audioTimeMs <= viseme.endMs,
    );
  }

  resolve(audioTimeMs: number, config = defaultAnimationConfig) {
    return resolveBlendshapeAtAudioTime(audioTimeMs, this.visemes, config);
  }
}

export function activeVisemeAtAudioTime(
  audioTimeMs: number,
  visemes: TimestampedViseme[],
  config: AnimationControllerConfig = defaultAnimationConfig,
) {
  const lookupTime = audioTimeMs + (config.latencyBufferMs ?? 0);
  return visemes.find(
    (viseme) => lookupTime >= viseme.startMs && lookupTime <= viseme.endMs,
  );
}

export class AudioAnalyzer {
  constructor(private readonly config = defaultAnimationConfig) {}

  rmsAt(viseme?: TimestampedViseme) {
    return viseme?.energy ?? 0;
  }

  vadActive(viseme?: TimestampedViseme) {
    return Boolean(viseme && viseme.viseme !== "sil" && (viseme.energy ?? 0) >= this.config.vadThreshold);
  }
}

export class PhonemeVisemeExtractor {
  normalize(serverPayload: unknown) {
    return normalizeServerVisemes(serverPayload);
  }
}

export class BlendshapeResolver {
  private current: BlendshapeState = neutralBlendshape;

  constructor(private readonly config = defaultAnimationConfig) {}

  resolve(audioTimeMs: number, visemes: TimestampedViseme[]) {
    const target = new TimestampedVisemeQueue(visemes).resolve(audioTimeMs, this.config);
    this.current = mixBlendshape(this.current, target, this.config.smoothingSpeed);
    return this.current;
  }

  reset() {
    this.current = neutralBlendshape;
  }
}

export class ExpressionMixer {
  private current: BlendshapeState = {};

  mix(speech: BlendshapeState, emotion: string) {
    const expression = this.expressionForEmotion(emotion);
    const smoothed: BlendshapeState = {};
    const keys = new Set([...Object.keys(this.current), ...Object.keys(expression)]);
    for (const key of keys) {
      const previous = this.current[key] ?? 0;
      const next = expression[key] ?? 0;
      smoothed[key] = previous + (next - previous) * 0.12;
    }
    this.current = smoothed;

    const mixed = { ...speech };
    for (const [key, value] of Object.entries(smoothed)) {
      const expressionWeight = key.startsWith("mouth") ? 0.22 : 0.5;
      mixed[key] = clamp((mixed[key] ?? 0) + value * expressionWeight);
    }
    return mixed;
  }

  private expressionForEmotion(emotion: string): BlendshapeState {
    if (emotion === "happy" || emotion === "excited") {
      return { cheekSquint: 0.28, browInnerUp: 0.08, eyeWide: 0.08, mouthSmile: 0.26 };
    }
    if (emotion === "sad" || emotion === "concerned") {
      return { browInnerUp: 0.22, browDown: 0.12, eyeSquint: 0.08, mouthFrown: 0.12 };
    }
    return { cheekSquint: 0.04, eyeWide: 0.02 };
  }
}

export class NaturalMotionController {
  private nextBlinkAt = 1800;
  private blinkStartedAt = -1;

  constructor(private readonly config = defaultAnimationConfig) {}

  resolve(nowMs: number, speaking: boolean): NaturalMotionState {
    if (this.nextBlinkAt <= nowMs) {
      this.blinkStartedAt = nowMs;
      const randomSpan = this.config.blinkMinMs +
        seededNoise(nowMs) * (this.config.blinkMaxMs - this.config.blinkMinMs);
      this.nextBlinkAt = nowMs + randomSpan;
    }

    const blinkAge = this.blinkStartedAt < 0 ? Number.POSITIVE_INFINITY : nowMs - this.blinkStartedAt;
    const blink = blinkAge < 170 ? Math.sin((blinkAge / 170) * Math.PI) : 0;
    const breath =
      0.5 +
      Math.sin(nowMs / 3100 + smoothNoise(nowMs / 9000) * 0.65) * 0.34 +
      Math.sin(nowMs / 7100 + 1.7) * 0.16;
    const driftScale = speaking ? 0.35 : 1;

    return {
      breath: clamp(breath),
      headX: (
        Math.sin(nowMs / 4200 + 0.4) * 0.11 +
        Math.sin(nowMs / 9100 + 2.1) * 0.07
      ) * driftScale,
      headY: (
        Math.sin(nowMs / 5300 + 1.2) * 0.12 +
        Math.sin(nowMs / 8700 + 0.6) * 0.08
      ) * driftScale,
      headRotate: (
        Math.sin(nowMs / 6800 + 2.8) * 0.09 +
        Math.sin(nowMs / 11300 + 0.9) * 0.06
      ) * driftScale,
      blink,
      eyeFocus: speaking ? 0.92 : 0.72 + seededNoise(31 + nowMs / 4000) * 0.18,
    };
  }
}

export class AvatarRendererAdapter {
  constructor(
    private readonly stage: HTMLElement | null,
    private readonly mouth: HTMLElement | null,
  ) {}

  apply(blendshape: BlendshapeState, motion: NaturalMotionState, showMouth: boolean) {
    if (this.stage) {
      this.stage.style.setProperty("--breath-scale", (1 + motion.breath * 0.006).toFixed(4));
      this.stage.style.setProperty("--head-x", `${motion.headX.toFixed(3)}%`);
      this.stage.style.setProperty("--head-y", `${motion.headY.toFixed(3)}%`);
      this.stage.style.setProperty("--head-rotate", `${motion.headRotate.toFixed(3)}deg`);
      this.stage.style.setProperty("--blink", motion.blink.toFixed(4));
      this.stage.style.setProperty("--breath-light", (0.28 + motion.breath * 0.16).toFixed(4));
    }
    if (!this.mouth) {
      return;
    }
    const jawOpen = clamp(blendshape.jawOpen ?? 0);
    const mouthWide = clamp(blendshape.mouthWide ?? 0);
    const mouthFunnel = clamp(blendshape.mouthFunnel ?? 0);
    const mouthClose = clamp(blendshape.mouthClose ?? 0);
    const articulation = Math.max(mouthWide, mouthFunnel);
    const openness = Math.max(0, jawOpen * (1 - mouthClose * 0.42) + articulation * 0.08);
    this.mouth.style.setProperty("--mouth-open", openness.toFixed(4));
    this.mouth.style.setProperty("--mouth-wide", mouthWide.toFixed(4));
    this.mouth.style.setProperty("--mouth-round", mouthFunnel.toFixed(4));
    this.mouth.style.opacity =
      showMouth && (openness > 0.012 || mouthWide > 0.045 || mouthFunnel > 0.045)
        ? "0.92"
        : "0";
  }
}

export class PerformanceProfiler {
  private lastLogAt = 0;

  maybeLog(diagnostics: AnimationDiagnostics, minIntervalMs = 1000) {
    const now = performance.now();
    if (now - this.lastLogAt < minIntervalMs) {
      return;
    }
    this.lastLogAt = now;
    console.info("[lumatalk:animation]", diagnostics);
  }
}

export function resolveFrameAtAudioTime<TFrame extends AnimationFrameLike>(
  audioTimeMs: number,
  frames: TFrame[],
  toleranceMs: number,
): AnimationFrameResolution<TFrame> {
  let selected: TFrame | undefined;
  let selectedPosition = -1;
  for (let position = 0; position < frames.length; position += 1) {
    const frame = frames[position];
    if (frame.timestampMs <= audioTimeMs + toleranceMs) {
      selected = frame;
      selectedPosition = position;
    } else {
      break;
    }
  }

  return { selected, selectedPosition };
}
