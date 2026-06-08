"use client";

import { FormEvent, useCallback, useEffect, useRef, useState } from "react";
import NextImage from "next/image";

type ChatMessage = {
  id: string;
  role: "user" | "assistant" | "system";
  text: string;
  streaming?: boolean;
};

type ConnectionState = "connecting" | "connected" | "disconnected" | "error";

type StreamFrame = {
  image: string;
  imageElement?: HTMLImageElement;
  timestampMs: number;
  index: number;
};

type LipSyncStreamBuffer = {
  key: string;
  sessionId: string;
  index: number;
  audioBlob?: Blob;
  frames: StreamFrame[];
  done: boolean;
  fps: number;
  frameCount: number;
  prebufferMs: number;
  emotion?: string;
  startReceivedAt: number;
  error?: string;
};

type MetricDetails = Record<string, number | string | boolean>;

type ServerEvent = {
  type: string;
  session_id?: string;
  index?: number;
  frame_index?: number;
  timestamp_ms?: number;
  fps?: number;
  frame_count?: number;
  prebuffer_ms?: number;
  delay_ms?: number;
  text?: string;
  message?: string;
  audio?: string;
  image?: string;
  error?: string;
  video_url?: string;
  openai_key_configured?: boolean;
  status?: string;
  emotion?: string;
  confidence?: number;
  name?: string;
  value?: number;
  image_url?: string;
  avatar?: {
    status: string;
    image_url?: string;
    musetalk_ready: boolean;
    liveportrait_ready: boolean;
    frame_streaming_ready?: boolean;
    message: string;
  };
  musetalk_ready?: boolean;
  liveportrait_ready?: boolean;
  frame_streaming_ready?: boolean;
};

const fallbackWsUrl = "ws://49.50.116.67:8000/ws";
const minLipSyncStartupBufferMs = 1800;

function createMessage(role: ChatMessage["role"], text: string): ChatMessage {
  return {
    id: crypto.randomUUID(),
    role,
    text,
  };
}

function resolveWebSocketUrl() {
  // Prefer the current browser host for local dev, then fall back to the server IP.
  if (typeof window === "undefined") {
    return fallbackWsUrl;
  }

  const host = window.location.hostname;
  if (host === "localhost" || host === "127.0.0.1") {
    return "ws://127.0.0.1:8000/ws";
  }

  return fallbackWsUrl;
}

function resolveBackendAssetUrl(path?: string) {
  // Backend-served avatar assets need an API host, while local fallback is in /public.
  if (!path) {
    return "/avatar/avatar.png";
  }

  if (path.startsWith("http")) {
    return path;
  }

  if (typeof window !== "undefined") {
    const host = window.location.hostname;
    if (host === "localhost" || host === "127.0.0.1") {
      return `http://127.0.0.1:8000${path}`;
    }
  }

  return `http://49.50.116.67:8000${path}`;
}

function base64ToBuffer(value: string) {
  const binary = window.atob(value);
  const bytes = new Uint8Array(binary.length);

  for (let index = 0; index < binary.length; index += 1) {
    bytes[index] = binary.charCodeAt(index);
  }

  return bytes.buffer.slice(0);
}

function mergeAssistantSentence(current: string, sentence: string) {
  const trimmedSentence = sentence.trim();
  if (!trimmedSentence) {
    return current;
  }

  const normalizedCurrent = current.trim();
  if (!normalizedCurrent) {
    return trimmedSentence;
  }

  if (normalizedCurrent.includes(trimmedSentence)) {
    return normalizedCurrent;
  }

  if (trimmedSentence.startsWith(normalizedCurrent)) {
    return trimmedSentence;
  }

  return `${normalizedCurrent}\n\n${trimmedSentence}`;
}

function createFrameImage(source: string) {
  const image = new Image();
  image.decoding = "async";
  image.src = source;
  return image;
}

function bufferDurationMs(frames: StreamFrame[], fps: number) {
  const lastTimestamp = frames.at(-1)?.timestampMs ?? 0;
  return lastTimestamp + Math.round(1000 / Math.max(1, fps));
}

export default function HomePage() {
  const [wsUrl, setWsUrl] = useState("");
  const socketRef = useRef<WebSocket | null>(null);
  const messagesEndRef = useRef<HTMLDivElement | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const audioChunksRef = useRef<BlobPart[]>([]);
  const ttsChunksRef = useRef<Record<string, BlobPart[]>>({});
  const assistantBySessionRef = useRef<Record<string, string>>({});
  const audioQueueRef = useRef<Blob[]>([]);
  const playNextAudioRef = useRef<() => void>(() => {});
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const frameQueueRef = useRef<StreamFrame[]>([]);
  const frameAnimationRef = useRef<number | null>(null);
  const frameStreamDoneRef = useRef(false);
  const streamFpsRef = useRef(25);
  const streamPrebufferMsRef = useRef(400);
  const streamStartedAtRef = useRef<number | null>(null);
  const streamStartReceivedAtRef = useRef<number | null>(null);
  const firstFrameDrawnRef = useRef(false);
  const lastFrameIndexRef = useRef(-1);
  const renderedFrameCountRef = useRef(0);
  const droppedFrameCountRef = useRef(0);
  const streamFallbackTimerRef = useRef<number | null>(null);
  const lastMetricSentAtRef = useRef<Record<string, number>>({});
  const activeStreamSessionRef = useRef<string>("");
  const activeStreamIndexRef = useRef<number>(0);
  const activeStreamKeyRef = useRef("");
  const lipSyncBuffersRef = useRef<Record<string, LipSyncStreamBuffer>>({});
  const lipSyncPlaybackQueueRef = useRef<string[]>([]);
  const pendingStreamAudioRef = useRef<Blob | null>(null);
  const fallbackAudioRef = useRef<Blob | null>(null);
  const audioFallbackActiveRef = useRef(false);
  const audioFallbackKeyRef = useRef("");
  const videoQueueRef = useRef<string[]>([]);
  const playNextVideoRef = useRef<() => void>(() => {});
  const isAudioPlayingRef = useRef(false);
  const currentAudioRef = useRef<HTMLAudioElement | null>(null);
  const currentVideoRef = useRef<HTMLVideoElement | null>(null);

  const [connectionState, setConnectionState] =
    useState<ConnectionState>("connecting");
  const [messages, setMessages] = useState<ChatMessage[]>([
    createMessage("system", "LumaTalk realtime channel initializing."),
  ]);
  const [input, setInput] = useState("");
  const [isRecording, setIsRecording] = useState(false);
  const [openAiReady, setOpenAiReady] = useState(false);
  const [avatarStatus, setAvatarStatus] = useState("loading");
  const [avatarMessage, setAvatarMessage] = useState("");
  const [avatarImage, setAvatarImage] = useState("/avatar/avatar.png");
  const [avatarVideo, setAvatarVideo] = useState<string | null>(null);
  const [musetalkReady, setMusetalkReady] = useState(false);
  const [frameStreamingReady, setFrameStreamingReady] = useState(false);
  const [isFrameStreaming, setIsFrameStreaming] = useState(false);
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [isAvatarLoading, setIsAvatarLoading] = useState(false);
  const [currentEmotion, setCurrentEmotion] = useState("neutral");

  useEffect(() => {
    const timer = window.setTimeout(() => {
      setWsUrl(resolveWebSocketUrl());
    }, 0);

    return () => window.clearTimeout(timer);
  }, []);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages]);

  const playNextAudio = useCallback(() => {
    if (isAudioPlayingRef.current) {
      return;
    }

    const [blob, ...remainingQueue] = audioQueueRef.current;
    audioQueueRef.current = remainingQueue;
    if (!blob) {
      setIsSpeaking(false);
      return;
    }

    const url = URL.createObjectURL(blob);
    const audio = new Audio(url);
    currentAudioRef.current = audio;
    isAudioPlayingRef.current = true;
    setIsSpeaking(true);

    audio.onended = () => {
      URL.revokeObjectURL(url);
      currentAudioRef.current = null;
      isAudioPlayingRef.current = false;
      playNextAudioRef.current();
    };
    audio.onerror = () => {
      URL.revokeObjectURL(url);
      currentAudioRef.current = null;
      isAudioPlayingRef.current = false;
      playNextAudioRef.current();
    };
    void audio.play();
  }, []);
  useEffect(() => {
    playNextAudioRef.current = playNextAudio;
  }, [playNextAudio]);

  const queueAudio = useCallback((blob: Blob) => {
    audioQueueRef.current = [...audioQueueRef.current, blob];
    playNextAudio();
  }, [playNextAudio]);

  const stopAudioPlayback = useCallback(() => {
    currentAudioRef.current?.pause();
    currentAudioRef.current = null;
    audioQueueRef.current = [];
    ttsChunksRef.current = {};
    isAudioPlayingRef.current = false;
    setIsSpeaking(false);
  }, []);

  const playNextVideo = useCallback(() => {
    const [nextVideo, ...remainingQueue] = videoQueueRef.current;
    videoQueueRef.current = remainingQueue;

    if (!nextVideo) {
      setAvatarVideo(null);
      setIsSpeaking(false);
      return;
    }

    setAvatarVideo(nextVideo);
    setIsSpeaking(true);
    setFrameStreamingReady(true);
  }, []);

  useEffect(() => {
    playNextVideoRef.current = playNextVideo;
  }, [playNextVideo]);

  const queueAvatarVideo = useCallback((videoUrl: string) => {
    videoQueueRef.current = [...videoQueueRef.current, videoUrl];
    if (!avatarVideo) {
      playNextVideo();
    }
  }, [avatarVideo, playNextVideo]);

  const stopVideoPlayback = useCallback(() => {
    currentVideoRef.current?.pause();
    currentVideoRef.current = null;
    videoQueueRef.current = [];
    setAvatarVideo(null);
  }, []);

  const stopFramePlayback = useCallback(() => {
    if (frameAnimationRef.current) {
      window.cancelAnimationFrame(frameAnimationRef.current);
      frameAnimationRef.current = null;
    }
    frameQueueRef.current = [];
    frameStreamDoneRef.current = false;
    pendingStreamAudioRef.current = null;
    fallbackAudioRef.current = null;
    audioFallbackActiveRef.current = false;
    audioFallbackKeyRef.current = "";
    if (streamFallbackTimerRef.current) {
      window.clearTimeout(streamFallbackTimerRef.current);
      streamFallbackTimerRef.current = null;
    }
    streamStartedAtRef.current = null;
    streamStartReceivedAtRef.current = null;
    firstFrameDrawnRef.current = false;
    lastFrameIndexRef.current = -1;
    renderedFrameCountRef.current = 0;
    droppedFrameCountRef.current = 0;
    lastMetricSentAtRef.current = {};
    activeStreamSessionRef.current = "";
    activeStreamIndexRef.current = 0;
    activeStreamKeyRef.current = "";
    lipSyncBuffersRef.current = {};
    lipSyncPlaybackQueueRef.current = [];
    setIsFrameStreaming(false);
  }, []);

  const drawFrame = useCallback((frame: StreamFrame) => {
    const canvas = canvasRef.current;
    if (!canvas) {
      return;
    }

    const paint = (image: HTMLImageElement) => {
      if (canvas.width !== image.naturalWidth || canvas.height !== image.naturalHeight) {
        canvas.width = image.naturalWidth;
        canvas.height = image.naturalHeight;
      }

      const context = canvas.getContext("2d");
      context?.drawImage(image, 0, 0, canvas.width, canvas.height);
    };

    const image = frame.imageElement;
    if (image?.complete && image.naturalWidth > 0) {
      paint(image);
      return;
    }

    const fallbackImage = createFrameImage(frame.image);
    fallbackImage.onload = () => paint(fallbackImage);
  }, []);

  const reportClientMetric = useCallback((
    name: string,
    value: number,
    details: MetricDetails = {},
    minIntervalMs = 500,
  ) => {
    const now = performance.now();
    const lastSentAt = lastMetricSentAtRef.current[name] ?? 0;
    if (minIntervalMs > 0 && now - lastSentAt < minIntervalMs) {
      return;
    }

    lastMetricSentAtRef.current[name] = now;
    const payload = {
      type: "metrics.client",
      session_id: activeStreamSessionRef.current,
      index: activeStreamIndexRef.current,
      name,
      value,
      details,
    };
    console.info("[lumatalk:metric]", payload);

    const socket = socketRef.current;
    if (socket?.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify(payload));
    }
  }, []);

  const startFramePlayback = useCallback(() => {
    if (frameAnimationRef.current) {
      return;
    }

    const activateNextStream = () => {
      if (activeStreamKeyRef.current) {
        return true;
      }

      while (lipSyncPlaybackQueueRef.current.length > 0) {
        const nextKey = lipSyncPlaybackQueueRef.current[0];
        const buffer = lipSyncBuffersRef.current[nextKey];

        if (!buffer) {
          lipSyncPlaybackQueueRef.current.shift();
          continue;
        }

        if (!buffer.audioBlob) {
          return false;
        }

        activeStreamKeyRef.current = nextKey;
        activeStreamSessionRef.current = buffer.sessionId;
        activeStreamIndexRef.current = buffer.index;
        streamFpsRef.current = buffer.fps;
        streamPrebufferMsRef.current = buffer.prebufferMs;
        streamStartReceivedAtRef.current = buffer.startReceivedAt;
        frameStreamDoneRef.current = buffer.done;
        frameQueueRef.current = [...buffer.frames].sort(
          (left, right) => left.timestampMs - right.timestampMs,
        );
        pendingStreamAudioRef.current = buffer.audioBlob;
        firstFrameDrawnRef.current = false;
        lastFrameIndexRef.current = -1;
        renderedFrameCountRef.current = 0;
        droppedFrameCountRef.current = 0;
        lastMetricSentAtRef.current = {};
        if (buffer.emotion) {
          setCurrentEmotion(buffer.emotion);
        }
        return true;
      }

      return false;
    };

    const finishActiveStream = () => {
      const finishedKey = activeStreamKeyRef.current;
      if (finishedKey) {
        delete lipSyncBuffersRef.current[finishedKey];
        if (lipSyncPlaybackQueueRef.current[0] === finishedKey) {
          lipSyncPlaybackQueueRef.current.shift();
        } else {
          lipSyncPlaybackQueueRef.current = lipSyncPlaybackQueueRef.current.filter(
            (key) => key !== finishedKey,
          );
        }
      }

      activeStreamKeyRef.current = "";
      activeStreamSessionRef.current = "";
      activeStreamIndexRef.current = 0;
      pendingStreamAudioRef.current = null;
      frameQueueRef.current = [];
      frameStreamDoneRef.current = false;
      streamStartedAtRef.current = null;
      firstFrameDrawnRef.current = false;
      lastFrameIndexRef.current = -1;
      renderedFrameCountRef.current = 0;
      droppedFrameCountRef.current = 0;
    };

    const startSyncedAudio = () => {
      if (!activateNextStream()) {
        return;
      }

      const audioBlob = pendingStreamAudioRef.current;
      if (!audioBlob || currentAudioRef.current) {
        return;
      }

      const latestTimestamp = frameQueueRef.current.at(-1)?.timestampMs ?? 0;
      const safeStartupBufferMs = Math.max(
        streamPrebufferMsRef.current,
        minLipSyncStartupBufferMs,
      );
      const expectedDurationMs =
        bufferDurationMs(frameQueueRef.current, streamFpsRef.current);
      const shouldWaitForCompleteChunk =
        frameStreamDoneRef.current ||
        (expectedDurationMs > 0 && expectedDurationMs <= safeStartupBufferMs + 900);

      if (!frameStreamDoneRef.current && shouldWaitForCompleteChunk) {
        return;
      }

      if (!frameStreamDoneRef.current && latestTimestamp < safeStartupBufferMs) {
        return;
      }
      const firstFrame = frameQueueRef.current[0];
      if (
        firstFrame?.imageElement &&
        (!firstFrame.imageElement.complete || firstFrame.imageElement.naturalWidth === 0)
      ) {
        return;
      }

      const url = URL.createObjectURL(audioBlob);
      const audio = new Audio(url);
      audio.preload = "auto";
      pendingStreamAudioRef.current = null;
      if (streamFallbackTimerRef.current) {
        window.clearTimeout(streamFallbackTimerRef.current);
        streamFallbackTimerRef.current = null;
      }
      currentAudioRef.current = audio;
      isAudioPlayingRef.current = true;
      firstFrameDrawnRef.current = false;
      renderedFrameCountRef.current = 0;
      droppedFrameCountRef.current = 0;
      setIsSpeaking(true);
      setIsFrameStreaming(true);

      audio.onended = () => {
        URL.revokeObjectURL(url);
        currentAudioRef.current = null;
        isAudioPlayingRef.current = false;
        frameAnimationRef.current = null;
        if (streamStartedAtRef.current) {
          const elapsedSeconds = Math.max(
            0.001,
            (performance.now() - streamStartedAtRef.current) / 1000,
          );
          reportClientMetric(
            "actual_fps",
            Math.round((renderedFrameCountRef.current / elapsedSeconds) * 100) / 100,
            {
              rendered_frames: renderedFrameCountRef.current,
              elapsed_ms: Math.round(elapsedSeconds * 1000),
            },
            0,
          );
          reportClientMetric("dropped_frames", droppedFrameCountRef.current, {}, 0);
        }
        streamStartedAtRef.current = null;
        finishActiveStream();
        if (lipSyncPlaybackQueueRef.current.length > 0) {
          startSyncedAudio();
          if (currentAudioRef.current) {
            frameAnimationRef.current = window.requestAnimationFrame(tick);
            return;
          }
          frameAnimationRef.current = window.requestAnimationFrame(tick);
          return;
        }
        setIsSpeaking(false);
      };
      audio.onerror = () => {
        URL.revokeObjectURL(url);
        currentAudioRef.current = null;
        isAudioPlayingRef.current = false;
        frameAnimationRef.current = null;
        reportClientMetric("dropped_frames", droppedFrameCountRef.current, {
          reason: "audio_error",
        }, 0);
        streamStartedAtRef.current = null;
        finishActiveStream();
        if (lipSyncPlaybackQueueRef.current.length > 0) {
          startSyncedAudio();
          if (currentAudioRef.current) {
            frameAnimationRef.current = window.requestAnimationFrame(tick);
            return;
          }
          frameAnimationRef.current = window.requestAnimationFrame(tick);
          return;
        }
        setIsSpeaking(false);
      };

      void audio
        .play()
        .then(() => {
          streamStartedAtRef.current = performance.now();
        })
        .catch(() => {
          URL.revokeObjectURL(url);
          currentAudioRef.current = null;
          isAudioPlayingRef.current = false;
          frameAnimationRef.current = null;
          finishActiveStream();
          setIsSpeaking(false);
        });
    };

    const tick = () => {
      activateNextStream();
      startSyncedAudio();

      const audio = currentAudioRef.current;
      if (!audio) {
        if (!activeStreamKeyRef.current && lipSyncPlaybackQueueRef.current.length === 0) {
          frameAnimationRef.current = null;
          return;
        }

        frameAnimationRef.current = window.requestAnimationFrame(tick);
        return;
      }

      const audioMs = audio.currentTime * 1000;
      const frames = frameQueueRef.current;
      let selected: StreamFrame | undefined;
      let selectedPosition = -1;
      for (let position = 0; position < frames.length; position += 1) {
        const frame = frames[position];
        if (frame.timestampMs <= audioMs + 20) {
          selected = frame;
          selectedPosition = position;
        } else {
          break;
        }
      }

      if (selected && selected.index !== lastFrameIndexRef.current) {
        drawFrame(selected);
        if (selectedPosition > 0) {
          frameQueueRef.current = frames.slice(selectedPosition);
        }
        if (lastFrameIndexRef.current >= 0 && selected.index > lastFrameIndexRef.current + 1) {
          droppedFrameCountRef.current += selected.index - lastFrameIndexRef.current - 1;
        }
        lastFrameIndexRef.current = selected.index;
        renderedFrameCountRef.current += 1;

        if (!firstFrameDrawnRef.current) {
          firstFrameDrawnRef.current = true;
          reportClientMetric(
            "first_frame_latency_ms",
            Math.round(performance.now() - (streamStartReceivedAtRef.current ?? performance.now())),
            { prebuffer_ms: streamPrebufferMsRef.current },
            0,
          );
        }

        reportClientMetric("audio_video_drift_ms", Math.round(audioMs - selected.timestampMs), {
          frame_index: selected.index,
        });
        reportClientMetric("dropped_frames", droppedFrameCountRef.current, {
          last_frame_index: selected.index,
        });
      }

      setIsSpeaking(true);
      setIsFrameStreaming(true);
      frameAnimationRef.current = window.requestAnimationFrame(tick);
    };

    frameAnimationRef.current = window.requestAnimationFrame(tick);
  }, [drawFrame, reportClientMetric]);

  const ensureAssistantTurn = useCallback((sessionId: string) => {
    setMessages((current) => {
      const activeId = assistantBySessionRef.current[sessionId];
      if (activeId && current.some((message) => message.id === activeId)) {
        return current;
      }

      const next = createMessage("assistant", "");
      assistantBySessionRef.current[sessionId] = next.id;
      return [...current, { ...next, streaming: true }];
    });
  }, []);

  const updateAssistantMessage = useCallback((sessionId: string, delta: string) => {
    setMessages((current) => {
      const activeId = assistantBySessionRef.current[sessionId];

      if (!activeId || !current.some((message) => message.id === activeId)) {
        const next = createMessage("assistant", delta);
        assistantBySessionRef.current[sessionId] = next.id;
        return [...current, { ...next, streaming: true }];
      }

      return current.map((message) =>
        message.id === activeId
          ? { ...message, text: `${message.text}${delta}`, streaming: true }
          : message,
      );
    });
  }, []);

  const ensureAssistantSentence = useCallback((sessionId: string, text: string) => {
    setMessages((current) => {
      const activeId = assistantBySessionRef.current[sessionId];
      if (activeId) {
        const active = current.find((message) => message.id === activeId);
        if (active?.text.trim().includes(text.trim())) {
          return current;
        }

        return current.map((message) =>
          message.id === activeId
            ? {
                ...message,
                text: mergeAssistantSentence(message.text, text),
                streaming: true,
              }
            : message,
        );
      }

      const next = createMessage("assistant", text);
      assistantBySessionRef.current[sessionId] = next.id;
      return [...current, { ...next, streaming: true }];
    });
  }, []);

  const finishAssistantMessage = useCallback((sessionId: string, finalText?: string) => {
    setMessages((current) => {
      const activeId = assistantBySessionRef.current[sessionId];
      const fallbackText = finalText?.trim();

      if (!activeId || !current.some((message) => message.id === activeId)) {
        return fallbackText ? [...current, createMessage("assistant", fallbackText)] : current;
      }

      return current.map((message) =>
        message.id === activeId
          ? {
              ...message,
              text: fallbackText || message.text,
              streaming: false,
            }
          : message,
      );
    });
    delete assistantBySessionRef.current[sessionId];
  }, []);

  const handleServerEvent = useCallback((event: ServerEvent) => {
    if (event.type === "connection.ready") {
      setOpenAiReady(Boolean(event.openai_key_configured));
      if (event.avatar) {
        setAvatarStatus(event.avatar.status);
        setAvatarMessage(event.avatar.message);
        setAvatarImage(resolveBackendAssetUrl(event.avatar.image_url));
        setMusetalkReady(event.avatar.musetalk_ready);
        setFrameStreamingReady(Boolean(event.avatar.frame_streaming_ready));
      }
      setMessages((current) => [
        ...current,
        createMessage("system", "Realtime channel connected."),
      ]);
      return;
    }

    if (event.type === "turn.started" && event.session_id) {
      ensureAssistantTurn(event.session_id);
      return;
    }

    if (event.type === "assistant.delta" && event.text && event.session_id) {
      updateAssistantMessage(event.session_id, event.text);
      return;
    }

    if (event.type === "assistant.sentence" && event.text && event.session_id) {
      ensureAssistantSentence(event.session_id, event.text);
      if (event.emotion) {
        setCurrentEmotion(event.emotion);
      }
      return;
    }

    if (event.type === "emotion.detected" && event.emotion) {
      setCurrentEmotion(event.emotion);
      return;
    }

    if (event.type === "metrics.server" && event.name && typeof event.value === "number") {
      console.info("[lumatalk:server-metric]", {
        name: event.name,
        value: event.value,
        session_id: event.session_id,
        index: event.index,
      });
      return;
    }

    if (event.type === "avatar.status") {
      setAvatarStatus(event.status ?? "unknown");
      setAvatarMessage(event.message ?? "");
      if (event.image_url) {
        setAvatarImage(resolveBackendAssetUrl(event.image_url));
      }
      setMusetalkReady(Boolean(event.musetalk_ready));
      setFrameStreamingReady(Boolean(event.frame_streaming_ready));
      setIsAvatarLoading(event.status === "missing_asset");
      if (event.status === "lipsync_failed") {
        stopFramePlayback();
      }
      return;
    }

    if (event.type === "audio.chunk" && event.session_id && event.audio) {
      const key = `${event.session_id}:${event.index ?? 0}`;
      const chunks = ttsChunksRef.current[key] ?? [];
      chunks.push(base64ToBuffer(event.audio));
      ttsChunksRef.current[key] = chunks;
      return;
    }

    if (event.type === "audio.fallback" && event.audio) {
      const fallbackKey = `${event.session_id ?? ""}:${event.index ?? 0}`;
      activeStreamSessionRef.current = event.session_id ?? "";
      activeStreamIndexRef.current = event.index ?? 0;
      fallbackAudioRef.current = new Blob([base64ToBuffer(event.audio)], {
        type: "audio/mpeg",
      });
      if (event.emotion) {
        setCurrentEmotion(event.emotion);
      }
      if (streamFallbackTimerRef.current) {
        window.clearTimeout(streamFallbackTimerRef.current);
      }
      streamFallbackTimerRef.current = window.setTimeout(() => {
        const noAvatarStreamStarted = !pendingStreamAudioRef.current && frameQueueRef.current.length === 0;
        if (!currentAudioRef.current && fallbackAudioRef.current && noAvatarStreamStarted) {
          const fallbackBlob = fallbackAudioRef.current;
          fallbackAudioRef.current = null;
          pendingStreamAudioRef.current = null;
          frameStreamDoneRef.current = true;
          audioFallbackActiveRef.current = true;
          audioFallbackKeyRef.current = fallbackKey;
          queueAudio(fallbackBlob);
          setFrameStreamingReady(false);
          setAvatarMessage("Playing audio while lip-sync catches up.");
          reportClientMetric("lipsync_audio_fallback_ms", event.delay_ms ?? 900, {
            reason: "avatar_stream_not_ready",
          }, 0);
        }
      }, event.delay_ms ?? 900);
      return;
    }

    if (event.type === "audio.done" && event.session_id) {
      const key = `${event.session_id}:${event.index ?? 0}`;
      const chunks = ttsChunksRef.current[key] ?? [];
      if (chunks.length > 0) {
        queueAudio(new Blob(chunks, { type: "audio/mpeg" }));
      }
      delete ttsChunksRef.current[key];
      return;
    }

    if (event.type === "avatar.video" && event.video_url) {
      stopAudioPlayback();
      stopFramePlayback();
      queueAvatarVideo(resolveBackendAssetUrl(event.video_url));
      return;
    }

    if (event.type === "avatar.stream.start" && event.audio) {
      const streamKey = `${event.session_id ?? ""}:${event.index ?? 0}`;
      if (audioFallbackActiveRef.current && audioFallbackKeyRef.current === streamKey) {
        return;
      }
      if (streamFallbackTimerRef.current) {
        window.clearTimeout(streamFallbackTimerRef.current);
        streamFallbackTimerRef.current = null;
      }
      audioFallbackActiveRef.current = false;
      audioFallbackKeyRef.current = "";
      fallbackAudioRef.current = null;
      stopVideoPlayback();
      const existingBuffer = lipSyncBuffersRef.current[streamKey];
      lipSyncBuffersRef.current[streamKey] = {
        key: streamKey,
        sessionId: event.session_id ?? "",
        index: event.index ?? 0,
        audioBlob: new Blob([base64ToBuffer(event.audio)], {
          type: "audio/mpeg",
        }),
        frames: existingBuffer?.frames ?? [],
        done: existingBuffer?.done ?? false,
        fps: event.fps ?? 25,
        frameCount: event.frame_count ?? existingBuffer?.frameCount ?? 0,
        prebufferMs: event.prebuffer_ms ?? 180,
        emotion: event.emotion,
        startReceivedAt: performance.now(),
        error: existingBuffer?.error,
      };
      if (!lipSyncPlaybackQueueRef.current.includes(streamKey)) {
        lipSyncPlaybackQueueRef.current = [...lipSyncPlaybackQueueRef.current, streamKey];
      }
      if (event.emotion) {
        setCurrentEmotion(event.emotion);
      }
      streamFallbackTimerRef.current = window.setTimeout(() => {
        const buffer = lipSyncBuffersRef.current[streamKey];
        const isCurrentOrNext =
          activeStreamKeyRef.current === streamKey ||
          (!activeStreamKeyRef.current && lipSyncPlaybackQueueRef.current[0] === streamKey);
        if (!currentAudioRef.current && buffer?.audioBlob && isCurrentOrNext) {
          setAvatarMessage("Preparing first lip-sync frames.");
          reportClientMetric("lipsync_waiting_for_first_frame_ms", 3000, {
            reason: "no_frame_before_timeout",
          }, 0);
        }
      }, 3000);
      setFrameStreamingReady(true);
      setIsAvatarLoading(false);
      startFramePlayback();
      return;
    }

    if (event.type === "avatar.frame" && event.image) {
      const frameKey = `${event.session_id ?? ""}:${event.index ?? 0}`;
      if (audioFallbackActiveRef.current && audioFallbackKeyRef.current === frameKey) {
        return;
      }
      if (activeStreamKeyRef.current === frameKey && streamFallbackTimerRef.current) {
        window.clearTimeout(streamFallbackTimerRef.current);
        streamFallbackTimerRef.current = null;
      }
      if (event.emotion) {
        setCurrentEmotion(event.emotion);
      }
      const image = `data:image/jpeg;base64,${event.image}`;
      const imageElement = createFrameImage(image);
      void imageElement.decode?.().catch(() => undefined);
      const buffer =
        lipSyncBuffersRef.current[frameKey] ??
        {
          key: frameKey,
          sessionId: event.session_id ?? "",
          index: event.index ?? 0,
          frames: [],
          done: false,
          fps: streamFpsRef.current,
          frameCount: 0,
          prebufferMs: streamPrebufferMsRef.current,
          emotion: event.emotion,
          startReceivedAt: performance.now(),
        };
      const frame = {
        image,
        imageElement,
        timestampMs:
          event.timestamp_ms ??
          Math.round(((event.frame_index ?? buffer.frames.length) * 1000) / buffer.fps),
        index: event.frame_index ?? buffer.frames.length,
      };
      const nextBuffer = {
        ...buffer,
        done:
          buffer.done ||
          (buffer.frameCount > 0 && buffer.frames.length + 1 >= buffer.frameCount),
        frames: [...buffer.frames, frame].sort(
          (left, right) => left.timestampMs - right.timestampMs,
        ),
      };
      lipSyncBuffersRef.current[frameKey] = nextBuffer;
      if (activeStreamKeyRef.current === frameKey) {
        frameStreamDoneRef.current = nextBuffer.done;
        frameQueueRef.current = [...frameQueueRef.current, frame].sort(
          (left, right) => left.timestampMs - right.timestampMs,
        );
        reportClientMetric("frame_queue_depth", frameQueueRef.current.length, {
          newest_timestamp_ms: frameQueueRef.current.at(-1)?.timestampMs ?? 0,
        });
      }
      setIsFrameStreaming(true);
      startFramePlayback();
      return;
    }

    if (event.type === "avatar.stream.done") {
      const streamKey = `${event.session_id ?? ""}:${event.index ?? 0}`;
      const buffer = lipSyncBuffersRef.current[streamKey];
      if (buffer) {
        lipSyncBuffersRef.current[streamKey] = {
          ...buffer,
          done: true,
          error: event.error,
        };
      }
      if (activeStreamKeyRef.current === streamKey) {
        frameStreamDoneRef.current = true;
        reportClientMetric("frame_queue_depth", frameQueueRef.current.length, {
          stream_done: true,
        }, 0);
      }
      if (event.error) {
        setAvatarMessage(event.error);
        const audioBlob = buffer?.audioBlob;
        if (audioBlob && activeStreamKeyRef.current === streamKey && !currentAudioRef.current) {
          pendingStreamAudioRef.current = null;
          delete lipSyncBuffersRef.current[streamKey];
          lipSyncPlaybackQueueRef.current = lipSyncPlaybackQueueRef.current.filter(
            (key) => key !== streamKey,
          );
          activeStreamKeyRef.current = "";
          queueAudio(audioBlob);
        }
      }
      startFramePlayback();
      return;
    }

    if (event.type === "stt.completed" && event.text) {
      setMessages((current) => [...current, createMessage("user", event.text ?? "")]);
      return;
    }

    if (event.type === "turn.done" && event.session_id) {
      setIsAvatarLoading(false);
      if (event.emotion) {
        setCurrentEmotion(event.emotion);
      }
      finishAssistantMessage(event.session_id, event.text);
      return;
    }

    if (event.type === "turn.cancelled") {
      stopAudioPlayback();
      stopVideoPlayback();
      stopFramePlayback();
      setIsAvatarLoading(false);
      return;
    }

    if (event.type === "error") {
      stopAudioPlayback();
      stopVideoPlayback();
      stopFramePlayback();
      setIsAvatarLoading(false);
      setMessages((current) => [
        ...current,
        createMessage("system", event.message ?? "Realtime pipeline error."),
      ]);
    }
  }, [
    ensureAssistantTurn,
    finishAssistantMessage,
    ensureAssistantSentence,
    queueAudio,
    queueAvatarVideo,
    reportClientMetric,
    startFramePlayback,
    stopAudioPlayback,
    stopFramePlayback,
    stopVideoPlayback,
    updateAssistantMessage,
  ]);

  useEffect(() => {
    if (!wsUrl) {
      return;
    }

    const socket = new WebSocket(wsUrl);
    socketRef.current = socket;

    socket.onopen = () => setConnectionState("connected");

    socket.onmessage = (message) => {
      try {
        const event = JSON.parse(message.data) as ServerEvent;
        handleServerEvent(event);
      } catch {
        setMessages((current) => [
          ...current,
          createMessage("system", "Received a non-JSON realtime event."),
        ]);
      }
    };

    socket.onerror = () => setConnectionState("error");

    socket.onclose = () => {
      setConnectionState("disconnected");
      assistantBySessionRef.current = {};
      stopAudioPlayback();
      stopVideoPlayback();
      stopFramePlayback();
    };

    return () => {
      stopAudioPlayback();
      stopVideoPlayback();
      stopFramePlayback();
      socket.close();
    };
  }, [handleServerEvent, stopAudioPlayback, stopFramePlayback, stopVideoPlayback, wsUrl]);

  const sendMessage = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const text = input.trim();
    const socket = socketRef.current;

    if (!text || socket?.readyState !== WebSocket.OPEN) {
      return;
    }

    stopAudioPlayback();
    stopVideoPlayback();
    stopFramePlayback();
    setMessages((current) => [...current, createMessage("user", text)]);
    setIsAvatarLoading(true);
    socket.send(JSON.stringify({ type: "user.message", text }));
    setInput("");
  };

  const toggleRecording = async () => {
    const socket = socketRef.current;

    if (isRecording) {
      recorderRef.current?.stop();
      setIsRecording(false);
      return;
    }

    if (socket?.readyState !== WebSocket.OPEN) {
      return;
    }

    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const recorder = new MediaRecorder(stream);
    recorderRef.current = recorder;
    audioChunksRef.current = [];

    recorder.ondataavailable = (event) => {
      if (event.data.size > 0) {
        audioChunksRef.current.push(event.data);
      }
    };

    recorder.onstop = async () => {
      stream.getTracks().forEach((track) => track.stop());
      const audio = new Blob(audioChunksRef.current, { type: recorder.mimeType });
      socket.send(await audio.arrayBuffer());
    };

    recorder.start();
    setIsRecording(true);
  };

  const connected = connectionState === "connected";
  const chatMessages = messages.filter((message) => message.role !== "system");
  const latestAssistantText =
    [...messages].reverse().find((message) => message.role === "assistant")?.text ?? "";
  const assistantStreaming = messages.some(
    (message) => message.role === "assistant" && message.streaming,
  );

  return (
    <main className="min-h-screen overflow-hidden bg-[radial-gradient(circle_at_top_left,rgba(34,211,238,0.14),transparent_30%),radial-gradient(circle_at_bottom_right,rgba(168,85,247,0.10),transparent_28%),#050506] text-neutral-100">
      <div className="grid h-screen grid-cols-1 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        <section className="flex min-h-0 flex-col border-r border-white/10 bg-neutral-950/55 backdrop-blur-xl">
          <header className="sticky top-0 z-10 border-b border-white/10 bg-neutral-950/75 px-6 py-5 backdrop-blur-xl">
            <div className="flex items-center justify-between gap-4">
              <div className="flex min-w-0 items-center gap-3">
                <div className="flex h-10 w-10 items-center justify-center rounded-md border border-cyan-400/30 bg-cyan-400/10 text-sm font-semibold text-cyan-200">
                  LT
                </div>
                <div className="min-w-0">
                  <h1 className="text-xl font-semibold tracking-tight">LumaTalk</h1>
                  <p className="mt-1 truncate text-sm text-neutral-400">
                    {wsUrl || "Resolving realtime channel..."}
                  </p>
                </div>
              </div>
              <div className="flex shrink-0 items-center gap-2 rounded-md border border-white/10 bg-white/[0.04] px-3 py-2 text-xs text-neutral-300 shadow-lg shadow-black/20">
                <span
                  className={`h-2.5 w-2.5 rounded-full ${
                    connected ? "bg-emerald-400 shadow-[0_0_16px_rgba(52,211,153,0.9)]" : "bg-red-400"
                  }`}
                  title={connectionState}
                />
                <span className="capitalize">{connectionState}</span>
              </div>
            </div>
            <div className="mt-4 grid grid-cols-3 gap-2 text-xs text-neutral-400">
              <div className="rounded-md border border-white/10 bg-white/[0.035] px-3 py-2">
                <div className="text-neutral-500">AI</div>
                <div className="mt-1 font-medium text-neutral-200">
                  {openAiReady ? "Ready" : "Missing key"}
                </div>
              </div>
              <div className="rounded-md border border-white/10 bg-white/[0.035] px-3 py-2">
                <div className="text-neutral-500">Avatar</div>
                <div className="mt-1 font-medium text-neutral-200">
                  {musetalkReady ? "MuseTalk" : "Fallback"}
                </div>
              </div>
              <div className="rounded-md border border-white/10 bg-white/[0.035] px-3 py-2">
                <div className="text-neutral-500">Mode</div>
                <div className="mt-1 font-medium text-neutral-200">
                  {isRecording ? "Recording" : assistantStreaming ? "Streaming" : "Chat"}
                </div>
              </div>
            </div>
          </header>

          <div className="min-h-0 flex-1 overflow-y-auto px-6 py-6">
            {chatMessages.length === 0 ? (
              <div className="flex h-full items-center justify-center">
                <div className="max-w-md rounded-md border border-white/10 bg-white/[0.04] p-6 text-center shadow-2xl shadow-black/30 backdrop-blur">
                  <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-md border border-cyan-400/30 bg-cyan-400/10 text-sm font-semibold text-cyan-200">
                    LT
                  </div>
                  <h2 className="mt-4 text-lg font-semibold">Start a realtime avatar chat</h2>
                  <p className="mt-2 text-sm leading-6 text-neutral-400">
                    Ask a question or use the mic. Answers stream here while the avatar speaks on the right.
                  </p>
                  <div className="mt-5 grid grid-cols-2 gap-2 text-left text-xs text-neutral-400">
                    <div className="rounded border border-white/10 bg-neutral-950/60 px-3 py-2">Enter to send</div>
                    <div className="rounded border border-white/10 bg-neutral-950/60 px-3 py-2">Mic for voice</div>
                  </div>
                </div>
              </div>
            ) : (
              <div className="space-y-5">
                {chatMessages.map((message) => (
                  <div
                    key={message.id}
                    className={`flex ${message.role === "user" ? "justify-end" : "justify-start"}`}
                  >
                    <div
                      className={`max-w-[82%] rounded-md border px-4 py-3 text-sm leading-6 shadow-xl transition-colors ${
                        message.role === "user"
                          ? "border-cyan-400/30 bg-cyan-500/90 text-white shadow-cyan-950/25"
                          : "border-white/10 bg-white/[0.055] text-neutral-100 shadow-black/25 backdrop-blur"
                      }`}
                    >
                      <div className="mb-1 flex items-center justify-between gap-4 text-[11px] font-semibold uppercase tracking-wide opacity-70">
                        <span>{message.role === "user" ? "You" : "LumaTalk"}</span>
                        {message.streaming ? (
                          <span className="inline-flex items-center gap-1">
                            <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-cyan-300" />
                            Streaming
                          </span>
                        ) : null}
                      </div>
                      <div className="whitespace-pre-wrap break-words">
                        {message.text}
                        {message.streaming ? <span className="ml-1 animate-pulse opacity-70">...</span> : null}
                      </div>
                    </div>
                  </div>
                ))}
                {assistantStreaming ? (
                  <div className="flex justify-start">
                    <div className="flex items-center gap-2 rounded-md border border-white/10 bg-white/[0.04] px-3 py-2 text-xs text-neutral-400">
                      <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-cyan-300" />
                      <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-cyan-300 [animation-delay:120ms]" />
                      <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-cyan-300 [animation-delay:240ms]" />
                    </div>
                  </div>
                ) : null}
                <div ref={messagesEndRef} />
              </div>
            )}
            {chatMessages.length === 0 ? <div ref={messagesEndRef} /> : null}
          </div>

          <form onSubmit={sendMessage} className="border-t border-white/10 bg-neutral-950/70 px-6 py-5 backdrop-blur-xl">
            <div className="mb-3 flex items-center justify-between gap-3 text-xs text-neutral-400">
              <span className="truncate">Realtime session</span>
              <span>{openAiReady ? "OpenAI ready" : "OpenAI key missing"}</span>
            </div>
            <div className="flex gap-3 rounded-md border border-white/10 bg-white/[0.04] p-2 shadow-2xl shadow-black/30">
              <button
                type="button"
                onClick={toggleRecording}
                disabled={!connected}
                className={`h-11 w-12 shrink-0 rounded-md border text-xs font-semibold transition-colors hover:border-cyan-300/50 disabled:cursor-not-allowed disabled:opacity-50 ${
                  isRecording
                    ? "border-red-400 bg-red-500 text-white"
                    : "border-white/10 bg-neutral-900 text-neutral-100 hover:bg-neutral-800"
                }`}
                aria-label={isRecording ? "Stop recording" : "Start recording"}
                title="Mic"
              >
                MIC
              </button>
              <input
                value={input}
                onChange={(event) => setInput(event.target.value)}
                disabled={!connected}
                className="min-w-0 flex-1 rounded-md border border-transparent bg-transparent px-2 text-sm outline-none placeholder:text-neutral-500 focus:border-cyan-400/40 disabled:opacity-50"
                placeholder="Ask LumaTalk anything..."
                aria-label="Message"
              />
              <button
                type="submit"
                disabled={!connected || !input.trim()}
                className="h-11 rounded-md bg-cyan-400 px-5 text-sm font-semibold text-neutral-950 shadow-lg shadow-cyan-950/30 transition-colors hover:bg-cyan-300 disabled:cursor-not-allowed disabled:opacity-50"
              >
                Send
              </button>
            </div>
          </form>
        </section>

        <section className="flex min-h-0 flex-col bg-neutral-950/25 px-6 py-6 lg:px-8 lg:py-8">
          <div className="mb-5 flex items-center justify-between border-b border-white/10 pb-5">
            <div>
              <h2 className="text-lg font-semibold tracking-tight">Avatar Studio</h2>
              <p className="mt-1 text-sm text-neutral-400">{avatarStatus}</p>
            </div>
            <div className="flex items-center gap-3 text-sm text-neutral-400">
              <span className="rounded-md border border-white/10 bg-white/[0.04] px-2 py-1 text-xs capitalize">
                {currentEmotion}
              </span>
              <span className="rounded-md border border-white/10 bg-white/[0.04] px-2 py-1 text-xs">
                {isAvatarLoading ? "Loading" : "Ready"}
              </span>
              <span
                className={`h-3 w-3 rounded-full ${
                  isSpeaking ? "bg-cyan-300 shadow-[0_0_18px_rgba(103,232,249,0.9)]" : connected ? "bg-emerald-400" : "bg-red-400"
                }`}
              />
            </div>
          </div>

          <div className="flex min-h-0 flex-1 items-center justify-center">
            <div className="relative w-full max-w-[680px] rounded-md border border-white/10 bg-white/[0.045] p-4 shadow-2xl shadow-black/40 backdrop-blur-xl">
              <div
                className={`avatar-stage relative aspect-[3/4] w-full overflow-hidden rounded-md border border-white/10 bg-neutral-900 shadow-2xl shadow-black/30 ${
                  isSpeaking ? "is-speaking" : "is-idle"
                }`}
              >
                <NextImage
                  src={avatarImage}
                  alt="LumaTalk avatar"
                  fill
                  sizes="(min-width: 1024px) 50vw, 100vw"
                  unoptimized
                  className={`avatar-media h-full w-full object-cover transition-opacity duration-300 ${
                    avatarVideo || isFrameStreaming ? "opacity-0" : "opacity-100"
                  }`}
                />
                <canvas
                  ref={canvasRef}
                  className={`avatar-media lip-sync-media absolute inset-0 h-full w-full object-cover transition-opacity duration-200 ${
                    isFrameStreaming ? "opacity-100" : "opacity-0"
                  }`}
                />
                {avatarVideo ? (
                  <video
                    ref={currentVideoRef}
                    src={avatarVideo}
                    className="avatar-media lip-sync-media absolute inset-0 h-full w-full object-cover"
                    autoPlay
                    playsInline
                    onPlay={() => {
                      setIsSpeaking(true);
                      setFrameStreamingReady(true);
                    }}
                    onEnded={() => {
                      playNextVideoRef.current();
                    }}
                    onError={() => {
                      playNextVideoRef.current();
                    }}
                  />
                ) : null}
                <div className="avatar-breath" />
                <div className="avatar-blink" />
                {latestAssistantText ? (
                  <div className="absolute left-5 right-5 bottom-20 rounded-md border border-white/10 bg-neutral-950/80 px-4 py-3 text-center text-sm leading-6 text-neutral-100 shadow-xl shadow-black/30 backdrop-blur">
                    {latestAssistantText.split("\n").at(-1)}
                  </div>
                ) : null}
                <div className="absolute bottom-0 left-0 right-0 border-t border-white/10 bg-neutral-950/80 px-4 py-3 backdrop-blur">
                  <div className="flex items-center justify-between gap-3 text-sm">
                    <span className="inline-flex items-center gap-2">
                      <span className={`h-2 w-2 rounded-full ${isSpeaking ? "bg-cyan-300" : "bg-neutral-500"}`} />
                      {isSpeaking ? "Speaking" : connected ? "Listening" : "Offline"}
                    </span>
                    <span>
                      {frameStreamingReady
                        ? "Lip-sync streaming"
                        : musetalkReady
                          ? "MuseTalk ready"
                          : openAiReady
                            ? "Audio fallback"
                            : "AI key missing"}
                    </span>
                  </div>
                  {avatarMessage ? (
                    <p className="mt-2 line-clamp-2 text-xs text-neutral-400">{avatarMessage}</p>
                  ) : null}
                </div>
                {isAvatarLoading ? (
                  <div className="absolute inset-0 flex items-center justify-center bg-neutral-950/50 text-sm backdrop-blur">
                    <div className="rounded-md border border-white/10 bg-neutral-950/80 px-4 py-3 text-neutral-200">
                      Preparing avatar
                    </div>
                  </div>
                ) : null}
              </div>
              <div className="mt-4 grid grid-cols-3 gap-2 text-xs text-neutral-400">
                <div className="rounded-md border border-white/10 bg-neutral-950/60 px-3 py-2">
                  <div className="text-neutral-500">Connection</div>
                  <div className="mt-1 text-neutral-200 capitalize">{connectionState}</div>
                </div>
                <div className="rounded-md border border-white/10 bg-neutral-950/60 px-3 py-2">
                  <div className="text-neutral-500">Emotion</div>
                  <div className="mt-1 text-neutral-200 capitalize">{currentEmotion}</div>
                </div>
                <div className="rounded-md border border-white/10 bg-neutral-950/60 px-3 py-2">
                  <div className="text-neutral-500">Audio</div>
                  <div className="mt-1 text-neutral-200">{isSpeaking ? "Live" : "Idle"}</div>
                </div>
              </div>
            </div>
          </div>
        </section>
      </div>
    </main>
  );
}
