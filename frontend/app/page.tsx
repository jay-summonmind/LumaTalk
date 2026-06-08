"use client";

import { FormEvent, useCallback, useEffect, useRef, useState } from "react";

type ChatMessage = {
  id: string;
  role: "user" | "assistant" | "system";
  text: string;
  streaming?: boolean;
};

type ConnectionState = "connecting" | "connected" | "disconnected" | "error";

type ServerEvent = {
  type: string;
  session_id?: string;
  index?: number;
  frame_index?: number;
  fps?: number;
  frame_count?: number;
  text?: string;
  message?: string;
  audio?: string;
  image?: string;
  error?: string;
  video_url?: string;
  openai_key_configured?: boolean;
  status?: string;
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

export default function HomePage() {
  const [wsUrl, setWsUrl] = useState("");
  const socketRef = useRef<WebSocket | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const audioChunksRef = useRef<BlobPart[]>([]);
  const ttsChunksRef = useRef<Record<string, BlobPart[]>>({});
  const assistantBySessionRef = useRef<Record<string, string>>({});
  const audioQueueRef = useRef<Blob[]>([]);
  const playNextAudioRef = useRef<() => void>(() => {});
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const frameQueueRef = useRef<string[]>([]);
  const frameTimerRef = useRef<number | null>(null);
  const frameStreamDoneRef = useRef(false);
  const streamFpsRef = useRef(25);
  const pendingStreamAudioRef = useRef<Blob | null>(null);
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

  useEffect(() => {
    const timer = window.setTimeout(() => {
      setWsUrl(resolveWebSocketUrl());
    }, 0);

    return () => window.clearTimeout(timer);
  }, []);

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
    if (frameTimerRef.current) {
      window.clearTimeout(frameTimerRef.current);
      frameTimerRef.current = null;
    }
    frameQueueRef.current = [];
    frameStreamDoneRef.current = false;
    pendingStreamAudioRef.current = null;
    setIsFrameStreaming(false);
  }, []);

  const drawFrame = useCallback((source: string) => {
    const canvas = canvasRef.current;
    if (!canvas) {
      return;
    }

    const image = new Image();
    image.onload = () => {
      if (canvas.width !== image.naturalWidth || canvas.height !== image.naturalHeight) {
        canvas.width = image.naturalWidth;
        canvas.height = image.naturalHeight;
      }

      const context = canvas.getContext("2d");
      context?.drawImage(image, 0, 0, canvas.width, canvas.height);
    };
    image.src = source;
  }, []);

  const startFramePlayback = useCallback(() => {
    if (frameTimerRef.current) {
      return;
    }

    const tick = () => {
      const nextFrame = frameQueueRef.current.shift();
      if (!nextFrame) {
        if (frameStreamDoneRef.current) {
          frameTimerRef.current = null;
          setIsFrameStreaming(false);
          return;
        }

        frameTimerRef.current = window.setTimeout(tick, 8);
        return;
      }

      if (pendingStreamAudioRef.current) {
        queueAudio(pendingStreamAudioRef.current);
        pendingStreamAudioRef.current = null;
      }

      drawFrame(nextFrame);
      setIsSpeaking(true);
      setIsFrameStreaming(true);
      frameTimerRef.current = window.setTimeout(
        tick,
        Math.max(8, Math.round(1000 / streamFpsRef.current)),
      );
    };

    tick();
  }, [drawFrame, queueAudio]);

  const updateAssistantMessage = useCallback((sessionId: string, delta: string) => {
    setMessages((current) => {
      const activeId = assistantBySessionRef.current[sessionId];

      if (!activeId) {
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

  const finishAssistantMessage = useCallback((sessionId: string, finalText?: string) => {
    setMessages((current) => {
      const activeId = assistantBySessionRef.current[sessionId];

      if (!activeId && finalText) {
        return [...current, createMessage("assistant", finalText)];
      }

      return current.map((message) =>
        message.id === activeId
          ? {
              ...message,
              text: message.text || finalText || message.text,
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

    if (event.type === "assistant.delta" && event.text && event.session_id) {
      setIsSpeaking(true);
      updateAssistantMessage(event.session_id, event.text);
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
      setIsSpeaking(true);
      const key = `${event.session_id}:${event.index ?? 0}`;
      const chunks = ttsChunksRef.current[key] ?? [];
      chunks.push(base64ToBuffer(event.audio));
      ttsChunksRef.current[key] = chunks;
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
      stopAudioPlayback();
      stopVideoPlayback();
      stopFramePlayback();
      pendingStreamAudioRef.current = new Blob([base64ToBuffer(event.audio)], {
        type: "audio/mpeg",
      });
      streamFpsRef.current = event.fps ?? 25;
      frameStreamDoneRef.current = false;
      setFrameStreamingReady(true);
      setIsAvatarLoading(false);
      return;
    }

    if (event.type === "avatar.frame" && event.image) {
      frameQueueRef.current.push(`data:image/jpeg;base64,${event.image}`);
      setIsFrameStreaming(true);
      startFramePlayback();
      return;
    }

    if (event.type === "avatar.stream.done") {
      frameStreamDoneRef.current = true;
      if (event.error) {
        setAvatarMessage(event.error);
      }
      return;
    }

    if (event.type === "stt.completed" && event.text) {
      setMessages((current) => [...current, createMessage("user", event.text ?? "")]);
      return;
    }

    if (event.type === "turn.done" && event.session_id) {
      setIsAvatarLoading(false);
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
    finishAssistantMessage,
    queueAudio,
    queueAvatarVideo,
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

  return (
    <main className="min-h-screen bg-neutral-950 text-neutral-100">
      <div className="grid min-h-screen grid-cols-1 lg:grid-cols-[420px_1fr]">
        <section className="flex min-h-screen flex-col border-r border-neutral-800 bg-neutral-900">
          <header className="border-b border-neutral-800 px-5 py-4">
            <div className="flex items-center justify-between gap-3">
              <div>
                <h1 className="text-xl font-semibold">LumaTalk</h1>
                <p className="mt-1 text-sm text-neutral-400">{wsUrl || "Resolving realtime channel..."}</p>
              </div>
              <span
                className={`h-3 w-3 rounded-full ${
                  connected ? "bg-emerald-400" : "bg-red-400"
                }`}
                title={connectionState}
              />
            </div>
          </header>

          <div className="flex-1 space-y-3 overflow-y-auto px-4 py-5">
            {messages.map((message) => (
              <div
                key={message.id}
                className={`rounded-md px-3 py-2 text-sm leading-6 ${
                  message.role === "user"
                    ? "ml-8 bg-cyan-600 text-white"
                    : message.role === "assistant"
                      ? "mr-8 bg-neutral-800"
                      : "bg-neutral-950 text-neutral-400"
                }`}
              >
                {message.text}
                {message.streaming ? <span className="ml-1 opacity-70">...</span> : null}
              </div>
            ))}
          </div>

          <form onSubmit={sendMessage} className="border-t border-neutral-800 p-4">
            <div className="mb-3 flex items-center justify-between text-xs text-neutral-400">
              <span>{connectionState}</span>
              <span>{openAiReady ? "OpenAI ready" : "OpenAI key missing"}</span>
            </div>
            <div className="flex gap-2">
              <button
                type="button"
                onClick={toggleRecording}
                disabled={!connected}
                className={`h-11 w-11 shrink-0 rounded-md text-sm font-semibold ${
                  isRecording ? "bg-red-500" : "bg-neutral-800"
                } disabled:cursor-not-allowed disabled:opacity-50`}
                title="Mic"
              >
                MIC
              </button>
              <input
                value={input}
                onChange={(event) => setInput(event.target.value)}
                disabled={!connected}
                className="min-w-0 flex-1 rounded-md border border-neutral-700 bg-neutral-950 px-3 text-sm outline-none focus:border-cyan-400 disabled:opacity-50"
                placeholder="Message"
              />
              <button
                type="submit"
                disabled={!connected || !input.trim()}
                className="h-11 rounded-md bg-cyan-500 px-4 text-sm font-semibold text-neutral-950 disabled:cursor-not-allowed disabled:opacity-50"
              >
                Send
              </button>
            </div>
          </form>
        </section>

        <section className="flex min-h-screen flex-col bg-neutral-950 px-8 py-8">
          <div className="mb-4 flex items-center justify-between border-b border-neutral-800 pb-4">
            <div>
              <h2 className="text-lg font-semibold">Avatar</h2>
              <p className="mt-1 text-sm text-neutral-400">{avatarStatus}</p>
            </div>
            <div className="flex items-center gap-3 text-sm text-neutral-400">
              <span>{isAvatarLoading ? "Loading" : "Ready"}</span>
              <span
                className={`h-3 w-3 rounded-full ${
                  isSpeaking ? "bg-cyan-300" : connected ? "bg-emerald-400" : "bg-red-400"
                }`}
              />
            </div>
          </div>

          <div className="flex flex-1 items-center justify-center">
            <div className="relative aspect-[3/4] w-full max-w-[560px] overflow-hidden rounded-md border border-neutral-800 bg-neutral-900">
              <img
                src={avatarImage}
                alt="LumaTalk avatar"
                className={`h-full w-full object-cover transition-transform duration-100 ${
                  isSpeaking && !frameStreamingReady ? "scale-[1.006]" : ""
                } ${avatarVideo || isFrameStreaming ? "opacity-0" : "opacity-100"}`}
              />
              <canvas
                ref={canvasRef}
                className={`absolute inset-0 h-full w-full object-cover ${
                  isFrameStreaming ? "opacity-100" : "opacity-0"
                }`}
              />
              {avatarVideo ? (
                <video
                  ref={currentVideoRef}
                  src={avatarVideo}
                  className="absolute inset-0 h-full w-full object-cover"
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
              <div className="absolute bottom-0 left-0 right-0 border-t border-neutral-800 bg-neutral-950/80 px-4 py-3 backdrop-blur">
                <div className="flex items-center justify-between gap-3 text-sm">
                  <span>{isSpeaking ? "Speaking" : connected ? "Listening" : "Offline"}</span>
                  <span>
                    {frameStreamingReady
                      ? "Lip-sync streaming"
                      : musetalkReady
                        ? "MuseTalk ready"
                        : openAiReady
                          ? "Audio-reactive fallback"
                          : "AI key missing"}
                  </span>
                </div>
                {avatarMessage ? (
                  <p className="mt-2 line-clamp-2 text-xs text-neutral-400">{avatarMessage}</p>
                ) : null}
              </div>
              {isAvatarLoading ? (
                <div className="absolute inset-0 flex items-center justify-center bg-neutral-950/40 text-sm">
                  Preparing avatar
                </div>
              ) : null}
            </div>
          </div>
        </section>
      </div>
    </main>
  );
}
