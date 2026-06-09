import argparse
import base64
import copy
import json
import os
import queue
import shutil
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

PROTOCOL_STDOUT = sys.stdout
sys.stdout = sys.stderr

import torch
from transformers import WhisperModel

import scripts.realtime_inference as rt


def send(payload):
    PROTOCOL_STDOUT.write(json.dumps(payload) + "\n")
    PROTOCOL_STDOUT.flush()


def build_args(parsed):
    return SimpleNamespace(
        version="v15",
        ffmpeg_path="./ffmpeg-4.4-amd64-static/",
        gpu_id=parsed.gpu_id,
        vae_type="sd-vae",
        unet_config="./models/musetalkV15/musetalk.json",
        unet_model_path="./models/musetalkV15/unet.pth",
        whisper_dir="./models/whisper",
        inference_config="",
        bbox_shift=parsed.bbox_shift,
        result_dir=parsed.result_dir,
        extra_margin=10,
        fps=parsed.fps,
        audio_padding_length_left=parsed.audio_padding_left,
        audio_padding_length_right=parsed.audio_padding_right,
        batch_size=parsed.batch_size,
        output_vid_name=None,
        use_saved_coord=True,
        saved_coord=True,
        parsing_mode="jaw",
        left_cheek_width=90,
        right_cheek_width=90,
        skip_save_images=False,
    )


def init_runtime(parsed):
    rt.args = build_args(parsed)
    os.makedirs(rt.args.result_dir, exist_ok=True)

    if not rt.fast_check_ffmpeg():
        path_separator = ";" if sys.platform == "win32" else ":"
        os.environ["PATH"] = f"{rt.args.ffmpeg_path}{path_separator}{os.environ['PATH']}"

    rt.device = torch.device(f"cuda:{rt.args.gpu_id}" if torch.cuda.is_available() else "cpu")
    rt.vae, rt.unet, rt.pe = rt.load_all_model(
        unet_model_path=rt.args.unet_model_path,
        vae_type=rt.args.vae_type,
        unet_config=rt.args.unet_config,
        device=rt.device,
    )
    rt.timesteps = torch.tensor([0], device=rt.device)

    rt.pe = rt.pe.half().to(rt.device)
    rt.vae.vae = rt.vae.vae.half().to(rt.device)
    rt.unet.model = rt.unet.model.half().to(rt.device)

    rt.audio_processor = rt.AudioProcessor(feature_extractor_path=rt.args.whisper_dir)
    rt.weight_dtype = rt.unet.model.dtype
    rt.whisper = WhisperModel.from_pretrained(rt.args.whisper_dir)
    rt.whisper = rt.whisper.to(device=rt.device, dtype=rt.weight_dtype).eval()
    rt.whisper.requires_grad_(False)

    rt.fp = rt.FaceParsing(
        left_cheek_width=rt.args.left_cheek_width,
        right_cheek_width=rt.args.right_cheek_width,
    )

    avatar_id = f"{parsed.avatar_id}_bbox_{parsed.bbox_shift}"
    avatar_root = Path(rt.args.result_dir) / rt.args.version / "avatars" / avatar_id
    preparation = not avatar_root.exists()
    return rt.Avatar(
        avatar_id=avatar_id,
        video_path=parsed.avatar_image,
        bbox_shift=parsed.bbox_shift,
        batch_size=rt.args.batch_size,
        preparation=preparation,
    )


def stream_avatar_frames(avatar, audio_path, fps, jpeg_quality):
    started = time.perf_counter()
    whisper_input_features, librosa_length = rt.audio_processor.get_audio_feature(
        audio_path,
        weight_dtype=rt.weight_dtype,
    )
    whisper_chunks = rt.audio_processor.get_whisper_chunk(
        whisper_input_features,
        rt.device,
        rt.weight_dtype,
        rt.whisper,
        librosa_length,
        fps=fps,
        audio_padding_length_left=rt.args.audio_padding_length_left,
        audio_padding_length_right=rt.args.audio_padding_length_right,
    )

    video_len = len(whisper_chunks)
    res_frame_queue = queue.Queue(maxsize=max(avatar.batch_size * 2, 4))
    error_queue = queue.Queue(maxsize=1)
    sentinel = object()
    avatar.idx = 0

    send(
        {
            "type": "stream.started",
            "success": True,
            "fps": fps,
            "frame_count": video_len,
            "audio_feature_ms": int((time.perf_counter() - started) * 1000),
        }
    )

    def blend_and_send():
        while True:
            try:
                res_frame = res_frame_queue.get(block=True, timeout=1)
            except queue.Empty:
                continue
            if res_frame is sentinel:
                return

            bbox = avatar.coord_list_cycle[avatar.idx % len(avatar.coord_list_cycle)]
            ori_frame = copy.deepcopy(avatar.frame_list_cycle[avatar.idx % len(avatar.frame_list_cycle)])
            x1, y1, x2, y2 = bbox

            try:
                res_frame = rt.cv2.resize(res_frame.astype("uint8"), (x2 - x1, y2 - y1))
                mask = avatar.mask_list_cycle[avatar.idx % len(avatar.mask_list_cycle)]
                mask_crop_box = avatar.mask_coords_list_cycle[
                    avatar.idx % len(avatar.mask_coords_list_cycle)
                ]
                combine_frame = rt.get_image_blending(
                    ori_frame,
                    res_frame,
                    bbox,
                    mask,
                    mask_crop_box,
                )
                ok, encoded = rt.cv2.imencode(
                    ".jpg",
                    combine_frame,
                    [int(rt.cv2.IMWRITE_JPEG_QUALITY), jpeg_quality],
                )
                if not ok:
                    raise RuntimeError("Unable to encode MuseTalk frame as JPEG.")

                send(
                    {
                        "type": "frame",
                        "success": True,
                        "index": avatar.idx,
                        "timestamp_ms": int(round((avatar.idx * 1000) / fps)),
                        "image": base64.b64encode(encoded.tobytes()).decode("ascii"),
                    }
                )
            except Exception as error:
                if error_queue.empty():
                    error_queue.put(str(error))
                return

            avatar.idx += 1

    process_thread = threading.Thread(target=blend_and_send, daemon=True)
    process_thread.start()

    try:
        gen = rt.datagen(whisper_chunks, avatar.input_latent_list_cycle, avatar.batch_size)
        for whisper_batch, latent_batch in gen:
            if not error_queue.empty():
                break

            audio_feature_batch = rt.pe(whisper_batch.to(rt.device))
            latent_batch = latent_batch.to(device=rt.device, dtype=rt.unet.model.dtype)
            pred_latents = rt.unet.model(
                latent_batch,
                rt.timesteps,
                encoder_hidden_states=audio_feature_batch,
            ).sample
            pred_latents = pred_latents.to(device=rt.device, dtype=rt.vae.vae.dtype)
            recon = rt.vae.decode_latents(pred_latents)
            for res_frame in recon:
                res_frame_queue.put(res_frame)
    except Exception as error:
        if error_queue.empty():
            error_queue.put(str(error))
    finally:
        res_frame_queue.put(sentinel)

    process_thread.join()

    if not error_queue.empty():
        raise RuntimeError(error_queue.get())

    send(
        {
            "type": "result",
            "success": True,
            "streamed": True,
            "frames": avatar.idx,
            "elapsed_ms": int((time.perf_counter() - started) * 1000),
        }
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--avatar-image", required=True)
    parser.add_argument("--result-dir", required=True)
    parser.add_argument("--avatar-id", default="lumatalk")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--bbox-shift", type=int, default=-7)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--audio-padding-left", type=int, default=2)
    parser.add_argument("--audio-padding-right", type=int, default=2)
    parser.add_argument("--gpu-id", type=int, default=0)
    parsed = parser.parse_args()

    started = time.perf_counter()
    avatar = init_runtime(parsed)
    send(
        {
            "type": "ready",
            "elapsed_ms": int((time.perf_counter() - started) * 1000),
            "cuda": torch.cuda.is_available(),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        }
    )

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue

        job = json.loads(line)
        if job.get("type") == "shutdown":
            send({"type": "shutdown"})
            return

        started = time.perf_counter()
        try:
            if job.get("type") == "stream":
                stream_avatar_frames(
                    avatar=avatar,
                    audio_path=job["audio_path"],
                    fps=rt.args.fps,
                    jpeg_quality=int(job.get("jpeg_quality", 82)),
                )
                continue

            output_name = job["output_name"]
            output_stem = Path(output_name).stem
            avatar.inference(
                audio_path=job["audio_path"],
                out_vid_name=output_stem,
                fps=rt.args.fps,
                skip_save_images=False,
            )
            output_path = (
                Path(avatar.video_out_path)
                / f"{output_stem}.mp4"
            ).resolve()
            target_path = Path(job["target_path"]).resolve()
            target_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(output_path, target_path)
            send(
                {
                    "type": "result",
                    "success": True,
                    "target_path": str(target_path),
                    "elapsed_ms": int((time.perf_counter() - started) * 1000),
                    "bytes": target_path.stat().st_size,
                }
            )
        except Exception as error:
            send(
                {
                    "type": "result",
                    "success": False,
                    "error": str(error),
                    "elapsed_ms": int((time.perf_counter() - started) * 1000),
                }
            )


if __name__ == "__main__":
    main()
