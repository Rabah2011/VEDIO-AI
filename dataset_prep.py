import argparse
import os
import json
import math
import ffmpeg
import glob
import shutil


def infer_prompt_from_filename(filename: str) -> str:
    name = os.path.splitext(os.path.basename(filename))[0]
    # replace underscores/digits with spaces and clean
    prompt = ''.join(ch if (ch.isalnum() or ch in " _-'") else ' ' for ch in name)
    prompt = prompt.replace('_', ' ').strip()
    if not prompt:
        prompt = 'A generic video.'
    return prompt


def extract_audio(video_path, out_wav):
    try:
        probe = ffmpeg.probe(video_path)
        has_audio = any(s['codec_type'] == 'audio' for s in probe['streams'])
    except Exception:
        has_audio = False
    if not has_audio:
        return None
    try:
        stream = ffmpeg.input(video_path)
        audio = stream.audio
        audio.output(out_wav, ac=1, ar=16000).overwrite_output().run(quiet=True)
        return out_wav
    except Exception:
        return None


def extract_frames(video_path, out_dir, frames_per_clip=16, target_size=256):
    import cv2
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames == 0:
        cap.release()
        return []
    indices = [math.floor(i * total_frames / frames_per_clip) for i in range(frames_per_clip)]
    saved = []
    for idx_count, frame_idx in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if ret:
            frame = cv2.resize(frame, (target_size, target_size))
            out_path = os.path.join(out_dir, f'frame_{idx_count:04d}.png')
            cv2.imwrite(out_path, frame)
            saved.append(out_path)
    cap.release()
    return saved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_dir', required=True)
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--frames_per_clip', type=int, default=16)
    parser.add_argument('--frame_size', type=int, default=256)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    manifests = []

    for fname in os.listdir(args.input_dir):
        if not fname.lower().endswith(('.mp4', '.mov', '.mkv', '.webm')):
            continue
        vid_path = os.path.join(args.input_dir, fname)
        clip_id = os.path.splitext(fname)[0]
        clip_out = os.path.join(args.output_dir, clip_id)
        frames_out = os.path.join(clip_out, 'frames')
        audio_out = os.path.join(clip_out, 'audio')
        os.makedirs(frames_out, exist_ok=True)
        os.makedirs(audio_out, exist_ok=True)

        frames = extract_frames(vid_path, frames_out, frames_per_clip=args.frames_per_clip, target_size=args.frame_size)
        wav_path = os.path.join(audio_out, 'audio.wav')
        audio = extract_audio(vid_path, wav_path)

        prompt = infer_prompt_from_filename(fname)

        manifest = {
            'id': clip_id,
            'video_path': vid_path,
            'frames': frames,
            'audio': audio if audio else None,
            'prompt': prompt,
            'consent': False
        }
        manifests.append(manifest)

    manifest_path = os.path.join(args.output_dir, 'manifest.jsonl')
    with open(manifest_path, 'w', encoding='utf-8') as f:
        for m in manifests:
            f.write(json.dumps(m) + '\n')
    print('Wrote manifest:', manifest_path)


if __name__ == '__main__':
    main()
