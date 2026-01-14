"""Create two tiny sample MP4 videos for smoke-testing the pipeline.

Run:
    python create_sample_videos.py --out_dir data/raw_videos --duration 2 --fps 12

This creates `sample1.mp4` and `sample2.mp4` in the output dir.
"""
import argparse
import os
import cv2
import numpy as np


def make_video(path, duration=2, fps=12, size=(256, 256), variant=1):
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(path, fourcc, fps, size)
    frames = int(duration * fps)
    for t in range(frames):
        img = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        # moving circle / rectangle
        if variant == 1:
            x = int((t / frames) * (size[0] - 40)) + 20
            y = size[1] // 2
            cv2.circle(img, (x, y), 30, (0, 200, 255), -1)
        else:
            x = int((t / frames) * (size[0] - 80)) + 40
            y = int(size[1]//2 + 30 * np.sin(2 * np.pi * t / frames))
            cv2.rectangle(img, (x-30, y-20), (x+30, y+20), (200, 50, 50), -1)
        # add moving text
        cv2.putText(img, f"Frame {t}", (10, size[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230,230,230), 1)
        out.write(img)
    out.release()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out_dir', default='data/raw_videos')
    parser.add_argument('--duration', type=float, default=2.0)
    parser.add_argument('--fps', type=int, default=12)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    p1 = os.path.join(args.out_dir, 'sample1.mp4')
    p2 = os.path.join(args.out_dir, 'sample2.mp4')
    make_video(p1, duration=args.duration, fps=args.fps, size=(256,256), variant=1)
    make_video(p2, duration=args.duration, fps=args.fps, size=(256,256), variant=2)
    print('Wrote sample videos:', p1, p2)


if __name__ == '__main__':
    main()
