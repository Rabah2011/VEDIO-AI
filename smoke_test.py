"""Smoke test: validate manifest and that frames were extracted.

Run:
    python smoke_test.py --manifest data/processed/manifest.jsonl
"""
import argparse
import json
import os
from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True)
    args = parser.parse_args()

    records = [json.loads(l) for l in open(args.manifest, 'r', encoding='utf-8')]
    print(f'Found {len(records)} records in manifest')
    for r in records:
        print('\nRecord:', r.get('id'))
        print(' Prompt:', r.get('prompt'))
        frames = r.get('frames') or []
        print(' Frames count:', len(frames))
        if frames:
            for i, f in enumerate(frames[:3]):
                ok = os.path.exists(f)
                print(f'  {i}: {f} exists={ok}')
                if ok:
                    try:
                        im = Image.open(f)
                        print('   size:', im.size, 'mode:', im.mode)
                        im.close()
                    except Exception as e:
                        print('   failed to open:', e)
        else:
            print('  No frames for this record. Run dataset_prep again or check ffmpeg availability.')

if __name__ == '__main__':
    main()
