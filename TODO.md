# TODO List for Training AI and Fixing Website Video Display

## 1. Install Dependencies
- [x] Run `pip install -r requirements.txt` to install all required packages including opencv-python, ffmpeg-python, etc.

## 2. Prepare Dataset
- [ ] Run `python dataset_prep.py --input_dir data/raw_videos --output_dir data/processed --frames_per_clip 16 --frame_size 256` to extract frames and audio from raw videos and create manifest.jsonl.

## 3. Train the AI Model
- [ ] Run `python train.py --manifest data/processed/manifest.jsonl --output_dir runs/exp1 --model_name_or_path runwayml/stable-diffusion-v1-5 --batch_size 2 --epochs 1` to fine-tune the Stable Diffusion model on the video frames (using 1 epoch for quick testing).

## 4. Modify Web App for Actual Video Generation
- [ ] Update `web/app.py`:
  - Add imports for inference (torch, diffusers, etc.).
  - Load the trained model components (unet, vae, scheduler, tokenizer, text_encoder) from the checkpoint.
  - Implement a `generate_video` function that:
    - Takes a prompt.
    - Generates a sequence of frames using the diffusion model.
    - Saves frames as images.
    - Uses opencv to create an MP4 video from the frames.
    - Saves the video in `web/generated_videos/`.
  - Modify the `/generate` endpoint to call `generate_video` instead of returning sample URLs.
  - Add a new route `/generated_videos/<path:filename>` to serve generated videos.
- [ ] Create the `web/generated_videos/` directory.

## 5. Test the Web App
- [ ] Run `python web/app.py` to start the Flask server.
- [ ] Use browser to access http://localhost:7860, enter a prompt, click Generate, and verify that a generated video is displayed below.

## Notes
- Training may require significant compute; if issues arise, reduce batch_size or epochs.
- Video generation will take time; consider optimizing or adding progress indicators in future.
- Ensure ffmpeg binary is installed on the system for dataset preparation (ffmpeg-python requires it).
