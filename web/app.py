from flask import Flask, render_template, request, jsonify, send_from_directory
import os
import torch
from diffusers import AutoencoderKL, UNet2DConditionModel, DDPMScheduler
from transformers import CLIPTextModel, CLIPTokenizerFast
import cv2
import numpy as np
from PIL import Image
import shutil

APP_ROOT = os.path.dirname(os.path.dirname(__file__))
VIDEOS_DIR = os.path.join(APP_ROOT, 'data', 'raw_videos')
GENERATED_DIR = os.path.join(APP_ROOT, 'web', 'generated_videos')

app = Flask(__name__, template_folder='templates', static_folder='static')

# Load model components
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model_name_or_path = 'runwayml/stable-diffusion-v1-5'
checkpoint_path = os.path.join(APP_ROOT, 'runs', 'exp1', 'checkpoint-epoch1')
tokenizer = CLIPTokenizerFast.from_pretrained('openai/clip-vit-large-patch14')
text_encoder = CLIPTextModel.from_pretrained('openai/clip-vit-large-patch14').to(device)
vae = AutoencoderKL.from_pretrained(model_name_or_path, subfolder='vae').to(device)
if os.path.exists(checkpoint_path):
    unet = UNet2DConditionModel.from_pretrained(checkpoint_path).to(device)
else:
    unet = UNet2DConditionModel.from_pretrained(model_name_or_path, subfolder='unet').to(device)
scheduler = DDPMScheduler.from_pretrained(model_name_or_path, subfolder='scheduler')

def generate_video(prompt, num_frames=8, height=256, width=256):
    # Encode prompt
    inputs = tokenizer(prompt, padding='max_length', truncation=True, max_length=77, return_tensors='pt')
    input_ids = inputs.input_ids.to(device)
    encoder_hidden_states = text_encoder(input_ids)[0]

    frames = []
    for _ in range(num_frames):
        # Sample noise
        latents = torch.randn(1, unet.config.in_channels, height // 8, width // 8).to(device)
        # Denoise
        scheduler.set_timesteps(50)
        for t in scheduler.timesteps:
            latent_model_input = scheduler.scale_model_input(latents, t)
            with torch.no_grad():
                noise_pred = unet(latent_model_input, t, encoder_hidden_states).sample
            latents = scheduler.step(noise_pred, t, latents).prev_sample
        # Decode
        with torch.no_grad():
            image = vae.decode(latents / 0.18215).sample
        image = (image / 2 + 0.5).clamp(0, 1)
        image = image.cpu().permute(0, 2, 3, 1).numpy()[0]
        image = (image * 255).astype(np.uint8)
        frames.append(image)

    # Save frames
    temp_dir = os.path.join(APP_ROOT, 'web', 'temp_frames')
    os.makedirs(temp_dir, exist_ok=True)
    frame_paths = []
    for i, frame in enumerate(frames):
        img = Image.fromarray(frame)
        path = os.path.join(temp_dir, f'frame_{i:04d}.png')
        img.save(path)
        frame_paths.append(path)

    # Make video
    os.makedirs(GENERATED_DIR, exist_ok=True)
    video_path = os.path.join(GENERATED_DIR, 'generated.mp4')
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(video_path, fourcc, 8, (width, height))
    for path in frame_paths:
        img = cv2.imread(path)
        out.write(img)
    out.release()

    # Cleanup
    shutil.rmtree(temp_dir)
    return 'generated.mp4'


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/generate', methods=['POST'])
def generate():
    data = request.json or {}
    prompt = (data.get('prompt') or '').strip()

    if not prompt:
        return jsonify({'error': 'Prompt is required.'}), 400

    try:
        video_file = generate_video(prompt)
        return jsonify({'video_url': f'/generated_videos/{video_file}'})
    except Exception as e:
        return jsonify({'error': f'Generation failed: {str(e)}'}), 500


@app.route('/raw_videos/<path:filename>')
def serve_video(filename):
    return send_from_directory(VIDEOS_DIR, filename)


@app.route('/generated_videos/<path:filename>')
def serve_generated(filename):
    return send_from_directory(GENERATED_DIR, filename)


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=7860, debug=True)
