import argparse
import json
import os
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from transformers import CLIPTextModel, CLIPTokenizerFast
from diffusers import AutoencoderKL, UNet2DConditionModel, DDPMScheduler


class FrameClipDataset(Dataset):
    """Returns short clips (sequence of frames) and a prompt per clip."""
    def __init__(self, manifest_path, frames_per_clip=16, image_size=256):
        self.records = [json.loads(l) for l in open(manifest_path, 'r', encoding='utf-8')]
        self.frames_per_clip = frames_per_clip
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        frames = r.get('frames', [])
        # ensure we have exactly frames_per_clip frames; if fewer, repeat last
        clips = []
        for i in range(self.frames_per_clip):
            i2 = min(i, len(frames) - 1) if frames else None
            if i2 is None:
                # create a black image
                img = Image.new('RGB', (self.transform.transforms[0].size, self.transform.transforms[0].size), (0, 0, 0))
            else:
                img = Image.open(frames[i2]).convert('RGB')
            clips.append(self.transform(img))
        # stack to (T, C, H, W)
        clip_tensor = torch.stack(clips, dim=0)
        return {'images': clip_tensor, 'prompt': r.get('prompt', '')}


def train_loop(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    tokenizer = CLIPTokenizerFast.from_pretrained('openai/clip-vit-large-patch14')
    text_encoder = CLIPTextModel.from_pretrained('openai/clip-vit-large-patch14').to(device)

    vae = AutoencoderKL.from_pretrained(args.model_name_or_path, subfolder='vae').to(device)
    unet = UNet2DConditionModel.from_pretrained(args.model_name_or_path, subfolder='unet').to(device)
    scheduler = DDPMScheduler.from_pretrained(args.model_name_or_path, subfolder='scheduler')

    dataset = FrameClipDataset(args.manifest, frames_per_clip=args.frames_per_clip, image_size=args.image_size)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)

    optimizer = torch.optim.AdamW(unet.parameters(), lr=args.lr)

    for epoch in range(args.epochs):
        for batch in loader:
            # batch['images']: (B, T, C, H, W)
            images = batch['images'].to(device)
            prompts = batch['prompt']
            B, T, C, H, W = images.shape

            # encode prompts: (B, seq_len, dim)
            inputs = tokenizer(prompts, padding='max_length', truncation=True, max_length=77, return_tensors='pt')
            input_ids = inputs.input_ids.to(device)
            encoder_hidden_states = text_encoder(input_ids)[0]

            # flatten frames for VAE encoding: (B*T, C, H, W)
            images_flat = images.view(B * T, C, H, W)
            with torch.no_grad():
                vae_out = vae.encode(images_flat)
                latents = vae_out.latent_dist.sample() * 0.18215

            # reshape latents to (B*T, latent_C, h, w) already
            # sample noise and timesteps per sample (B*T,)
            noise = torch.randn_like(latents)
            timesteps = torch.randint(0, scheduler.config.num_train_timesteps, (latents.shape[0],), device=device).long()
            noisy_latents = scheduler.add_noise(latents, noise, timesteps)

            # prepare conditioning: repeat encoder states per frame -> (B*T, seq_len, dim)
            enc_rep = encoder_hidden_states.unsqueeze(1).repeat(1, T, 1, 1).view(B * T, encoder_hidden_states.shape[1], encoder_hidden_states.shape[2])

            # run unet on flattened frames
            pred = unet(noisy_latents, timesteps, enc_rep).sample
            loss = torch.nn.functional.mse_loss(pred, noise)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        print(f'Epoch {epoch+1} done, loss={loss.item():.4f}')
        # save checkpoint
        save_dir = Path(args.output_dir) / f'checkpoint-epoch{epoch+1}'
        save_dir.mkdir(parents=True, exist_ok=True)
        unet.save_pretrained(save_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--model_name_or_path', default='runwayml/stable-diffusion-v1-5')
    parser.add_argument('--output_dir', default='runs')
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--image_size', type=int, default=256)
    parser.add_argument('--frames_per_clip', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--lr', type=float, default=5e-6)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    train_loop(args)


if __name__ == '__main__':
    main()
