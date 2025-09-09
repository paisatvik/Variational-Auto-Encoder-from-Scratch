import torch
from model import VAE
import torchvision.utils as vutils

input_dim = 784
latent_dim = 20
output_dim = 784

model = VAE(input_dim=input_dim, latent_dim=latent_dim, output_dim=output_dim)
model.load_state_dict(torch.load('vae_mnist.pth'))
model.eval()

with torch.no_grad():
    # Sample a single latent vector from standard normal
    z = torch.randn(1, latent_dim)
    generated = model.decoder(z)
    # Save generated sample as image
    vutils.save_image(generated.view(-1, 1, 28, 28), 'generated_samples.png', normalize=True)
