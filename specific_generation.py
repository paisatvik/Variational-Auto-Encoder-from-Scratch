import os
import warnings
os.environ['PYTHONWARNINGS'] = 'ignore'
warnings.simplefilter("ignore")
import torch
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor
from model import VAE
import torchvision.utils as vutils

input_dim = 784
latent_dim = 20
output_dim = 784

model = VAE(input_dim=input_dim, latent_dim=latent_dim, output_dim=output_dim)
model.load_state_dict(torch.load('vae_mnist.pth'))
model.eval()

train_dataset = MNIST('.', download=True, transform=ToTensor())

@torch.no_grad()
def generate_specific_samples(model, dataset, number=1):
    specific_samples = [data[0] for data in dataset if data[1] == number]
    if not specific_samples:
        raise ValueError(f"No samples found for label {number}")
    rand_index = torch.randint(0, len(specific_samples), (1,)).item()
    specific_sample = specific_samples[rand_index]
    mu, logvar = model.encoder(specific_sample.view(-1, input_dim))
    eps = torch.randn_like(logvar)
    z = mu + eps * torch.exp(0.5 * logvar)
    generated = model.decoder(z)
    return generated


while True:
    sample_to_generate = int(input("Enter the digit (0-9) you want to generate: "))
    specific_generated_samples = generate_specific_samples(model, train_dataset, number=sample_to_generate)
    vutils.save_image(specific_generated_samples.view(-1, 1, 28, 28), f'generated_specific_{sample_to_generate}.png', normalize=True)
