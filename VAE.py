import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor
import tqdm
import torchvision.utils as vutils


class VAE(nn.Module):
    def __init__(self, input_dim=784, latent_dim=20, output_dim=784):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 256)
        self.fc21 = nn.Linear(256, latent_dim)
        self.fc22 = nn.Linear(256, latent_dim)
        self.fc3 = nn.Linear(latent_dim, 256)
        self.fc4 = nn.Linear(256, output_dim)
        self.mu = None
        self.std = None
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.output_dim = output_dim

    def encoder(self, x):
        x = torch.relu(self.fc1(x))
        return self.fc21(x), self.fc22(x)

    def decoder(self, z):
        z = torch.relu(self.fc3(z))
        return torch.sigmoid(self.fc4(z))

    def forward(self, x):
        mu, logvar = self.encoder(x)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        recon_x = self.decoder(z)
        return recon_x, mu, logvar

def loss_function(recon_x, x, mu, logvar, LOSS_TYPE='BCE'):
    BCE = nn.functional.binary_cross_entropy(recon_x, x, reduction='sum')
    MSE = nn.functional.mse_loss(recon_x, x, reduction='sum')
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    if LOSS_TYPE == 'BCE':
        return BCE + KLD
    elif LOSS_TYPE == 'MSE':
        return MSE + KLD
    else:
        raise ValueError("Unknown loss type")


def train_vae(model, dataset, input_dim, epochs=10, batch_size=32, learning_rate=1e-3, LOSS_TYPE='BCE'):
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    model.train()
    #add tqdm for progress bar
    for epoch in range(epochs):
        train_loss = 0
        print("Epoch {}/{}".format(epoch+1, epochs))
        for batch in tqdm.tqdm(dataloader):
            optimizer.zero_grad()
            recon_batch, mu, logvar = model(batch[0].view(-1, input_dim))
            loss = loss_function(recon_batch, batch[0].view(-1, input_dim), mu, logvar, LOSS_TYPE)
            loss.backward()
            train_loss += loss.item()
            optimizer.step()
        print(f'Epoch {epoch+1}, Loss: {train_loss / len(dataloader.dataset)}')

    return model

def generate_samples(model):
    # Sample a single latent vector from standard normal
    z = torch.randn(1, model.latent_dim)
    generated = model.decoder(z)
    return generated

def generate_specific_samples(model, dataset, number=1):

    #sample from dataset where label == number
    specific_samples = [data[0] for data in dataset if data[1] == number]
    if not specific_samples:
        raise ValueError(f"No samples found for label {number}")

    rand_index = torch.randint(0, len(specific_samples), (1,)).item()
    specific_samples = [specific_samples[rand_index]]

    # Use the first sample's latent representation
    mu, logvar = model.encoder(specific_samples[0].view(-1, model.input_dim))
    eps = torch.randn_like(logvar)
    z = mu + eps * torch.exp(0.5 * logvar)
    generated = model.decoder(z)
    return generated


train_dataset = MNIST('.', download=True, transform=ToTensor())

#infer input_dim from dataset
example_data = train_dataset[0][0]

input_dim = example_data.numel()

#viz input data
import matplotlib.pyplot as plt

plt.imshow(example_data.view(28, 28).detach().numpy(), cmap='gray')
plt.axis('off')
plt.show()

model = VAE(input_dim=input_dim, latent_dim=20, output_dim=input_dim)

trained_model = train_vae(model, train_dataset, input_dim=input_dim, epochs=2, batch_size=128, learning_rate=1e-3, LOSS_TYPE='BCE')

torch.save(trained_model.state_dict(), 'vae_mnist.pth')

generated_samples = generate_samples(trained_model)

#save generated samples as images
vutils.save_image(generated_samples.view(-1, 1, 28, 28), 'generated_samples.png', normalize=True)

sample_to_generate = 3
specific_generated_samples = generate_specific_samples(trained_model, train_dataset, number=sample_to_generate)
vutils.save_image(specific_generated_samples.view(-1, 1, 28, 28), f'generated_specific_{sample_to_generate}.png', normalize=True)