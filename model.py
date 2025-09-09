import torch
from torch import nn

class VAE(nn.Module):
    def __init__(self, input_dim=784, latent_dim=20, output_dim=784):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 256)
        self.fc21 = nn.Linear(256, latent_dim)
        self.fc22 = nn.Linear(256, latent_dim)
        self.fc3 = nn.Linear(latent_dim, 256)
        self.fc4 = nn.Linear(256, output_dim)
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
