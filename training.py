import torch
from torch.utils.data import DataLoader
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor
import tqdm
from model import VAE, loss_function


def train_vae(model, dataset, input_dim, epochs=10, batch_size=32, learning_rate=1e-3, LOSS_TYPE='BCE'):
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    model.train()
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

if __name__ == "__main__":
    LOSS_TYPE = 'BCE'  # or 'MSE'
    train_dataset = MNIST('.', download=True, transform=ToTensor())
    example_data = train_dataset[0][0]
    input_dim = example_data.numel()
    model = VAE(input_dim=input_dim, latent_dim=20, output_dim=input_dim)
    trained_model = train_vae(model, train_dataset, input_dim=input_dim, epochs=2, batch_size=128, learning_rate=1e-3, LOSS_TYPE=LOSS_TYPE)
    torch.save(trained_model.state_dict(), 'vae_mnist_{0}.pth'.format(LOSS_TYPE))
