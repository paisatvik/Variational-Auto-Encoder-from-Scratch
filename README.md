# Variational Autoencoder (VAE) on MNIST

This project implements a Variational Autoencoder (VAE) for generating handwritten digits using the MNIST dataset. The code is organized into modular files for model definition, training, inference, and specific digit generation.

## Project Structure
- `model.py`: Contains the VAE model class and loss function.
- `training.py`: Trains the VAE on MNIST and saves the model.
- `inference.py`: Loads the trained model and generates random digit samples.
- `specific_generation.py`: Loads the trained model and generates samples for a user-specified digit.

## Requirements
- Python 3.7+
- torch
- torchvision
- tqdm
- matplotlib (optional, for visualization)

Install dependencies:
```bash
pip install torch torchvision tqdm matplotlib
```

## Usage

### 1. Train the VAE
Run the training script to train the model and save weights:
```bash
python training.py
```

### 2. Generate Random Samples
Run the inference script to generate random digit images:
```bash
python inference.py
```
Output is saved as `generated_samples.png`.

### 3. Generate Specific Digit Samples
Run the specific generation script and enter a digit (0-9) when prompted:
```bash
python specific_generation.py
```
Output is saved as `generated_specific_<digit>.png`.

## Notes
- The VAE is trained for a small number of epochs by default. For better results, increase the number of epochs in `training.py`.
- The latent space is not labeled, so generating a specific digit uses the latent representation of a real sample from the dataset.

## License
This project is for educational purposes.
