#!/usr/bin/env python
"""
Quick training script to generate a pre-trained model for testing.
Trains for fewer epochs with a smaller dataset.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os

from abp_generator import ABPWaveformGenerator, normalize_waveform
from models import create_model


class ABPDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def quick_train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    save_path = 'models'
    os.makedirs(save_path, exist_ok=True)
    
    seq_len = 400
    target_len = 100
    model_type = 'lstm_encoder_decoder'
    
    print("Generating quick training dataset...")
    generator = ABPWaveformGenerator(sample_rate=100)
    
    X_train_raw, y_train_raw = generator.generate_dataset(
        n_samples=800, seq_len=seq_len, target_len=target_len
    )
    X_val_raw, y_val_raw = generator.generate_dataset(
        n_samples=100, seq_len=seq_len, target_len=target_len
    )
    
    print("Normalizing data...")
    X_train_norm = []
    y_train_norm = []
    
    for i in range(len(X_train_raw)):
        x_norm, mean, std = normalize_waveform(X_train_raw[i])
        y_norm = (y_train_raw[i] - mean) / std
        X_train_norm.append(x_norm)
        y_train_norm.append(y_norm)
    
    X_val_norm = []
    y_val_norm = []
    
    for i in range(len(X_val_raw)):
        x_norm, mean, std = normalize_waveform(X_val_raw[i])
        y_norm = (y_val_raw[i] - mean) / std
        X_val_norm.append(x_norm)
        y_val_norm.append(y_norm)
    
    X_train = np.array(X_train_norm)
    y_train = np.array(y_train_norm)
    X_val = np.array(X_val_norm)
    y_val = np.array(y_val_norm)
    
    train_dataset = ABPDataset(X_train, y_train)
    val_dataset = ABPDataset(X_val, y_val)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    print(f"Creating {model_type} model...")
    model_kwargs = {'output_len': target_len}
    model = create_model(model_type=model_type, **model_kwargs).to(device)
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=3, factor=0.5)
    
    best_val_loss = float('inf')
    epochs = 15
    model_path = os.path.join(save_path, f'abp_{model_type}_best.pth')
    
    print(f"Quick training for {epochs} epochs...")
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        
        for batch_X, batch_y in train_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)
            
            optimizer.zero_grad()
            output = model(batch_X)
            loss = criterion(output, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item() * batch_X.size(0)
        
        train_loss /= len(train_dataset)
        
        model.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X = batch_X.to(device)
                batch_y = batch_y.to(device)
                
                output = model(batch_X)
                loss = criterion(output, batch_y)
                val_loss += loss.item() * batch_X.size(0)
        
        val_loss /= len(val_dataset)
        scheduler.step(val_loss)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'model_state_dict': model.state_dict(),
                'model_type': model_type,
                'seq_len': seq_len,
                'target_len': target_len,
                'epoch': epoch + 1,
                'val_loss': val_loss,
                'model_kwargs': model_kwargs
            }, model_path)
            print(f"  Epoch {epoch+1:2d}/{epochs} - Train: {train_loss:.4f}, Val: {val_loss:.4f} *")
        else:
            print(f"  Epoch {epoch+1:2d}/{epochs} - Train: {train_loss:.4f}, Val: {val_loss:.4f}")
    
    print(f"\nQuick training complete!")
    print(f"Model saved to: {model_path}")
    print(f"Best validation loss: {best_val_loss:.4f}")
    return model_path


if __name__ == '__main__':
    quick_train()
