import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os

from cardiovascular_model import CardiovascularForwardModel, normalize_parameters, denormalize_parameters
from abp_generator import normalize_waveform
from models import create_model


class ParamsDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def train_param_inference(model_type='param_inference', seq_len=400,
                          n_train=3000, n_val=300, batch_size=64, epochs=25, lr=1e-3,
                          save_path='models', device='cuda' if torch.cuda.is_available() else 'cpu'):
    
    os.makedirs(save_path, exist_ok=True)
    
    print(f"Using device: {device}")
    print(f"Generating parameter-labeled dataset...")
    
    forward_model = CardiovascularForwardModel(sample_rate=100)
    
    X_train_raw, y_train_raw = forward_model.generate_parameter_dataset(
        n_samples=n_train, seq_len=seq_len
    )
    X_val_raw, y_val_raw = forward_model.generate_parameter_dataset(
        n_samples=n_val, seq_len=seq_len
    )
    
    print("Normalizing waveforms and parameters...")
    
    X_train_norm = []
    for i in range(len(X_train_raw)):
        x_norm, _, _ = normalize_waveform(X_train_raw[i])
        X_train_norm.append(x_norm)
    
    X_val_norm = []
    for i in range(len(X_val_raw)):
        x_norm, _, _ = normalize_waveform(X_val_raw[i])
        X_val_norm.append(x_norm)
    
    y_train_norm = normalize_parameters(y_train_raw)
    y_val_norm = normalize_parameters(y_val_raw)
    
    X_train = np.array(X_train_norm)
    X_val = np.array(X_val_norm)
    
    train_dataset = ParamsDataset(X_train, y_train_norm)
    val_dataset = ParamsDataset(X_val, y_val_norm)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    print(f"Creating {model_type} model...")
    model_kwargs = {'n_params': 3}
    model = create_model(model_type=model_type, **model_kwargs).to(device)
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.5)
    
    best_val_loss = float('inf')
    model_path = os.path.join(save_path, f'abp_{model_type}_best.pth')
    
    print(f"Starting training for {epochs} epochs...")
    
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
                'epoch': epoch + 1,
                'val_loss': val_loss,
                'model_kwargs': model_kwargs
            }, model_path)
            print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f} (Best)")
        else:
            print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")
    
    print(f"\nTraining complete. Best model saved to {model_path}")
    print(f"Best validation loss: {best_val_loss:.6f}")
    
    print("\nEvaluating on validation set (denormalized)...")
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=False)['model_state_dict'])
    model.eval()
    
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for batch_X, batch_y in val_loader:
            batch_X = batch_X.to(device)
            output = model(batch_X)
            all_preds.append(output.cpu().numpy())
            all_targets.append(batch_y.numpy())
    
    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    
    preds_denorm = denormalize_parameters(all_preds)
    targets_denorm = denormalize_parameters(all_targets)
    
    param_names = ['Heart Rate (bpm)', 'Stroke Volume (mL)', 'SVR (dyn·s·cm^-5)']
    for i, name in enumerate(param_names):
        mae = np.mean(np.abs(preds_denorm[:, i] - targets_denorm[:, i]))
        rmse = np.sqrt(np.mean((preds_denorm[:, i] - targets_denorm[:, i]) ** 2))
        mape = np.mean(np.abs((preds_denorm[:, i] - targets_denorm[:, i]) / targets_denorm[:, i])) * 100
        print(f"  {name}: MAE={mae:.2f}, RMSE={rmse:.2f}, MAPE={mape:.1f}%")
    
    return model_path


if __name__ == '__main__':
    train_param_inference(
        model_type='param_inference',
        seq_len=400,
        n_train=2000,
        n_val=200,
        batch_size=64,
        epochs=20,
        lr=1e-3
    )
