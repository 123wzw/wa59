import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        x = x + self.pe[:x.size(0)]
        return self.dropout(x)


class ABPTransformer(nn.Module):
    def __init__(self, input_dim=1, d_model=128, nhead=8, num_layers=4, 
                 dim_feedforward=256, dropout=0.1, output_len=100):
        super().__init__()
        self.output_len = output_len
        self.d_model = d_model
        
        self.input_projection = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model, dropout=dropout)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.output_projection = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, output_len)
        )
    
    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(-1)
        
        x = self.input_projection(x) * math.sqrt(self.d_model)
        x = self.pos_encoder(x.transpose(0, 1)).transpose(0, 1)
        
        encoded = self.transformer_encoder(x)
        last_hidden = encoded[:, -1, :]
        
        output = self.output_projection(last_hidden)
        
        return output


class ABPLSTM(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=256, num_layers=3, dropout=0.2, output_len=100):
        super().__init__()
        self.output_len = output_len
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=False
        )
        
        self.output_net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 4, output_len)
        )
    
    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(-1)
        
        lstm_out, (h_n, c_n) = self.lstm(x)
        last_hidden = h_n[-1, :, :]
        
        output = self.output_net(last_hidden)
        
        return output


class ABPLSTMEncoderDecoder(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=256, num_layers=2, dropout=0.2, output_len=100):
        super().__init__()
        self.output_len = output_len
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        self.encoder = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.decoder = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.output_layer = nn.Linear(hidden_dim, 1)
    
    def forward(self, x, target_len=None):
        if target_len is None:
            target_len = self.output_len
        
        if x.dim() == 2:
            x = x.unsqueeze(-1)
        
        _, (h_n, c_n) = self.encoder(x)
        
        decoder_input = x[:, -1:, :]
        outputs = []
        
        for _ in range(target_len):
            decoder_out, (h_n, c_n) = self.decoder(decoder_input, (h_n, c_n))
            pred = self.output_layer(decoder_out)
            outputs.append(pred.squeeze(1))
            decoder_input = pred
        
        return torch.stack(outputs, dim=1).squeeze(-1)


class CardiovascularParamInference(nn.Module):
    """
    逆向推断模型：从ABP波形估计心血管参数
    输出：心率(HR)、每搏输出量(SV)、外周阻力(SVR)
    """
    def __init__(self, input_dim=1, hidden_dim=256, num_layers=3, dropout=0.2, n_params=3):
        super().__init__()
        self.n_params = n_params
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        self.conv1d = nn.Sequential(
            nn.Conv1d(input_dim, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, hidden_dim, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU()
        )
        
        self.bilstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim // 2,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )
        
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, n_params)
        )
    
    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(-1)
        
        x = x.transpose(1, 2)
        conv_out = self.conv1d(x)
        conv_out = conv_out.transpose(1, 2)
        
        lstm_out, _ = self.bilstm(conv_out)
        
        attn_weights = self.attention(lstm_out)
        attn_weights = torch.softmax(attn_weights, dim=1)
        context = torch.sum(lstm_out * attn_weights, dim=1)
        
        params = self.regressor(context)
        
        return params


class TransformerParamInference(nn.Module):
    """
    基于Transformer的逆向推断模型
    """
    def __init__(self, input_dim=1, d_model=128, nhead=8, num_layers=4, 
                 dim_feedforward=256, dropout=0.1, n_params=3):
        super().__init__()
        self.n_params = n_params
        self.d_model = d_model
        
        self.input_projection = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model, dropout=dropout)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.pooling = nn.AdaptiveAvgPool1d(1)
        
        self.regressor = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, n_params)
        )
    
    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(-1)
        
        x = self.input_projection(x) * math.sqrt(self.d_model)
        x = self.pos_encoder(x.transpose(0, 1)).transpose(0, 1)
        
        encoded = self.transformer_encoder(x)
        pooled = self.pooling(encoded.transpose(1, 2)).squeeze(-1)
        
        params = self.regressor(pooled)
        
        return params


def enable_mc_dropout(model):
    """
    启用模型中的 MC Dropout（推理时也保持 Dropout 开启）
    """
    for module in model.modules():
        if module.__class__.__name__.startswith('Dropout'):
            module.train()


def mc_predict(model, input_tensor, n_samples=20):
    """
    使用 Monte Carlo Dropout 进行多次前向传播，获得预测分布
    
    返回:
        predictions: (n_samples, ...) 形状的张量
    """
    was_training = model.training
    model.eval()
    enable_mc_dropout(model)
    
    predictions = []
    with torch.no_grad():
        for _ in range(n_samples):
            pred = model(input_tensor)
            predictions.append(pred)
    
    if not was_training:
        model.eval()
    
    return torch.stack(predictions, dim=0)


def compute_uncertainty(predictions, axis=0):
    """
    从多次预测中计算不确定性统计量
    
    返回:
        mean: 预测均值
        std: 预测标准差（不确定性）
        variance: 预测方差
    """
    mean = torch.mean(predictions, dim=axis)
    variance = torch.var(predictions, dim=axis)
    std = torch.sqrt(variance + 1e-8)
    return mean, std, variance


def create_model(model_type='lstm_encoder_decoder', **kwargs):
    if model_type == 'transformer':
        return ABPTransformer(**kwargs)
    elif model_type == 'lstm_simple':
        return ABPLSTM(**kwargs)
    elif model_type == 'lstm_encoder_decoder':
        return ABPLSTMEncoderDecoder(**kwargs)
    elif model_type == 'param_inference':
        return CardiovascularParamInference(**kwargs)
    elif model_type == 'transformer_param_inference':
        return TransformerParamInference(**kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
