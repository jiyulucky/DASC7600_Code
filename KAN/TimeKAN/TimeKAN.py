import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class FeatureAttention(nn.Module):
    def __init__(self, n_features, attention_hidden_dim):
        super().__init__()
        self.attention_net = nn.Sequential(
            nn.Linear(n_features, attention_hidden_dim),
            nn.Tanh(),
            nn.Linear(attention_hidden_dim, n_features)
        )

    def forward(self, x):
        mean_repr = torch.mean(x, dim=1)
        attention_scores = self.attention_net(mean_repr)
        attention_weights = F.softmax(attention_scores, dim=-1)
        weighted_x = x * attention_weights.unsqueeze(1)
        return weighted_x, attention_weights

class ChebyshevKANLayer(nn.Module):
    def __init__(self, input_dim, output_dim, order):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.order = order
        self.coeffs = nn.Parameter(torch.empty(output_dim, input_dim, order + 1))
        nn.init.xavier_uniform_(self.coeffs, gain=nn.init.calculate_gain('linear'))

    def chebyshev_basis(self, x):
        x_norm = torch.tanh(x) 
        basis = [torch.ones_like(x_norm)]
        if self.order > 0:
            basis.append(x_norm)
        for n in range(1, self.order):
            T_n_plus_1 = 2 * x_norm * basis[-1] - basis[-2]
            basis.append(T_n_plus_1)
        return torch.stack(basis, dim=-1)

    def forward(self, x):
        # x shape: (batch_size, sequence_len, input_dim)
        # basis_funcs shape: (batch_size, sequence_len, input_dim, order+1)
        basis_funcs = self.chebyshev_basis(x)
        # coeffs shape: (output_dim, input_dim, order+1)
        # y shape: (batch_size, sequence_len, output_dim)
        y = torch.einsum('bsik,oik->bso', basis_funcs, self.coeffs)
        return y

class FFTUpsample(nn.Module):
    def forward(self, x, target_len):
        x_fft = torch.fft.rfft(x, dim=1)
        padded_fft = torch.zeros(x.size(0), target_len // 2 + 1, x.size(2), device=x.device, dtype=torch.complex64)
        padded_fft[:, :x_fft.size(1), :] = x_fft
        y = torch.fft.irfft(padded_fft, n=target_len, dim=1)
        return y

class MKANBlock(nn.Module):
    def __init__(self, embed_dim, order=5, kernel_size=3):
        super().__init__()
        self.depthwise_conv = nn.Conv1d(embed_dim, embed_dim, kernel_size, padding='same', groups=embed_dim)
        self.kan = ChebyshevKANLayer(input_dim=embed_dim, output_dim=embed_dim, order=order)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, f_i):
        f_i_2 = self.kan(f_i)
        f_i_1 = self.depthwise_conv(f_i.permute(0, 2, 1)).permute(0, 2, 1)
        return self.norm(f_i_1 + f_i_2)

class TimeKANBlock(nn.Module):
    def __init__(self, embed_dim, num_freq_bands, orders):
        super().__init__()
        self.num_freq_bands = num_freq_bands
        self.m_kan_blocks = nn.ModuleList([MKANBlock(embed_dim, order=orders[i]) for i in range(num_freq_bands)])
        self.fft_upsample = FFTUpsample()

    def forward(self, multilevel_sequences):
        x_list = multilevel_sequences
        freq_components = []
        for i in range(self.num_freq_bands - 1, -1, -1):
            if i == self.num_freq_bands - 1: f_i = x_list[i]
            else: f_i = x_list[i] - self.fft_upsample(x_list[i+1], target_len=x_list[i].size(1))
            freq_components.insert(0, f_i)
        learned_freqs = [self.m_kan_blocks[i](freq_components[i]) for i in range(self.num_freq_bands)]
        mixed_sequences = [None] * self.num_freq_bands
        for i in range(self.num_freq_bands - 1, -1, -1):
            if i == self.num_freq_bands - 1: mixed_sequences[i] = learned_freqs[i]
            else: mixed_sequences[i] = self.fft_upsample(mixed_sequences[i+1], target_len=learned_freqs[i].size(1)) + learned_freqs[i]
        return mixed_sequences

class AttentiveResidualTimeKAN(nn.Module):
    def __init__(self, look_back, pred_len, n_features, embed_dim=64, num_blocks=2, num_freq_bands=3, orders=None):
        super().__init__()
        self.look_back = look_back
        self.pred_len = pred_len
        self.n_features = n_features
        self.num_freq_bands = num_freq_bands
        
        if orders is None: orders = [2, 3, 5]
        assert len(orders) == num_freq_bands, "Length of orders must match num_freq_bands"

        self.attention = FeatureAttention(n_features, embed_dim // 2)
        self.avg_pools = nn.ModuleList([nn.AvgPool1d(3, 2, 1) for _ in range(num_freq_bands - 1)])
        self.embed_layers = nn.ModuleList([nn.Linear(n_features, embed_dim) for _ in range(num_freq_bands)])
        self.blocks = nn.ModuleList([TimeKANBlock(embed_dim, num_freq_bands, orders) for _ in range(num_blocks)])
        self.head = nn.Linear(look_back * embed_dim, pred_len)
        self.dropout = nn.Dropout(0.4)

    def forward(self, x, baseline):
        x_attended, attention_weights = self.attention(x)
        
        multilevel_sequences = []
        current_x = x_attended
        for i in range(self.num_freq_bands):
            multilevel_sequences.append(self.embed_layers[i](current_x))
            if i < self.num_freq_bands - 1:
                current_x = self.avg_pools[i](current_x.permute(0, 2, 1)).permute(0, 2, 1)

        for block in self.blocks:
            multilevel_sequences = block(multilevel_sequences)
            
        x1_output = self.dropout(multilevel_sequences[0])
        x_flat = x1_output.reshape(x1_output.size(0), -1)
        
        residual_prediction = self.head(x_flat).unsqueeze(-1)

        final_prediction = baseline + residual_prediction
        
        return final_prediction, attention_weights
