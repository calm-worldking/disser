import torch
import torch.nn as nn

class LSTMController(nn.Module):
    def __init__(self, input_size=8, hidden_size=64, num_layers=2, lookforward=50, target_size=7):
        super().__init__()
        self.lookforward = lookforward
        self.target_size = target_size

        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.3)

        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2 + lookforward, 512),
            nn.ReLU(),
            nn.Linear(512, lookforward * target_size)
        )

    def forward(self, x_past, ip_target):
        out, _ = self.lstm(x_past)

        past_context = torch.cat([out[:, -1, :], out.mean(dim=1)], dim=1)

        ip_flat = ip_target.view(ip_target.size(0), -1)

        combined = torch.cat([past_context, ip_flat], dim=1)

        preds = self.fc(combined)

        return preds.view(-1, self.lookforward, self.target_size)