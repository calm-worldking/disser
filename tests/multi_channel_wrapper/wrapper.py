class MixConfigs:
    enc_in = 8
    c_out = 7
    seq_len = lookback
    pred_len = lookforward

    e_layers = 2
    n_heads = 8
    d_model = 64
    d_ff = 256
    dropout = 0.3
    fc_dropout = 0.3
    head_dropout = 0.1
    individual = 0

    patch_len = 32
    stride = 16
    padding_patch = "end"

    revin = 1
    affine = 0
    subtract_last = 0

    decomposition = 1
    kernel_size = 25

class MultiChannelWrapper(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.input_mixer = nn.Linear(configs.enc_in, configs.enc_in)

        self.patch_tst = PatchTST(configs)

        self.output_projector = nn.Sequential(
            nn.Linear(configs.enc_in + 1, 64), 
            nn.ReLU(),
            nn.Linear(64, configs.c_out)
        )

    def forward(self, x, ip_target):
        x = self.input_mixer(x)

        x_out = self.patch_tst(x)

        combined = torch.cat([x_out, ip_target], dim=2)

        out = self.output_projector(combined)

        return out