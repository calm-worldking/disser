class Configs:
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

device = "cuda" if torch.cuda.is_available() else "cpu"
configs = Configs()
model = PatchTST(configs).to(device)
