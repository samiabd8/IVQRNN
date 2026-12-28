# SLFN  (Chen & White 1999)

class SLFN(nn.Module):
    def __init__(self, input_dim, sample_size,
                 m=M_SMOOTH, c_n=C_N_SLFN, C_SLFN_const=C_SLFN,
                 bn_mode=BN_MODE, alpha=ALPHA_SLFN, C_OUT=C_OUT_SLFN,
                 verbose=True):
        super().__init__()
        self.m = m
        self.c_weight = c_n / 2
        self.c_bias = c_n / 2
        d_star = input_dim + 1
        exponent = 1.0 / (2.0 * (1.0 + alpha / d_star))
        r_n = int((sample_size / np.log(sample_size)) ** exponent * C_SLFN_const)
        self.hidden_dim = max(r_n, 1)
        self.B_n = (float(np.log(self.hidden_dim)) * C_OUT
                    if bn_mode == "log" else C_OUT)
        if verbose:
            print(f"SLFN: hidden_dim={self.hidden_dim}, B_n={self.B_n:.4f}")
        self.fc1 = nn.Linear(input_dim, self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, 1, bias=False)
        self.activation = nn.SiLU() #nn.Sigmoid()         #See the IVQRNN paper for alternative activations that can be used.

    def get_constrained_params(self):
        wl = self.fc1.weight.abs().sum(dim=1) + 1e-8
        ba = self.fc1.bias.abs() + 1e-8
        sc = torch.min(torch.clamp(self.c_weight / wl, max=1.0),
                       torch.clamp(self.c_bias / ba, max=1.0))
        w1 = self.fc1.weight * sc.unsqueeze(1)
        b1 = self.fc1.bias * sc
        ol = self.fc2.weight.abs().sum() + 1e-8
        w2 = self.fc2.weight * torch.clamp(self.B_n / ol, max=1.0)
        return w1, b1, w2

    def forward(self, x):
        w1, b1, w2 = self.get_constrained_params()
        an = torch.norm(w1, p=2, dim=1).clamp(min=1.0)
        h = self.activation(F.linear(x, w1, b1)) * torch.pow(an, -self.m)
        return F.linear(h, w2)

    def predict(self, x):
        self.eval()
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(x, dtype=torch.float32).to(device)
        with torch.no_grad():
            out = self.forward(x)
        return out.squeeze(-1).cpu().numpy()
