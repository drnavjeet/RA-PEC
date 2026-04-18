import numpy as np

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
except Exception as e:
    raise ImportError("Torch is required for the FT-style specialist.") from e

class TabDataset(Dataset):
    def __init__(self, x, y=None):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = None if y is None else torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        if self.y is None:
            return self.x[idx]
        return self.x[idx], self.y[idx]

class FTTransformerBinary(nn.Module):
    def __init__(self, n_features: int, d_token: int = 16, n_heads: int = 2, n_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.feature_weight = nn.Parameter(torch.randn(n_features, d_token) * 0.05)
        self.feature_bias = nn.Parameter(torch.zeros(n_features, d_token))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_token))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_token,
            nhead=n_heads,
            dim_feedforward=d_token * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_token)
        self.head = nn.Sequential(
            nn.Linear(d_token, d_token),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_token, 1),
        )

    def forward(self, x):
        tokens = x.unsqueeze(-1) * self.feature_weight.unsqueeze(0) + self.feature_bias.unsqueeze(0)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)
        hidden = self.encoder(tokens)
        cls_out = self.norm(hidden[:, 0])
        logits = self.head(cls_out).squeeze(-1)
        return logits

def predict_prob(model, loader, device):
    model.eval()
    probs = []
    with torch.no_grad():
        for batch in loader:
            xb = batch[0] if isinstance(batch, (tuple, list)) else batch
            xb = xb.to(device)
            logits = model(xb)
            probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs)

def train_specialist(X_train, y_train, X_val, y_val, config, scale_pos_weight: float, seed: int = 42):
    from sklearn.preprocessing import StandardScaler

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    train_ds = TabDataset(X_train_scaled, y_train)
    val_ds = TabDataset(X_val_scaled, y_val)

    class_counts = np.array([(y_train == 0).sum(), (y_train == 1).sum()], dtype=np.float32)
    sample_weights = (1.0 / class_counts)[y_train]
    sampler = WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )

    batch_size = int(config.get("batch_size", 256))
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler)
    val_loader = DataLoader(val_ds, batch_size=1024, shuffle=False)

    model = FTTransformerBinary(
        n_features=X_train.shape[1],
        d_token=int(config.get("d_token", 16)),
        n_heads=int(config.get("n_heads", 2)),
        n_layers=int(config.get("n_layers", 2)),
        dropout=float(config.get("dropout", 0.1)),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config.get("lr", 1e-3)),
        weight_decay=float(config.get("weight_decay", 1e-4)),
    )
    criterion = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([scale_pos_weight], dtype=torch.float32, device=device)
    )

    best_state = None
    best_ap = -1.0
    epochs = int(config.get("epochs", 10))

    from sklearn.metrics import average_precision_score

    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

        val_prob = predict_prob(model, val_loader, device)
        ap = float(average_precision_score(y_val, val_prob))
        if ap > best_ap:
            best_ap = ap
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, scaler, device
