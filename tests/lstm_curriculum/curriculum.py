model = LSTMController(lookforward = lookforward)
optimizer = optim.Adam(model.parameters(), lr = 1e-3, weight_decay=1e-4)
#loss_fn = nn.MSELoss()
loss_fn = nn.SmoothL1Loss()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
X_train_past, X_train_fut, y_train = X_train_past.to(device), X_train_fut.to(device), y_train.to(device)
X_val_past, X_val_fut, y_val = X_val_past.to(device), X_val_fut.to(device), y_val.to(device)
loader = data.DataLoader(data.TensorDataset(X_train_past, X_train_fut, y_train), shuffle=True, batch_size=16)
scheduler = ReduceLROnPlateau(
    optimizer, mode='min', factor=0.1, patience=10,
    min_lr=1e-6, threshold=1e-5
)

best_loss = float('inf')
n_epochs = 2500
trigger_times = 0

for epoch in range(n_epochs):
    model.train()
    for X_batch_past, X_batch_fut, y_batch in loader:
        optimizer.zero_grad()

        y_pred = model(X_batch_past,X_batch_fut)

        if epoch > 50:
            y_pred_for_next_step = y_pred.detach()
            ip_true = X_batch_past[:, -1:, 0:1]

            pred_with_ip = torch.cat([ip_true, y_pred_for_next_step[:, :1, :]], dim=2)

            new_input = torch.cat([X_batch_past[:, 1:, :], pred_with_ip], dim=1)

            y_pred = model(new_input, X_batch_fut)

        main_loss = torch.sqrt(loss_fn(y_pred, y_batch))

        margin = 0.05

        lower_bound = y_batch - margin
        upper_bound = y_batch + margin

        too_high = torch.relu(y_pred - upper_bound)
        too_low = torch.relu(lower_bound - y_pred)

        constraint_penalty = torch.mean(too_high**2 + too_low**2)

        total_loss = main_loss + 10 * constraint_penalty

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        #total_loss += loss.item()

    model.eval()
    with torch.no_grad():
        val_pred = model(X_val_past, X_val_fut)
        val_rmse = torch.sqrt(loss_fn(val_pred, y_val))

    print(f"Epoch {epoch+1}, Val RMSE: {val_rmse:.6f}")

    if val_rmse < best_loss:
        best_loss = val_rmse
        trigger_times = 0
        torch.save(model.state_dict(), path + 'models/lstm_curriculum.pth')
    else:
        trigger_times += 1
        if trigger_times >= 200:
            print("Early stopping!")
            break