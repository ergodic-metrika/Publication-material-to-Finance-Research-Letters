# -*- coding: utf-8 -*-
"""
Fully End-to-End Portfolio Optimization (AE + VAE)
- Joint stock selection + weighting
- TE-aware loss, no separate SLSQP
- Deterministic & reproducible
- Now includes Average Reconstruction Error in final summary
"""
import os
import random
import time
import traceback
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers
from sklearn.preprocessing import StandardScaler

# ====================== DETERMINISTIC SETUP ======================
os.environ['TF_DETERMINISTIC_OPS'] = '1'
os.environ['TF_CUDNN_DETERMINISTIC'] = '1'
os.environ['PYTHONHASHSEED'] = '101010'
random.seed(101010)
np.random.seed(101010)
tf.config.experimental.enable_op_determinism()
tf.random.set_seed(101010)
try:
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(1)
except Exception:
    pass
print("Deterministic mode enabled")

# ====================== DATA LOADING ======================
def load_and_preprocess_data(file_path):
    df = pd.read_excel(file_path)
    df['Date'] = pd.to_datetime(df['Date'])
    df.set_index('Date', inplace=True)
    df.replace(0, np.nan, inplace=True)
    df.ffill(inplace=True)
    df.fillna(0, inplace=True)
    index_returns = df['0050'].copy()
    stock_returns = df.drop(columns=['0050'])
    scaler = StandardScaler()
    stock_returns_norm = scaler.fit_transform(stock_returns).astype(np.float32)
    return (
        index_returns,
        stock_returns,
        stock_returns_norm,
        stock_returns.columns.tolist()
    )

# ====================== MODELS ======================
class FullyEndToEndAE(tf.keras.Model):
    def __init__(self, input_dim, latent_dim=10, k=10):
        super().__init__()
        self.k = k
        self.input_dim = input_dim
        init = tf.keras.initializers.GlorotUniform(seed=101010)
        self.encoder = tf.keras.Sequential([
            layers.Dense(32, activation='relu', kernel_initializer=init),
            layers.Dense(latent_dim, activation='relu', kernel_initializer=init)
        ])
        self.decoder = tf.keras.Sequential([
            layers.Dense(32, activation='relu', kernel_initializer=init),
            layers.Dense(input_dim, kernel_initializer=init)
        ])
        self.selection_layer = layers.Dense(input_dim, activation='sigmoid', kernel_initializer=init)
        self.weight_layer = layers.Dense(input_dim, activation='softmax', kernel_initializer=init)

    def call(self, inputs, training=False):
        z = self.encoder(inputs)
        recon = self.decoder(z)
        sel = self.selection_layer(z)
        w = self.weight_layer(z)
        return recon, sel, w

    def compute_loss(self, x, idx_ret, te_weight):
        recon, sel, w = self(x, training=True)
        recon_loss = tf.reduce_mean(tf.reduce_sum(tf.square(x - recon), axis=1))
        port_ret = tf.reduce_sum(x * w, axis=1, keepdims=True)
        active = port_ret - idx_ret
        te = tf.sqrt(tf.reduce_mean(tf.square(active)))
        er = -tf.reduce_mean(active)
        sparsity_target = self.k / self.input_dim
        sparsity_loss = tf.abs(tf.reduce_mean(sel) - sparsity_target)
        total = recon_loss + te_weight * te + (1 - te_weight) * er + 10.0 * sparsity_loss
        return total, recon_loss, te


class FullyEndToEndVAE(tf.keras.Model):
    def __init__(self, input_dim, latent_dim=10, k=10):
        super().__init__()
        self.latent_dim = latent_dim
        self.k = k
        self.input_dim = input_dim
        init = tf.keras.initializers.GlorotUniform(seed=101010)
        self.encoder = tf.keras.Sequential([
            layers.Dense(32, activation='relu', kernel_initializer=init),
            layers.Dense(latent_dim * 2, kernel_initializer=init)
        ])
        self.decoder = tf.keras.Sequential([
            layers.Dense(32, activation='relu', kernel_initializer=init),
            layers.Dense(input_dim, kernel_initializer=init)
        ])
        self.selection_layer = layers.Dense(input_dim, activation='sigmoid', kernel_initializer=init)
        self.weight_layer = layers.Dense(input_dim, activation='softmax', kernel_initializer=init)

    def call(self, inputs, training=False):
        mean_logvar = self.encoder(inputs)
        mean, logvar = tf.split(mean_logvar, 2, axis=1)
        if training:
            z = mean + tf.exp(0.5 * logvar) * tf.random.normal(tf.shape(mean), seed=101010)
        else:
            z = mean
        recon = self.decoder(z)
        sel = self.selection_layer(z)
        w = self.weight_layer(z)
        return recon, sel, w, mean, logvar

    def compute_loss(self, x, idx_ret, te_weight):
        recon, sel, w, mean, logvar = self(x, training=True)
        recon_loss = tf.reduce_mean(tf.reduce_sum(tf.square(x - recon), axis=1))
        kl = -0.5 * tf.reduce_mean(tf.reduce_sum(1 + logvar - tf.square(mean) - tf.exp(logvar), axis=1))
        port_ret = tf.reduce_sum(x * w, axis=1, keepdims=True)
        active = port_ret - idx_ret
        te = tf.sqrt(tf.reduce_mean(tf.square(active)))
        er = -tf.reduce_mean(active)
        sparsity_target = self.k / self.input_dim
        sparsity_loss = tf.abs(tf.reduce_mean(sel) - sparsity_target)
        total = recon_loss + kl + te_weight * te + (1 - te_weight) * er + 10.0 * sparsity_loss
        return total, recon_loss, kl, te


# ====================== TRAINING & INFERENCE ======================
def train_and_get_portfolios(norm_data, idx_ret_train, stock_names, k, te_weight):
    input_dim = norm_data.shape[1]
    ae = FullyEndToEndAE(input_dim, k=k)
    vae = FullyEndToEndVAE(input_dim, k=k)
    dataset = tf.data.Dataset.from_tensor_slices((
        norm_data.astype(np.float32),
        idx_ret_train.astype(np.float32).reshape(-1, 1)
    )).batch(64).cache()

    # ---- AE Training ----
    ae_start = time.time()
    opt_ae = tf.keras.optimizers.Adam(0.001)
    ae_recon_losses = []
    @tf.function
    def step_ae(x, y):
        with tf.GradientTape() as tape:
            loss, recon_loss, _ = ae.compute_loss(x, y, te_weight)
        grads = tape.gradient(loss, ae.trainable_variables)
        opt_ae.apply_gradients(zip(grads, ae.trainable_variables))
        return recon_loss
    for epoch in range(1000):
        epoch_recon = []
        for x_batch, y_batch in dataset:
            recon = step_ae(x_batch, y_batch)
            epoch_recon.append(recon)
        avg_recon = tf.reduce_mean(tf.stack(epoch_recon)).numpy()
        ae_recon_losses.append(avg_recon)
        if (epoch + 1) % 200 == 0:
            print(f"AE epoch {epoch+1} - Recon: {avg_recon:.6f}")
    ae_train_time = time.time() - ae_start

    # ---- VAE Training ----
    vae_start = time.time()
    opt_vae = tf.keras.optimizers.Adam(0.001)
    vae_recon_losses = []
    @tf.function
    def step_vae(x, y):
        with tf.GradientTape() as tape:
            loss, recon_loss, _, _ = vae.compute_loss(x, y, te_weight)
        grads = tape.gradient(loss, vae.trainable_variables)
        opt_vae.apply_gradients(zip(grads, vae.trainable_variables))
        return recon_loss
    for epoch in range(1000):
        epoch_recon = []
        for x_batch, y_batch in dataset:
            recon = step_vae(x_batch, y_batch)
            epoch_recon.append(recon)
        avg_recon = tf.reduce_mean(tf.stack(epoch_recon)).numpy()
        vae_recon_losses.append(avg_recon)
        if (epoch + 1) % 200 == 0:
            print(f"VAE epoch {epoch+1} - Recon: {avg_recon:.6f}")
    vae_train_time = time.time() - vae_start

    # Final reconstruction error
    ae_final_recon = np.mean(ae_recon_losses[-100:]) if len(ae_recon_losses) >= 100 else ae_recon_losses[-1]
    vae_final_recon = np.mean(vae_recon_losses[-100:]) if len(vae_recon_losses) >= 100 else vae_recon_losses[-1]

    # ---- Inference ----
    inf_start = time.time()
    x_all = tf.constant(norm_data, dtype=tf.float32)
    # AE
    _, sel_ae, w_ae = ae(x_all, training=False)
    sel_ae = tf.reduce_mean(sel_ae, axis=0).numpy()
    w_ae = tf.reduce_mean(w_ae, axis=0).numpy()
    topk = np.argsort(sel_ae)[-k:][::-1]
    ae_stk = [stock_names[i] for i in topk]
    ae_w = w_ae[topk]
    ae_w = ae_w / ae_w.sum()
    ae_inf_time = time.time() - inf_start

    # VAE
    inf_start = time.time()
    _, sel_vae, w_vae, _, _ = vae(x_all, training=False)
    sel_vae = tf.reduce_mean(sel_vae, axis=0).numpy()
    w_vae = tf.reduce_mean(w_vae, axis=0).numpy()
    topk = np.argsort(sel_vae)[-k:][::-1]
    vae_stk = [stock_names[i] for i in topk]
    vae_w = w_vae[topk]
    vae_w = vae_w / vae_w.sum()
    vae_inf_time = time.time() - inf_start

    # Print timing per window
    print(f"Training Time (Seconds) {ae_train_time:.2f} {vae_train_time:.2f}")
    print(f"Inference Time (Seconds) {ae_inf_time:.2f} {vae_inf_time:.2f}")

    return (ae_stk, ae_w, vae_stk, vae_w, ae_final_recon, vae_final_recon,
            ae_train_time, vae_train_time, ae_inf_time, vae_inf_time)


# ====================== EVALUATION ======================
def evaluate_portfolio(idx_ret, stk_ret, sel_stk, w, t_start, t_end):
    sel_stk = [s for s in sel_stk if s in stk_ret.columns]
    if not sel_stk:
        return [np.nan]*8 + [w]
    idx = idx_ret.loc[t_start:t_end]
    stk = stk_ret.loc[t_start:t_end, sel_stk]
    port_ret = (stk.values * w).sum(axis=1)
    port_ret = np.nan_to_num(port_ret)
    active = port_ret - idx.values
    te = np.sqrt(np.mean(active**2))
    er = np.mean(active)
    ir = er / te if te > 0 else np.nan
    downside = np.sqrt(np.mean(np.minimum(active, 0)**2)) or 1e-8
    sortino = er / downside
    var95 = -np.percentile(active, 5)
    var99 = -np.percentile(active, 1)
    cvar95 = -np.mean(active[active <= -var95]) if np.any(active <= -var95) else np.nan
    cvar99 = -np.mean(active[active <= -var99]) if np.any(active <= -var99) else np.nan
    return te, er, ir, sortino, var95, var99, cvar95, cvar99, w


# ====================== PRINT SELECTED STOCKS & WEIGHTS ======================
def print_selected_stocks_and_weights(window_id, ae_stk, ae_w, vae_stk, vae_w):
    print(f"\n{'='*60}")
    print(f"WINDOW {window_id} – SELECTED STOCKS & WEIGHTS")
    print(f"{'='*60}")

    print("\nAE Selected Stocks:")
    for s, w in zip(ae_stk, ae_w):
        print(f"  {s}: {w:.6f}")

    print("\nVAE Selected Stocks:")
    for s, w in zip(vae_stk, vae_w):
        print(f"  {s}: {w:.6f}")


# ====================== PLOTTING — STYLE FROM YOUR EXAMPLE ======================
def plot_pie(ae_stk, ae_w, vae_stk, vae_w, window):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
    ax1.pie(ae_w, labels=ae_stk, autopct='%1.1f%%', startangle=90)
    ax1.set_title('AE Portfolio Weights')
    ax2.pie(vae_w, labels=vae_stk, autopct='%1.1f%%', startangle=90)
    ax2.set_title('VAE Portfolio Weights')
    plt.tight_layout()
    plt.show()


def plot_cumulative(plot_data):
    n = len(plot_data)
    if n == 0:
        return
    fig, axes = plt.subplots(1, n, figsize=(15, 6))
    if n == 1:
        axes = [axes]
    for i, (idx, stk, ae_s, ae_w, vae_s, vae_w, wid) in enumerate(plot_data):
        ax = axes[i]
        ax.plot(idx.index, idx.cumsum(),
                label='0050 TW', color='lightcoral', linewidth=2)
        ae_ret = stk[ae_s].dot(ae_w)
        ax.plot(idx.index, ae_ret.cumsum(),
                label='AE Portfolio', color='goldenrod', linewidth=2)
        vae_ret = stk[vae_s].dot(vae_w)
        ax.plot(idx.index, vae_ret.cumsum(),
                label='VAE Portfolio', color='tan', linewidth=2)
        ax.set_title(f'Cumulative Returns - Window {wid}', fontsize=12, fontweight='bold')
        ax.set_xlabel('Date', fontsize=10)
        ax.set_ylabel('Cumulative Return', fontsize=10)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis='x', rotation=45)
    plt.tight_layout()
    plt.show()


# ====================== MAIN ======================
def main(
    file_path=r'F:\TW_0050 Research\Taiwan 50 Return.xlsx',
    train_days=2324,
    test_days=91,
    test_start='2024-08-01',
    test_end='2025-08-01',
    k=8,
    te_weight=0.95
):
    idx_ret, stk_ret, stk_norm, stk_names = load_and_preprocess_data(file_path)
    test_start = pd.to_datetime(test_start)
    test_end = pd.to_datetime(test_end)

    # --- Window generation ---
    windows = []
    cur = test_start
    while cur < test_end:
        t_end_win = min(cur + pd.Timedelta(days=test_days-1), test_end, stk_ret.index.max())
        t_start_win = cur
        train_end = cur - pd.Timedelta(days=1)
        train_start = train_end - pd.Timedelta(days=train_days-1)
        if train_start < stk_ret.index.min():
            train_start = stk_ret.index.min()
        if (t_end_win - t_start_win).days + 1 >= 30:
            windows.append((train_start, train_end, t_start_win, t_end_win))
        cur += pd.Timedelta(days=test_days)
    print(f"Generated {len(windows)} windows")

    results_ae, results_vae = [], []
    plot_data = []

    # Total timing
    total_ae_train = total_vae_train = 0.0
    total_ae_inf = total_vae_inf = 0.0

    for wid, (tr_s, tr_e, te_s, te_e) in enumerate(windows, 1):
        print(f"\n=== Window {wid} | Train {tr_s.date()} to {tr_e.date()} | Test {te_s.date()} to {te_e.date()} ===")
        try:
            mask_train = (stk_ret.index >= tr_s) & (stk_ret.index <= tr_e)
            X_train = stk_norm[mask_train]
            y_train = idx_ret.loc[tr_s:tr_e].values

            # Train + get recon error + timing
            (ae_stk, ae_w, vae_stk, vae_w, ae_recon, vae_recon,
             ae_train_time, vae_train_time, ae_inf_time, vae_inf_time) = train_and_get_portfolios(
                X_train, y_train, stk_names, k, te_weight
            )

            # Accumulate timing
            total_ae_train += ae_train_time
            total_vae_train += vae_train_time
            total_ae_inf += ae_inf_time
            total_vae_inf += vae_inf_time

            # Print selected stocks and weights
            print_selected_stocks_and_weights(wid, ae_stk, ae_w, vae_stk, vae_w)

            ae_metrics = evaluate_portfolio(idx_ret, stk_ret, ae_stk, ae_w, te_s, te_e)
            vae_metrics = evaluate_portfolio(idx_ret, stk_ret, vae_stk, vae_w, te_s, te_e)

            # Store with recon error
            te, er, ir, sortino, v95, v99, cv95, cv99, _ = ae_metrics
            results_ae.append({
                'window': wid, 'te': te, 'er': er, 'ir': ir, 'sortino': sortino,
                'var95': v95, 'var99': v99, 'cvar95': cv95, 'cvar99': cv99,
                'recon_err': ae_recon
            })
            te, er, ir, sortino, v95, v99, cv95, cv99, _ = vae_metrics
            results_vae.append({
                'window': wid, 'te': te, 'er': er, 'ir': ir, 'sortino': sortino,
                'var95': v95, 'var99': v99, 'cvar95': cv95, 'cvar99': cv99,
                'recon_err': vae_recon
            })

            plot_pie(ae_stk, ae_w, vae_stk, vae_w, wid)
            plot_data.append((idx_ret.loc[te_s:te_e], stk_ret.loc[te_s:te_e],
                              ae_stk, ae_w, vae_stk, vae_w, wid))

            print(f"AE -> TE:{ae_metrics[0]:.6f} IR:{ae_metrics[2]:.4f} Recon:{ae_recon:.6f}")
            print(f"VAE -> TE:{vae_metrics[0]:.6f} IR:{vae_metrics[2]:.4f} Recon:{vae_recon:.6f}")

        except Exception as e:
            print(f"Window {wid} failed: {e}")
            traceback.print_exc()

    if plot_data:
        plot_cumulative(plot_data)

    # Final Summary with Reconstruction Error
    if results_ae and results_vae:
        df_ae = pd.DataFrame(results_ae).mean(numeric_only=True)
        df_vae = pd.DataFrame(results_vae).mean(numeric_only=True)
        print(f"\n{'='*80}")
        print("SUMMARY RESULTS ACROSS ALL WINDOWS")
        print(f"{'='*80}")

        print(f"Total AE Training Time (Seconds): {total_ae_train:.2f}")
        print(f"Total VAE Training Time (Seconds): {total_vae_train:.2f}")
        print(f"Total AE Inference Time (Seconds): {total_ae_inf:.2f}")
        print(f"Total VAE Inference Time (Seconds): {total_vae_inf:.2f}\n")

        print("\nAE Portfolio Average Performance:")
        print(f"Average TE: {df_ae['te']:.6f}")
        print(f"Average Excess Return: {df_ae['er']:.6f}")
        print(f"Average IR: {df_ae['ir']:.6f}")
        print(f"Average Sortino: {df_ae['sortino']:.6f}")
        print(f"Average VaR 95%: {df_ae['var95']:.6f}")
        print(f"Average VaR 99%: {df_ae['var99']:.6f}")
        print(f"Average CVaR 95%: {df_ae['cvar95']:.6f}")
        print(f"Average CVaR 99%: {df_ae['cvar99']:.6f}")
        print(f"Average Reconstruction Error: {df_ae['recon_err']:.6f}")
        print("\nVAE Portfolio Average Performance:")
        print(f"Average TE: {df_vae['te']:.6f}")
        print(f"Average Excess Return: {df_vae['er']:.6f}")
        print(f"Average IR: {df_vae['ir']:.6f}")
        print(f"Average Sortino: {df_vae['sortino']:.6f}")
        print(f"Average VaR 95%: {df_vae['var95']:.6f}")
        print(f"Average VaR 99%: {df_vae['var99']:.6f}")
        print(f"Average CVaR 95%: {df_vae['cvar95']:.6f}")
        print(f"Average CVaR 99%: {df_vae['cvar99']:.6f}")
        print(f"Average Reconstruction Error: {df_vae['recon_err']:.6f}")
        print(f"\n{'='*80}")
        print(f"COMPLETED PROCESSING {len(windows)} WINDOW(S) SUCCESSFULLY")
        print(f"{'='*80}")


if __name__ == "__main__":
    main()