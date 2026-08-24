
#Advanced Patch Embedding Transformer with Quantum-Classical Attention

import torch
import numpy as np
from torch import nn
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer, QuantumAttention
from layers.Embed import PatchEmbedding

class Transpose(nn.Module):
    def __init__(self, *dims, contiguous=False): 
        super().__init__()
        self.dims, self.contiguous = dims, contiguous
    def forward(self, x):
        if self.contiguous:
            return x.transpose(*self.dims).contiguous()
        else:
            return x.transpose(*self.dims)

class FlattenHead(nn.Module):
    def __init__(self, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.n_vars = n_vars
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):  # x: [bs x nvars x d_model x patch_num]
        x = self.flatten(x)
        x = self.linear(x)
        x = self.dropout(x)
        return x

def compute_patch_len(seq_len, num_patches=None, method="evaluate", d_model=None):
    """
    Patch-length selection. NOTE (reviewer-requested ablation): to run a
    fixed-patch-length baseline for comparison, just call this with a fixed
    integer via `configs.patch_len_override` (see Model.__init__ below) instead
    of changing this function -- that keeps the "optimized vs fixed patch
    length" ablation isolated from everything else.
    """
    if method == "evaluate":
        if num_patches is None:
            num_patches = 6
        patch_len = seq_len // num_patches
        print('Patch length:')
        print(patch_len)
        return max(1, patch_len)
    else:
        raise ValueError("Invalid method or missing required parameters.")

class Model(nn.Module):

    def __init__(self, configs, method="evaluate"):
        """
        patch_len: int, patch len for patch_embedding
        stride: int, stride for patch_embedding

        Quantum-attention / ablation switches read from `configs` (all optional,
        each with a backward-compatible default so existing configs still work):

          use_quantum_attention          (bool,  default False) -- master switch;
                                          if False, every layer is plain FullAttention.
          use_quantum_term               (bool,  default True)  -- include the PQC
                                          feature-map term in the QCSA score.
          use_classical_term             (bool,  default True)  -- include the
                                          classical dot-product term in the QCSA score.
          use_entanglement               (bool,  default True)  -- CNOT gates on/off
                                          inside the quantum circuit.
          num_qubits                     (int,   default 4)
          num_quantum_var_layers         (int,   default 2)     -- circuit depth.
          entanglement_factor            (float, default 0.5)   -- weight of the
                                          quantum term relative to the classical term.
          share_quantum_circuit_across_heads (bool, default True)
          patch_len_override             (int or None, default None) -- if set,
                                          bypasses compute_patch_len() for the
                                          "fixed patch length" ablation.

        Setting use_quantum_attention=False, use_quantum_term=False (with the
        classical term on), or use_entanglement=False in turn gives you, with
        no other code changes: FA-only, QCSA-without-quantum-term, and
        QCSA-without-entanglement -- the ablations requested in review.
        """
        super().__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len

        patch_len_override = getattr(configs, "patch_len_override", None)
        if patch_len_override is not None:
            self.patch_len = int(patch_len_override)
            print('Patch length (fixed override):', self.patch_len)
        else:
            self.patch_len = compute_patch_len(configs.seq_len, method=method, d_model=configs.d_model)
        stride = self.patch_len // 2
        padding = stride

        # patching and embedding
        self.patch_embedding = PatchEmbedding(
            configs.d_model, self.patch_len, stride, padding, configs.dropout)

        # Encoder
        self.use_quantum_attention = getattr(configs, "use_quantum_attention", False)
        d_keys = configs.d_model // configs.n_heads  # matches AttentionLayer's internal per-head dim

        def make_attention(layer_idx):
            if layer_idx % 2 == 0 and self.use_quantum_attention:
                # Quantum-Classical Self-Attention (QCSA) in even-indexed layers.
                return QuantumAttention(
                    d_keys=d_keys,
                    n_heads=configs.n_heads,
                    num_qubits=getattr(configs, "num_qubits", 4),
                    num_var_layers=getattr(configs, "num_quantum_var_layers", 2),
                    mask_flag=False,  # bidirectional patch encoder, matches FullAttention below
                    attention_dropout=configs.dropout,
                    output_attention=configs.output_attention,
                    entanglement_factor=getattr(configs, "entanglement_factor", 0.5),
                    share_circuit_across_heads=getattr(configs, "share_quantum_circuit_across_heads", True),
                    use_entanglement=getattr(configs, "use_entanglement", True),
                    use_quantum_term=getattr(configs, "use_quantum_term", True),
                    use_classical_term=getattr(configs, "use_classical_term", True),
                )
            else:
                # Classical full attention in odd-indexed layers (or all layers if
                # use_quantum_attention is False).
                return FullAttention(
                    mask_flag=False,
                    factor=configs.factor,
                    attention_dropout=configs.dropout,
                    output_attention=configs.output_attention,
                )

        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        make_attention(i),
                        configs.d_model,
                        configs.n_heads,
                    ),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for i in range(configs.e_layers)
            ],
            norm_layer=nn.Sequential(Transpose(1, 2), nn.BatchNorm1d(configs.d_model), Transpose(1, 2))
        )

        # Prediction Head
        self.head_nf = configs.d_model * \
                       int((configs.seq_len - self.patch_len) / stride + 2)
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            self.head = FlattenHead(configs.enc_in, self.head_nf, configs.pred_len,
                                    head_dropout=configs.dropout)
        elif self.task_name == 'imputation' or self.task_name == 'anomaly_detection':
            self.head = FlattenHead(configs.enc_in, self.head_nf, configs.seq_len,
                                    head_dropout=configs.dropout)
        elif self.task_name == 'classification':
            self.flatten = nn.Flatten(start_dim=-2)
            self.dropout = nn.Dropout(configs.dropout)
            self.projection = nn.Linear(
                self.head_nf * configs.enc_in, configs.num_class)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        # Normalization from Non-stationary Transformer
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(
            torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev

        _, _, N = x_enc.shape

        # do patching and embedding
        x_enc = x_enc.permute(0, 2, 1)
        enc_out, n_vars = self.patch_embedding(x_enc)

        # Encoder
        enc_out, attns = self.encoder(enc_out, attn_mask=None)
        enc_out = torch.reshape(
            enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]))
        enc_out = enc_out.permute(0, 1, 3, 2)

        # Decoder
        dec_out = self.head(enc_out)  # z: [bs x nvars x target_window]
        dec_out = dec_out.permute(0, 2, 1)

        # De-Normalization from Non-stationary Transformer
        dec_out = dec_out * \
                  (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        dec_out = dec_out + \
                  (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        return dec_out

    def anomaly_detection(self, x_enc, x_mark_enc=None):
        # Normalization from Non-stationary Transformer
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(
            torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev

        _, _, N = x_enc.shape

        # Patching and embedding
        x_enc = x_enc.permute(0, 2, 1)
        enc_out, n_vars = self.patch_embedding(x_enc)

        # Encoder
        enc_out, attns = self.encoder(enc_out, attn_mask=None)
        enc_out = torch.reshape(
            enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]))
        enc_out = enc_out.permute(0, 1, 3, 2)

        # Decoder
        dec_out = self.head(enc_out)  # z: [bs x nvars x target_window]
        dec_out = dec_out.permute(0, 2, 1)

        # De-Normalization from Non-stationary Transformer
        dec_out = dec_out * \
                  (stdev[:, 0, :].unsqueeze(1).repeat(1, self.seq_len, 1))
        dec_out = dec_out + \
                  (means[:, 0, :].unsqueeze(1).repeat(1, self.seq_len, 1))

        return dec_out

    def classification(self, x_enc, x_mark_enc):
        # Normalization from Non-stationary Transformer
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(
            torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev

        _, _, N = x_enc.shape

        # Patching and embedding
        x_enc = x_enc.permute(0, 2, 1)
        enc_out, n_vars = self.patch_embedding(x_enc)

        # Encoder
        enc_out, attns = self.encoder(enc_out, attn_mask=None)
        enc_out = torch.reshape(
            enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]))
        enc_out = enc_out.permute(0, 1, 3, 2)

        # Flatten and classification head
        output = self.flatten(enc_out)
        output = self.dropout(output)
        output = output.reshape(output.shape[0], -1)
        output = self.projection(output)  # (batch_size, num_classes)

        return output

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            return dec_out[:, -self.pred_len:, :]  # [B, L, D]
        if self.task_name == 'anomaly_detection':
            dec_out = self.anomaly_detection(x_enc, x_mark_enc)
            return dec_out  # [B, L, D]
        if self.task_name == 'classification':
            dec_out = self.classification(x_enc, x_mark_enc)
            return dec_out  # [B, N]
        return None
