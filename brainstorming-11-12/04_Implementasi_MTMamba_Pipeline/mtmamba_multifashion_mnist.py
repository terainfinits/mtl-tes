"""
MTMamba++ Complete Multi-Task Learning Pipeline on Multi-Fashion+MNIST
======================================================================
Pipeline end-to-end Pure PyTorch (jalan di CPU, Windows GPU, maupun Google Colab
tanpa wajib compile CUDA `mamba-ssm`) untuk Multi-Task Learning pada dataset
gabungan Fashion-MNIST (10 kelas) + Digit MNIST (10 kelas).

Referensi Paper & Kode Resmi:
- MTMamba   : Lin et al., ECCV 2024 (https://arxiv.org/abs/2407.02228)
- MTMamba++ : Lin et al., IEEE TPAMI 2025 (https://arxiv.org/abs/2408.15101)
- Official  : https://github.com/EnVision-Research/MTMamba
- Mamba     : Gu & Dao, 2023 (https://arxiv.org/abs/2312.00752)
- Multi-Fashion+MNIST protocol: Lin et al., NeurIPS 2019 (Pareto MTL)

Cara Menjalankan:
    python mtmamba_multifashion_mnist.py --epochs 15 --batch-size 128 --weighting uw
    python mtmamba_multifashion_mnist.py --epochs 10 --ctm-mode both --run-stl-baseline
"""

import argparse
import math
import os
import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms


# ============================================================================
# 1. REPRODUCIBILITY & KONSTANTA LABEL
# ============================================================================
FASHION_CLASSES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]
DIGIT_CLASSES = [str(i) for i in range(10)]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================================
# 2. DATASET: MULTI-FASHION+MNIST (OVERLAY 36x36 STANDAR LITERATUR MTL)
# ============================================================================
class MultiFashionMNISTDataset(Dataset):
    """
    Membentuk citra Multi-Task 36x36 dengan menggabungkan (overlay):
      - Task 1 (Fashion-MNIST): ditempatkan di kiri-atas [0:28, 0:28] (+ jitter opsional)
      - Task 2 (Digit MNIST)  : ditempatkan di kanan-bawah [8:36, 8:36] (+ jitter opsional)
    Area tengah [8:28, 8:28] (20x20 piksel) saling tumpang tindih (overlap),
    sehingga kedua tugas benar-benar harus saling memahami konteks spasial!
    """

    def __init__(
        self,
        root: str = "./data",
        train: bool = True,
        download: bool = True,
        canvas_size: int = 36,
        max_samples: Optional[int] = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.canvas_size = canvas_size
        self.train = train

        to_tensor = transforms.ToTensor()
        self.fashion = datasets.FashionMNIST(
            root=root, train=train, download=download, transform=to_tensor
        )
        self.mnist = datasets.MNIST(
            root=root, train=train, download=download, transform=to_tensor
        )

        n_total = min(len(self.fashion), len(self.mnist))
        if max_samples is not None:
            n_total = min(n_total, max_samples)
        self.length = n_total

        # Pasangkan indeks secara deterministik (tetap berbeda antara fashion & digit)
        rng = np.random.RandomState(seed if train else seed + 999)
        self.fashion_indices = rng.permutation(len(self.fashion))[:n_total]
        self.mnist_indices = rng.permutation(len(self.mnist))[:n_total]

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        f_img, f_label = self.fashion[int(self.fashion_indices[idx])]  # (1, 28, 28)
        m_img, m_label = self.mnist[int(self.mnist_indices[idx])]      # (1, 28, 28)

        S = self.canvas_size  # 36
        offset = S - 28       # 8

        # Tambah sedikit jitter spasial saat training agar tidak overfit posisi
        if self.train:
            df_r = random.randint(0, 2)
            df_c = random.randint(0, 2)
            dm_r = random.randint(offset - 2, offset)
            dm_c = random.randint(offset - 2, offset)
        else:
            df_r, df_c = 0, 0
            dm_r, dm_c = offset, offset

        canvas_f = torch.zeros(1, S, S, dtype=f_img.dtype)
        canvas_m = torch.zeros(1, S, S, dtype=m_img.dtype)
        canvas_f[:, df_r : df_r + 28, df_c : df_c + 28] = f_img
        canvas_m[:, dm_r : dm_r + 28, dm_c : dm_c + 28] = m_img

        # Penggabungan pixel-wise max (standar Multi-Fashion+MNIST)
        composite = torch.maximum(canvas_f, canvas_m)
        # Normalisasi ke mean ~0, std ~1
        composite = (composite - 0.1307) / 0.3081

        targets = {
            "fashion": torch.tensor(f_label, dtype=torch.long),
            "digit": torch.tensor(m_label, dtype=torch.long),
        }
        return composite, targets


# ============================================================================
# 3. KOMPONEN INTI MAMBA (SELECTIVE SSM / S6 & 2D CROSS-SCAN)
# ============================================================================
class SelectiveSSM1D(nn.Module):
    """
    Selective State Space Model (S6) dalam Pure PyTorch.
    Rumus (Gu & Dao, 2023):
      delta_t = Softplus(Linear(x_t))
      A_bar_t = exp(delta_t * A),   B_bar_t = delta_t * B_t
      h_t     = A_bar_t * h_{t-1} + B_bar_t * x_t
      y_t     = C_t * h_t + D * x_t
    """

    def __init__(self, d_inner: int, d_state: int = 16, dt_rank: Optional[int] = None):
        super().__init__()
        self.d_inner = d_inner
        self.d_state = d_state
        self.dt_rank = dt_rank or max(4, math.ceil(d_inner / 16))

        self.x_proj = nn.Linear(d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, d_inner, bias=True)

        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(d_inner))

    def forward(self, x: torch.Tensor, ctx: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        x   : (B, L, d_inner) — sekuens utama
        ctx : (B, L, d_inner) opsional — jika diberikan (Cross-SSM pada S-CTM),
              parameter selektif (delta, B, C) dipandu oleh konteks lintas-tugas!
        """
        B_sz, L, D_in = x.shape
        N = self.d_state

        proj_in = x if ctx is None else ctx
        x_dbl = self.x_proj(proj_in)
        dt_raw, B_sel, C_sel = torch.split(x_dbl, [self.dt_rank, N, N], dim=-1)
        delta = F.softplus(self.dt_proj(dt_raw))  # (B, L, D_in)

        A = -torch.exp(self.A_log.float())  # (D_in, N), selalu negatif -> stabil
        A_bar = torch.exp(torch.einsum("bld,dn->bldn", delta, A))
        B_bar_x = torch.einsum("bld,bln,bld->bldn", delta, B_sel, x)

        h = torch.zeros(B_sz, D_in, N, device=x.device, dtype=x.dtype)
        ys = []
        for t in range(L):
            h = A_bar[:, t] * h + B_bar_x[:, t]
            y_t = torch.einsum("bdn,bn->bd", h, C_sel[:, t])
            ys.append(y_t)

        y = torch.stack(ys, dim=1)  # (B, L, D_in)
        return y + x * self.D.view(1, 1, -1)


class SS2DBlock(nn.Module):
    """
    2D Selective Scan (SS2D) 4-arah (Horizontal Fwd/Bwd + Vertikal Fwd/Bwd),
    mengikuti struktur dasar VMamba / MTMamba untuk feature map 2D (B, C, H, W).
    Mendukung mode Cross-SSM jika `ctx_2d` diberikan.
    """

    def __init__(self, channels: int, d_state: int = 12, expand: int = 2, d_conv: int = 3):
        super().__init__()
        self.channels = channels
        self.d_inner = channels * expand

        self.norm = nn.LayerNorm(channels)
        self.in_proj = nn.Linear(channels, self.d_inner * 2, bias=False)
        self.dw_conv = nn.Conv2d(
            self.d_inner, self.d_inner, kernel_size=d_conv, padding=d_conv // 2, groups=self.d_inner
        )
        # 2 SSM ringan dipakai bersama untuk (H-fwd/bwd) & (V-fwd/bwd) agar hemat parameter
        self.ssm_h = SelectiveSSM1D(self.d_inner, d_state=d_state)
        self.ssm_v = SelectiveSSM1D(self.d_inner, d_state=d_state)

        self.ctx_proj = nn.Linear(channels, self.d_inner, bias=False)
        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, channels, bias=False)

    def _scan_4way(self, x_2d: torch.Tensor, c_2d: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x_2d: (B, D_in, H, W)
        B, D_in, H, W = x_2d.shape

        # Arah 1 & 2: Horizontal maju & mundur
        seq_hf = x_2d.flatten(2).transpose(1, 2)  # (B, H*W, D_in)
        seq_hb = torch.flip(seq_hf, dims=[1])

        if c_2d is not None:
            ctx_hf = c_2d.flatten(2).transpose(1, 2)
            ctx_hb = torch.flip(ctx_hf, dims=[1])
        else:
            ctx_hf = ctx_hb = None

        out_hf = self.ssm_h(seq_hf, ctx_hf)
        out_hb = torch.flip(self.ssm_h(seq_hb, ctx_hb), dims=[1])
        out_h = (out_hf + out_hb).transpose(1, 2).reshape(B, D_in, H, W)

        # Arah 3 & 4: Vertikal maju & mundur
        x_t = x_2d.transpose(2, 3).contiguous()  # (B, D_in, W, H)
        seq_vf = x_t.flatten(2).transpose(1, 2)
        seq_vb = torch.flip(seq_vf, dims=[1])

        if c_2d is not None:
            c_t = c_2d.transpose(2, 3).contiguous()
            ctx_vf = c_t.flatten(2).transpose(1, 2)
            ctx_vb = torch.flip(ctx_vf, dims=[1])
        else:
            ctx_vf = ctx_vb = None

        out_vf = self.ssm_v(seq_vf, ctx_vf).transpose(1, 2).reshape(B, D_in, W, H).transpose(2, 3)
        out_vb = torch.flip(self.ssm_v(seq_vb, ctx_vb), dims=[1]).transpose(1, 2).reshape(B, D_in, W, H).transpose(2, 3)
        out_v = out_vf + out_vb

        return 0.25 * (out_h + out_v)

    def forward(self, x: torch.Tensor, ctx: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: (B, C, H, W)
        B, C, H, W = x.shape
        x_nhwc = x.permute(0, 2, 3, 1)  # (B, H, W, C)
        xz = self.in_proj(self.norm(x_nhwc))
        x_main, z_gate = xz.chunk(2, dim=-1)  # (B, H, W, d_inner)

        x_2d = F.silu(self.dw_conv(x_main.permute(0, 3, 1, 2)))  # (B, d_inner, H, W)

        c_2d = None
        if ctx is not None:
            c_nhwc = self.ctx_proj(self.norm(ctx.permute(0, 2, 3, 1)))
            c_2d = c_nhwc.permute(0, 3, 1, 2)

        y_2d = self._scan_4way(x_2d, c_2d)  # (B, d_inner, H, W)
        y_nhwc = self.out_norm(y_2d.permute(0, 2, 3, 1)) * F.silu(z_gate)
        out = self.out_proj(y_nhwc).permute(0, 3, 1, 2)
        return x + out


# ============================================================================
# 4. BLOK INTI MTMAMBA & MTMAMBA++ (STM, F-CTM, S-CTM)
# ============================================================================
class SelfTaskMambaBlock(nn.Module):
    """
    STM (Self-Task Mamba) Block — Paper MTMamba (ECCV 2024) & MTMamba++ (TPAMI 2025).
    Memproses fitur masing-masing tugas secara independen untuk menangkap
    dependensi spasial jarak jauh (long-range dependency) pada tugas tersebut.
    """

    def __init__(self, channels: int, d_state: int = 12):
        super().__init__()
        self.ss2d = SS2DBlock(channels, d_state=d_state)
        self.ffn = nn.Sequential(
            nn.Conv2d(channels, channels * 2, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(channels * 2, channels, kernel_size=1),
        )
        self.norm = nn.GroupNorm(8, channels)

    def forward(self, f_task: torch.Tensor) -> torch.Tensor:
        x = self.ss2d(f_task)
        return x + self.ffn(self.norm(x))


class FeatureCrossTaskMambaBlock(nn.Module):
    """
    F-CTM (Feature-level Cross-Task Mamba) — MTMamba++ (TPAMI 2025).
    1) Menggabungkan fitur seluruh tugas -> proyeksi menjadi representasi global bersama.
    2) Melewatkan representasi bersama ke SS2D untuk pertukaran informasi lintas-tugas.
    3) Menggunakan task-specific gating (Sigmoid) agar setiap tugas hanya mengambil
       fitur relevan dari tugas lain (mencegah negative transfer!).
    """

    def __init__(self, channels: int, num_tasks: int = 2, d_state: int = 12):
        super().__init__()
        self.num_tasks = num_tasks
        self.fuse_in = nn.Sequential(
            nn.Conv2d(channels * num_tasks, channels, kernel_size=1, bias=False),
            nn.GroupNorm(8, channels),
            nn.GELU(),
        )
        self.shared_ss2d = SS2DBlock(channels, d_state=d_state)
        # Task-specific gates untuk menyaring fitur global kembali ke tiap tugas
        self.task_gates = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(channels * 2, channels, kernel_size=1),
                nn.Sigmoid(),
            )
            for _ in range(num_tasks)
        ])

    def forward(self, task_feats: List[torch.Tensor]) -> List[torch.Tensor]:
        # Gabungkan fitur semua tugas di dimensi channel
        cat_feat = torch.cat(task_feats, dim=1)       # (B, T*C, H, W)
        shared = self.shared_ss2d(self.fuse_in(cat_feat))  # (B, C, H, W)

        updated = []
        for t, f_t in enumerate(task_feats):
            gate = self.task_gates[t](torch.cat([f_t, shared], dim=1))
            updated.append(f_t + gate * shared)
        return updated


class SemanticCrossTaskMambaBlock(nn.Module):
    """
    S-CTM (Semantic-level Cross-Task Mamba via Cross-SSM) — MTMamba++ (TPAMI 2025).
    Fitur tugas A dimodulasi oleh parameter selektif (Delta, B, C) yang dibangkitkan
    dari konteks gabungan tugas lain (Cross-SSM), sehingga pertukaran informasi
    terjadi langsung di dalam dinamika state-space!
    """

    def __init__(self, channels: int, num_tasks: int = 2, d_state: int = 12):
        super().__init__()
        self.num_tasks = num_tasks
        self.cross_ssms = nn.ModuleList([
            SS2DBlock(channels, d_state=d_state) for _ in range(num_tasks)
        ])
        self.ctx_aggregators = nn.ModuleList([
            nn.Conv2d(channels * (num_tasks - 1), channels, kernel_size=1)
            for _ in range(num_tasks)
        ])

    def forward(self, task_feats: List[torch.Tensor]) -> List[torch.Tensor]:
        updated = []
        for t in range(self.num_tasks):
            other_feats = [task_feats[j] for j in range(self.num_tasks) if j != t]
            ctx = self.ctx_aggregators[t](torch.cat(other_feats, dim=1))
            updated.append(self.cross_ssms[t](task_feats[t], ctx=ctx))
        return updated


# ============================================================================
# 5. ARSITEKTUR LENGKAP: SHARED ENCODER + MTMAMBA DECODER + TASK HEADS
# ============================================================================
class SharedMultiScaleEncoder(nn.Module):
    """
    Encoder CNN multi-skala ringan untuk citra 36x36:
      Input (1, 36, 36) -> Stage1 (32, 18, 18) -> Stage2 (64, 9, 9)
    Mengembalikan fitur multi-skala (f1, f2) untuk decoder MTMamba.
    """

    def __init__(self, base_ch: int = 32):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, base_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_ch),
            nn.GELU(),
            nn.Conv2d(base_ch, base_ch, kernel_size=3, stride=2, padding=1, bias=False),  # 18x18
            nn.BatchNorm2d(base_ch),
            nn.GELU(),
        )
        self.stage2 = nn.Sequential(
            nn.Conv2d(base_ch, base_ch * 2, kernel_size=3, stride=2, padding=1, bias=False),  # 9x9
            nn.BatchNorm2d(base_ch * 2),
            nn.GELU(),
            nn.Conv2d(base_ch * 2, base_ch * 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_ch * 2),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        f1 = self.stem(x)    # (B, 32, 18, 18)
        f2 = self.stage2(f1) # (B, 64, 9, 9)
        return f1, f2


class MTMambaNet(nn.Module):
    """
    Arsitektur lengkap MTMamba / MTMamba++ untuk Multi-Fashion+MNIST:
      Shared Encoder -> Task Stem Projections ->
      [STM (Self-Task Mamba) -> CTM (F-CTM / S-CTM / Both)] ->
      Multi-Scale Skip Fusion -> Global Pooling -> Task Heads (Fashion & Digit)
    """

    def __init__(
        self,
        tasks: List[str] = ["fashion", "digit"],
        base_ch: int = 32,
        d_state: int = 12,
        ctm_mode: str = "both",  # "f_ctm", "s_ctm", "both", atau "none" (ablation!)
        num_classes: int = 10,
    ):
        super().__init__()
        self.tasks = tasks
        self.num_tasks = len(tasks)
        self.ctm_mode = ctm_mode
        dec_ch = base_ch * 2  # 64 pada resolusi 9x9 (81 token -> super cepat!)

        self.encoder = SharedMultiScaleEncoder(base_ch=base_ch)

        # Proyeksi fitur awal per tugas (decoder stage)
        self.task_init = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(dec_ch, dec_ch, kernel_size=1, bias=False),
                nn.GroupNorm(8, dec_ch),
                nn.GELU(),
            )
            for _ in range(self.num_tasks)
        ])

        # Stage 1 Decoder: STM (Self-Task Mamba) per tugas
        self.stm_blocks_1 = nn.ModuleList([
            SelfTaskMambaBlock(dec_ch, d_state=d_state) for _ in range(self.num_tasks)
        ])

        # Cross-Task Mamba (hanya aktif jika num_tasks > 1)
        self.f_ctm = None
        self.s_ctm = None
        if self.num_tasks > 1:
            if ctm_mode in ("f_ctm", "both"):
                self.f_ctm = FeatureCrossTaskMambaBlock(dec_ch, self.num_tasks, d_state=d_state)
            if ctm_mode in ("s_ctm", "both"):
                self.s_ctm = SemanticCrossTaskMambaBlock(dec_ch, self.num_tasks, d_state=d_state)

        # Stage 2 Decoder: STM lanjutan + penggabungan skip resolusi tinggi (18x18 -> 9x9)
        self.skip_down = nn.Conv2d(base_ch, dec_ch, kernel_size=3, stride=2, padding=1, bias=False)
        self.stm_blocks_2 = nn.ModuleList([
            SelfTaskMambaBlock(dec_ch, d_state=d_state) for _ in range(self.num_tasks)
        ])

        # Prediction Heads per tugas
        self.heads = nn.ModuleDict({
            t: nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Dropout(0.15),
                nn.Linear(dec_ch, num_classes),
            )
            for t in tasks
        })

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        f1, f2 = self.encoder(x)          # f1: (B, 32, 18, 18), f2: (B, 64, 9, 9)
        skip = self.skip_down(f1)         # (B, 64, 9, 9)

        # 1) Fitur awal per tugas + STM-1
        task_feats = [
            self.stm_blocks_1[i](self.task_init[i](f2))
            for i in range(self.num_tasks)
        ]

        # 2) Cross-Task Interaction (F-CTM & S-CTM ala MTMamba++)
        if self.f_ctm is not None:
            task_feats = self.f_ctm(task_feats)
        if self.s_ctm is not None:
            task_feats = self.s_ctm(task_feats)

        # 3) Multi-scale residual + STM-2 -> Classification Heads
        outputs: Dict[str, torch.Tensor] = {}
        for i, t_name in enumerate(self.tasks):
            refined = self.stm_blocks_2[i](task_feats[i] + skip)
            outputs[t_name] = self.heads[t_name](refined)
        return outputs


# ============================================================================
# 6. LOSS WEIGHTING (EQUAL, UNCERTAINTY WEIGHTING, DB-MTL LOG-LOSS)
# ============================================================================
class MultiTaskLossWrapper(nn.Module):
    """
    Mendukung 3 strategi pembobotan MTL:
      - 'ew'  : Equal Weighting (L_1 + L_2)
      - 'uw'  : Homoscedastic Uncertainty Weighting (Kendall et al., CVPR 2018)
      - 'log' : Log-Loss Balancing (bagian loss-balancing dari DB-MTL, Neural Networks 2025)
    """

    def __init__(self, tasks: List[str], mode: str = "uw"):
        super().__init__()
        self.tasks = tasks
        self.mode = mode
        if mode == "uw":
            self.log_vars = nn.Parameter(torch.zeros(len(tasks)))

    def forward(
        self, logits: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        per_task_loss = {
            t: F.cross_entropy(logits[t], targets[t]) for t in self.tasks
        }
        if self.mode == "ew" or len(self.tasks) == 1:
            total = sum(per_task_loss.values())
        elif self.mode == "uw":
            total = torch.tensor(0.0, device=self.log_vars.device)
            for i, t in enumerate(self.tasks):
                precision = torch.exp(-self.log_vars[i])
                total = total + 0.5 * precision * per_task_loss[t] + 0.5 * self.log_vars[i]
        elif self.mode == "log":
            total = sum(torch.log(l + 1e-6) for l in per_task_loss.values())
        else:
            raise ValueError(f"Unknown weighting mode: {self.mode}")
        return total, per_task_loss


# ============================================================================
# 7. DIAGNOSTIK KONFLIK GRADIEN & LOOP TRAINING / EVALUASI
# ============================================================================
def measure_gradient_cosine(
    model: MTMambaNet,
    losses: Dict[str, torch.Tensor],
) -> float:
    """
    Mengukur cos(g_fashion, g_digit) pada parameter Shared Encoder!
    Jika < 0 -> terjadi GRADIENT CONFLICT antar tugas!
    """
    shared_params = [p for p in model.encoder.parameters() if p.requires_grad]
    g1 = torch.autograd.grad(losses["fashion"], shared_params, retain_graph=True, allow_unused=True)
    g2 = torch.autograd.grad(losses["digit"], shared_params, retain_graph=True, allow_unused=True)
    v1 = torch.cat([g.reshape(-1) for g in g1 if g is not None])
    v2 = torch.cat([g.reshape(-1) for g in g2 if g is not None])
    cos = F.cosine_similarity(v1.unsqueeze(0), v2.unsqueeze(0)).item()
    return cos


@torch.no_grad()
def evaluate(
    model: MTMambaNet,
    loader: DataLoader,
    tasks: List[str],
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    correct = {t: 0 for t in tasks}
    loss_sum = {t: 0.0 for t in tasks}
    total = 0

    for x, targets in loader:
        x = x.to(device)
        targets = {t: targets[t].to(device) for t in tasks}
        logits = model(x)
        bs = x.size(0)
        total += bs
        for t in tasks:
            loss_sum[t] += F.cross_entropy(logits[t], targets[t]).item() * bs
            preds = logits[t].argmax(dim=1)
            correct[t] += (preds == targets[t]).sum().item()

    metrics = {}
    for t in tasks:
        metrics[f"{t}_acc"] = 100.0 * correct[t] / total
        metrics[f"{t}_loss"] = loss_sum[t] / total
    if len(tasks) > 1:
        metrics["avg_acc"] = float(np.mean([metrics[f"{t}_acc"] for t in tasks]))
    return metrics


def train_pipeline(
    tasks: List[str],
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int = 15,
    lr: float = 1.5e-3,
    ctm_mode: str = "both",
    weighting: str = "uw",
    d_state: int = 12,
    save_path: Optional[str] = None,
    log_conflict_every: int = 50,
) -> Tuple[MTMambaNet, Dict[str, float], Dict[str, List[float]]]:
    model = MTMambaNet(tasks=tasks, base_ch=32, d_state=d_state, ctm_mode=ctm_mode).to(device)
    criterion = MultiTaskLossWrapper(tasks=tasks, mode=weighting).to(device)

    params = list(model.parameters()) + list(criterion.parameters())
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n>>> Training MTMambaNet | tasks={tasks} | ctm_mode={ctm_mode} | weighting={weighting} | params={n_params:,}")

    history = {"train_loss": [], "conflict_pct": []}
    for t in tasks:
        history[f"val_{t}_acc"] = []

    best_score = -1.0
    best_metrics: Dict[str, float] = {}

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        n_samples = 0
        cos_samples = []

        for step, (x, targets) in enumerate(train_loader):
            x = x.to(device)
            targets = {t: targets[t].to(device) for t in tasks}

            optimizer.zero_grad()
            logits = model(x)
            total_loss, per_task_loss = criterion(logits, targets)

            # Ukur konflik gradien secara periodik pada mode 2-task
            if len(tasks) == 2 and (step % log_conflict_every == 0):
                cos_samples.append(measure_gradient_cosine(model, per_task_loss))

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            running_loss += total_loss.item() * x.size(0)
            n_samples += x.size(0)

        scheduler.step()
        train_loss = running_loss / n_samples
        val_metrics = evaluate(model, test_loader, tasks, device)
        conflict_pct = (
            100.0 * sum(1 for c in cos_samples if c < 0) / max(1, len(cos_samples))
            if cos_samples
            else 0.0
        )

        history["train_loss"].append(train_loss)
        history["conflict_pct"].append(conflict_pct)
        for t in tasks:
            history[f"val_{t}_acc"].append(val_metrics[f"{t}_acc"])

        score = val_metrics.get("avg_acc", val_metrics[f"{tasks[0]}_acc"])
        if score > best_score:
            best_score = score
            best_metrics = dict(val_metrics)
            if save_path:
                os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
                torch.save({"model_state": model.state_dict(), "metrics": best_metrics}, save_path)

        acc_str = " | ".join([f"{t}: {val_metrics[f'{t}_acc']:.2f}%" for t in tasks])
        dt = time.time() - t0
        conflict_str = f" | GradConflict: {conflict_pct:.1f}%" if len(tasks) == 2 else ""
        print(f"Epoch [{epoch:02d}/{epochs:02d}] ({dt:4.1f}s) | Loss: {train_loss:.4f} | {acc_str}{conflict_str}")

    return model, best_metrics, history


def compute_delta_m(mtl_metrics: Dict[str, float], stl_metrics: Dict[str, float]) -> float:
    """
    Metrik wajib evaluasi Multi-Task Learning (Delta m%):
    Rata-rata persentase kenaikan/penurunan relatif MTL terhadap Single-Task Learning (STL).
    Positif (+) = Positive Transfer, Negatif (-) = Negative Transfer.
    """
    gains = []
    for t in ["fashion", "digit"]:
        m_mtl = mtl_metrics[f"{t}_acc"]
        m_stl = stl_metrics[f"{t}_acc"]
        gains.append((m_mtl - m_stl) / m_stl * 100.0)
    return float(np.mean(gains))


# ============================================================================
# 8. MAIN ENTRYPOINT
# ============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="MTMamba++ Pipeline on Multi-Fashion+MNIST")
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--d-state", type=int, default=12)
    parser.add_argument("--ctm-mode", type=str, default="both", choices=["none", "f_ctm", "s_ctm", "both"])
    parser.add_argument("--weighting", type=str, default="uw", choices=["ew", "uw", "log"])
    parser.add_argument("--max-train-samples", type=int, default=None, help="Set misal 6000 untuk tes cepat di CPU")
    parser.add_argument("--max-test-samples", type=int, default=None, help="Set misal 2000 untuk tes cepat di CPU")
    parser.add_argument("--run-stl-baseline", action="store_true", help="Jalankan juga STL untuk hitung Delta m%")
    parser.add_argument("--save-path", type=str, default="./checkpoints/best_mtmamba_multifashion_mnist.pt")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_ds = MultiFashionMNISTDataset(
        root=args.data_dir, train=True, download=True, max_samples=args.max_train_samples, seed=args.seed
    )
    test_ds = MultiFashionMNISTDataset(
        root=args.data_dir, train=False, download=True, max_samples=args.max_test_samples, seed=args.seed
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    print(f"Dataset siap! Train: {len(train_ds):,} | Test: {len(test_ds):,} | Shape: (1, 36, 36)")

    # 1) Train MTMamba++ Multi-Task Model
    _, mtl_best, _ = train_pipeline(
        tasks=["fashion", "digit"],
        train_loader=train_loader,
        test_loader=test_loader,
        device=device,
        epochs=args.epochs,
        lr=args.lr,
        ctm_mode=args.ctm_mode,
        weighting=args.weighting,
        d_state=args.d_state,
        save_path=args.save_path,
    )

    print("\n================ HASIL TERBAIK MTMAMBA++ ================")
    print(f"Fashion-MNIST Acc : {mtl_best['fashion_acc']:.2f}%")
    print(f"Digit MNIST Acc   : {mtl_best['digit_acc']:.2f}%")
    print(f"Average Acc       : {mtl_best['avg_acc']:.2f}%")

    # 2) Opsional: Single-Task Learning Baseline untuk menghitung Delta m%
    if args.run_stl_baseline:
        stl_best: Dict[str, float] = {}
        for single_task in ["fashion", "digit"]:
            _, res, _ = train_pipeline(
                tasks=[single_task],
                train_loader=train_loader,
                test_loader=test_loader,
                device=device,
                epochs=args.epochs,
                lr=args.lr,
                ctm_mode="none",
                weighting="ew",
                d_state=args.d_state,
            )
            stl_best[f"{single_task}_acc"] = res[f"{single_task}_acc"]

        dm = compute_delta_m(mtl_best, stl_best)
        print("\n================ PERBANDINGAN VS SINGLE-TASK (STL) ================")
        print(f"STL Fashion Acc   : {stl_best['fashion_acc']:.2f}%  vs  MTL: {mtl_best['fashion_acc']:.2f}%")
        print(f"STL Digit Acc     : {stl_best['digit_acc']:.2f}%  vs  MTL: {mtl_best['digit_acc']:.2f}%")
        print(f"Delta m% (MTL Gain): {dm:+.2f}%")


if __name__ == "__main__":
    main()
