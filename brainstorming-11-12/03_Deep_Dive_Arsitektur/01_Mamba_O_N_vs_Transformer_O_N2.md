# Memahami Arsitektur Mamba $\mathcal{O}(N)$ vs. Transformer $\mathcal{O}(N^2)$ — Panduan Visual untuk Mahasiswa Semester 4 Ilmu Komputer

> **Tentang dokumen ini:** Penjelasan paling jernih tentang **apa itu Mamba**, **mengapa kompleksitasnya linear $\mathcal{O}(N)$**, **apa bedanya dengan Transformer yang kuadratik $\mathcal{O}(N^2)$**, lengkap dengan **visualisasi diagram**, **silsilah sejarah & link paper resmi**, dan dijembatani langsung ke 5 mata kuliah yang sudah kamu lulus: **ML, DSA, ProbStat, Aljabar Linear (LinAlg), dan Kalkulus 3**.

---

## Jawaban Singkat 30 Detik

**Ya, benar!**
- **Transformer (Self-Attention standar)** memiliki kompleksitas waktu dan memori **$\mathcal{O}(N^2)$** saat memproses sekuens sepanjang $N$ (karena setiap token saling dibandingkan dengan *semua* token lain).
- **Mamba (Selective State Space Model)** memiliki kompleksitas waktu **$\mathcal{O}(N)$** saat *training* dan memori **$\mathcal{O}(1)$** per langkah saat *inference* (karena setiap token cukup memperbarui satu vektor ringkasan memori berukuran tetap $h_t$).
- **Mamba pertama kali diperkenalkan pada Desember 2023** oleh **Albert Gu & Tri Dao** lewat paper *"Mamba: Linear-Time Sequence Modeling with Selective State Spaces"* ([arXiv:2312.00752](https://arxiv.org/abs/2312.00752)), yang berakar dari teori **HiPPO (2020)** dan **S4 (2021)**, lalu berkembang cepat di **2024–2026** menjadi **Mamba-2**, **Vision Mamba**, dan **MTMamba**.

---

## Peta Koneksi ke 5 Mata Kuliah Semester 4 Kamu

Jangan takut dengan istilah-istilah AI yang terdengar seram. Sebenarnya Transformer dan Mamba hanyalah gabungan dari materi yang **sudah kamu pelajari**:

| Mata Kuliah | Perannya di **Transformer** ($\mathcal{O}(N^2)$) | Perannya di **Mamba** ($\mathcal{O}(N)$) |
|---|---|---|
| **LinAlg** | Perkalian matriks $Q K^\top$ ukuran $(N \times d)(d \times N) = (N \times N)$. | Update vektor state $h_t = \bar{A}_t \odot h_{t-1} + \bar{B}_t x_t$ dengan matriks $A$ **diagonal** (cukup perkalian elemen!). |
| **ProbStat** | $\text{Softmax}(\cdot)$ mengubah skor menjadi **distribusi probabilitas** $\sum_j p_{ij}=1$, lalu menghitung **ekspektasi tertimbang** $\mathbb{E}[V]$. | State $h_t$ bertindak seperti **Markov State / ringkasan statistik** dari seluruh masa lalu $x_1, \dots, x_t$. |
| **Calculus 3** | *Backpropagation* / *chain rule* melewati Softmax & LayerNorm. | **Persamaan Diferensial Biasa (ODE):** $\frac{dh(t)}{dt} = A h(t) + B x(t)$ dan diskritisasi **eksponensial matriks** $\bar{A} = e^{\Delta A}$. |
| **DSA** | Nested loop konsep *all-pairs comparison* ($\mathcal{O}(N^2)$) + **KV-Cache** yang terus membesar ($\mathcal{O}(N)$). | **Parallel Prefix Scan (Blelloch Scan)** — persis seperti *Prefix Sum / Segment Tree* asosiatif agar bisa paralel di GPU dalam kedalaman $\mathcal{O}(\log N)$! |
| **ML** | *Self-attention* bisa fokus dinamis ke token mana pun (*content-aware*). | **Selectivity ($\Delta_t, B_t, C_t = f(x_t)$):** mekanisme *gate* mirip LSTM agar bisa memilih mana informasi penting dan mana *noise*. |

---

## 1. Visualisasi Utama: Kenapa Transformer $\mathcal{O}(N^2)$ sedangkan Mamba $\mathcal{O}(N)$?

![Perbandingan Visual Transformer O(N^2) vs Mamba O(N)](./assets/01_transformer_vs_mamba_complexity.svg)

### A. Membedah Transformer lewat **LinAlg + ProbStat**
Misalkan input kamu punya panjang **$N$ token** (di teks = $N$ kata/sub-kata; di Vision Transformer / gambar = $N$ kotak *patch*, misalnya gambar $1024 \times 1024$ dibagi patch $16 \times 16$ menghasilkan $N = 64 \times 64 = 4{,}096$ patch!). Setiap token direpresentasikan vektor berdimensi $d$.

Di Transformer (*Attention Is All You Need*, Vaswani et al., 2017):
$$\text{Attention}(Q, K, V) = \text{Softmax}\!\left(\frac{Q K^\top}{\sqrt{d}}\right) V$$

Mari cek dimensi matriksnya pakai ilmu **LinAlg**:
- $Q \in \mathbb{R}^{N \times d}$ (*Query*: "aku lagi cari info apa?")
- $K^\top \in \mathbb{R}^{d \times N}$ (*Key*: "tiap token punya label info apa?")
- Hasil perkalian $S = Q K^\top$ berukuran **$N \times N$**!
  - Untuk mengisi $N^2$ sel matriks ini, setiap sel butuh *dot product* panjang $d$ → total operasi: **$\mathcal{O}(N^2 d)$**.
  - Untuk menyimpan matriks $N \times N$ ini di VRAM GPU → memori: **$\mathcal{O}(N^2)$** *(FlashAttention memangkas memori jadi $\mathcal{O}(N)$ dengan tiling, tapi **jumlah operasinya tetap $\mathcal{O}(N^2)$!**)*.
- Lalu masuk ilmu **ProbStat**: fungsi $\text{Softmax}$ di tiap baris $i$ membagi skor dengan $\sqrt{d}$ (supaya variansnya tetap $1$! Ingat: jika komponen $q, k$ punya mean $0$ dan varians $1$, maka $\operatorname{Var}(q \cdot k) = d$, sehingga dibagi $\sqrt{d}$ agar varians kembali $1$!) lalu mengubah baris $i$ menjadi distribusi probabilitas $p_{i,1}, \dots, p_{i,N}$ dengan $\sum_j p_{i,j} = 1$.
- Output token $i$ hanyalah **nilai harapan (*weighted average*)**:
  $$y_i = \sum_{j=1}^{N} p_{i,j}\, v_j = \mathbb{E}_{j \sim p_i}[v_j].$$

**Analogi Mahasiswa:** Transformer itu seperti ujian **Open-Book**. Setiap mau menulis 1 kata jawaban baru, kamu bebas membolak-balik dan membaca ulang **seluruh halaman buku** (KV-Cache). Akurat banget, tapi kalau bukunya tebal 100.000 halaman ($N = 100{,}000$), kamu jadi super lambat dan meja kamu penuh buku!

---

### B. Membedah Mamba lewat **Calculus 3 + LinAlg + ML**

Sekarang bayangkan pendekatan sebaliknya: **ujian dengan 1 lembar *cheat sheet* berukuran tetap** (*fixed-size hidden state* $h_t$). Setiap kali kamu membaca 1 token baru $x_t$, kamu **tidak** membuka ulang semua halaman lama—kamu cukup **memperbarui catatan di 1 lembar *cheat sheet* itu**!

![Jeroan Mamba: Dari Persamaan Diferensial Calculus 3 ke Selective SSM](./assets/02_mamba_selective_ssm_pipeline.svg)

#### Langkah 1 — Akar Calculus 3 (State Space Model Kontinu)
Di fisika, teknik kontrol, dan **Kalkulus 3 (ODE)**, sistem dinamis linier ditulis sebagai:
$$\frac{dh(t)}{dt} = A\, h(t) + B\, x(t)$$
$$y(t) = C\, h(t)$$
- $x(t)$: sinyal input saat waktu $t$.
- $h(t) \in \mathbb{R}^{d_{\text{state}}}$: **hidden state** (isi memori/rangkuman saat waktu $t$).
- $A$: matriks transisi yang mengatur bagaimana memori lama meluruh atau berubah.
- $B$: matriks yang mengatur bagaimana input $x(t)$ masuk ke memori.
- $C$: matriks yang membaca memori $h(t)$ menjadi output $y(t)$.

#### Langkah 2 — Diskritisasi (Dari Waktu Kontinu ke Token Diskret)
Komputer tidak membaca sinyal kontinu $t \in \mathbb{R}$, melainkan urutan token diskret $x_1, x_2, \dots, x_N$. Menggunakan metode **Zero-Order Hold (ZOH)** dari solusi ODE eksponensial di Kalkulus 3 dengan ukuran langkah (*step size*) $\Delta > 0$:
$$\bar{A} = \exp(\Delta A), \qquad \bar{B} = (\Delta A)^{-1}(\exp(\Delta A) - I)\cdot \Delta B \approx \Delta B$$
sehingga ODE berubah menjadi rumus rekursi sederhana di **LinAlg**:
$$h_t = \bar{A}\, h_{t-1} + \bar{B}\, x_t$$
$$y_t = C\, h_t$$

> **Trik LinAlg agar super cepat:** Di Mamba, matriks $A$ dibuat **DIAGONAL** (dan nilainya negatif agar $e^{\Delta A} \in (0, 1]$, sehingga stabil dan tidak meledak ke $\infty$!). Karena $A$ diagonal, $\bar{A} h_{t-1}$ bukan lagi perkalian matriks mahal $\mathcal{O}(d_{\text{state}}^2)$, melainkan cukup **perkalian elemen per elemen ($\bar{A} \odot h_{t-1}$)** yang cuma butuh $\mathcal{O}(d_{\text{state}})$!

#### Langkah 3 — Rahasia Utama Mamba: **Selectivity** (Kenapa Mamba Mengalahkan S4?)
Pada model SSM sebelumnya (**S4**, Gu et al. 2021), parameter $\Delta, B, C$ bersifat **tetap (konstan / *Linear Time-Invariant*)** untuk semua token. Akibatnya S4 tidak bisa membedakan mana kata penting dan mana kata sampah!

**Terobosan Mamba (Gu & Dao, Des 2023):** Membuat $\Delta_t, B_t, C_t$ menjadi **fungsi langsung dari input saat ini $x_t$**!
$$\Delta_t = \text{Softplus}(\text{Linear}_\Delta(x_t)), \qquad B_t = \text{Linear}_B(x_t), \qquad C_t = \text{Linear}_C(x_t)$$

Lihat keajaiban kalkulus dari $\bar{A}_t = e^{\Delta_t A}$ (ingat $A < 0$):
1. **Saat $x_t$ adalah *noise* / tidak penting** (misal kata *"hmm"*, atau piksel langit polos):
   - Model memprediksi **$\Delta_t \to 0$**.
   - Maka $\bar{A}_t = e^{0} = 1$ dan $\bar{B}_t \approx 0 \cdot B_t = 0$.
   - Rumus menjadi: $h_t = 1 \cdot h_{t-1} + 0 \cdot x_t = h_{t-1}$ → **Token *noise* diabaikan, memori lama 100% aman!**
2. **Saat $x_t$ adalah informasi penting / ganti topik** (misal kata kunci penting, atau batas objek baru):
   - Model memprediksi **$\Delta_t$ besar**.
   - Karena $A < 0$, maka $\bar{A}_t = e^{\Delta_t A} \to 0$ dan $\bar{B}_t$ besar.
   - Rumus menjadi: $h_t \approx \bar{B}_t x_t$ → **Memori lama di-reset sebagian/penuh, info penting baru disimpan!**

> **Koneksi ke ML (LSTM/GRU):** Perhatikan bahwa $\Delta_t$ di Mamba sebenarnya berperan persis seperti **Forget Gate & Input Gate** pada LSTM/GRU — tetapi lahir secara elegan dari **diskritisasi ODE Kalkulus 3** dan tetap **linier terhadap $h_{t-1}$**!

---

## 2. Jembatan DSA: Tunggu, Bukannya Rekursi $h_t = \bar{A}_t h_{t-1} + \bar{B}_t x_t$ Itu Serial & Lambat di GPU Seperti RNN?

Ini pertanyaan PALING tajam yang pasti muncul di kepala mahasiswa yang lulus **DSA**!
- Di RNN/LSTM klasik: $h_t = \tanh(W h_{t-1} + U x_t)$. Karena ada fungsi non-linear $\tanh$, kamu **wajib** menghitung $h_1$ dulu, baru $h_2$, baru $h_3$, ..., sampai $h_N$. Butuh $N$ langkah berurutan (*training* lambat banget!).
- Di Mamba: **TIDAK ADA** fungsi non-linear di antara $h_{t-1}$ dan $h_t$! Persamaannya murni **rekursi linier** $h_t = a_t h_{t-1} + u_t$ (dengan $a_t = \bar{A}_t$ dan $u_t = \bar{B}_t x_t$).

![Jembatan DSA: Parallel Prefix Scan Blelloch di Mamba](./assets/03_dsa_parallel_prefix_scan.svg)

### Bukti Singkat Asosiatif (Persis Kuliah DSA *Prefix Sum*!)
Definisikan setiap elemen langkah ke-$t$ sebagai pasangan $e_t = (a_t, u_t)$, dengan operator penggabungan $\bullet$:
$$(a_1, u_1) \bullet (a_2, u_2) = (a_2 a_1,\; a_2 u_1 + u_2)$$

Coba cek dengan aljabar sederhana:
- Gabungkan langkah 1 & 2: $h_2 = a_2(a_1 h_0 + u_1) + u_2 = (a_2 a_1) h_0 + (a_2 u_1 + u_2)$.
- Sekarang cek apakah $(e_1 \bullet e_2) \bullet e_3 = e_1 \bullet (e_2 \bullet e_3)$? **YA! 100% ASOSIATIF!**

Dalam **DSA**, setiap operasi yang **asosiatif** (seperti penjumlahan `+` pada *Prefix Sum* atau *Segment Tree*) bisa dihitung untuk semua $t = 1 \dots N$ sekaligus menggunakan algoritma **Parallel Prefix Scan (Blelloch Scan)**:
- **Total kerja (*Work*):** tetap **$\mathcal{O}(N)$**.
- **Kedalaman paralel (*Span / Depth*) di GPU:** hanya **$\mathcal{O}(\log N)$**!
  - Untuk $N = 4{,}096$ token, RNN butuh $4{,}096$ tahap berurutan, sedangkan Mamba cuma butuh $\log_2(4096) = \mathbf{12}$ **tahap paralel** di GPU!
- **Plus *Hardware-Aware Algorithm* (Tri Dao, pencipta FlashAttention!):** Mamba menghindari menulis state $h_t$ yang besar ke memori GPU lambat (*HBM*), melainkan menghitung seluruh *scan* langsung di memori super-cepat di dalam chip GPU (*SRAM*), sehingga kecepatannya di GPU menyaingi bahkan mengalahkan FlashAttention pada sekuens panjang!

---

## 3. Contoh Hitungan Angka Mini ($N=3$, $d=2$) Biar 100% Kebayang!

Misalkan kita punya 3 token sederhana: $x_1 = 2$, $x_2 = 0$ (*noise*), $x_3 = 5$ (*penting*).

### Di Mamba (1D state biar gampang dihitung di kepala, $A = -1$):
- Awal: $h_0 = 0$.
- **Token 1 ($x_1 = 2$, penting):** Mamba set $\Delta_1 = 1.0 \implies \bar{A}_1 = e^{-1} \approx 0.37$, $\bar{B}_1 \approx 1.0$.
  $$h_1 = 0.37(0) + 1.0(2) = \mathbf{2.0}$$
- **Token 2 ($x_2 = 0$, *noise*):** Mamba set $\Delta_2 = 0.01 \implies \bar{A}_2 = e^{-0.01} \approx 0.99$, $\bar{B}_2 \approx 0.01$.
  $$h_2 = 0.99(2.0) + 0.01(0) = \mathbf{1.98} \quad (\text{memori } 2.0 \text{ tetap awet!})$$
- **Token 3 ($x_3 = 5$, penting):** Mamba set $\Delta_3 = 0.8 \implies \bar{A}_3 = e^{-0.8} \approx 0.45$, $\bar{B}_3 \approx 0.8$.
  $$h_3 = 0.45(1.98) + 0.8(5) = 0.89 + 4.0 = \mathbf{4.89}$$

Total operasi untuk 3 token: **hanya 3 kali update konstan!** Tidak pernah membentuk matriks $3 \times 3$!

---

## 4. Diagram Arsitektur 1 Blok Mamba (End-to-End)

Mamba tidak cuma punya SSM di dalamnya—1 blok Mamba menggabungkan *gated MLP* (ala SwiGLU) + *1D Depthwise Convolution* lokal + *Selective SSM* menjadi satu blok homogen yang sangat simpel (tanpa blok Attention dan tanpa blok MLP terpisah!):

```mermaid
flowchart LR
    X["Input x<br/>(N × D)"] --> P1["Linear Expand<br/>(N × 2D)"]
    X --> P2["Linear Gate<br/>(N × 2D)"]
    P1 --> Conv["1D Conv lokal<br/>(kernel=4)"]
    Conv --> SiLU1["SiLU Activation"]
    SiLU1 --> SSM["Selective SSM (S6)<br/>Δₜ, Bₜ, Cₜ = f(xₜ)<br/>Parallel Scan O(N)"]
    P2 --> SiLU2["SiLU Activation"]
    SSM --> Mul(("⊙<br/>Elementwise<br/>Multiply"))
    SiLU2 --> Mul
    Mul --> Out["Linear Project<br/>(N × D)"]
```

---

## 5. Tabel Perbandingan Lengkap: Transformer vs. Mamba (vs. Mamba-2)

| Aspek | **Transformer** (2017) | **Mamba / Mamba-1** (Des 2023) | **Mamba-2 / SSD** (Mei 2024) |
|---|---|---|---|
| **Kompleksitas Training (Waktu)** | $\mathcal{O}(N^2 d)$ | **$\mathcal{O}(N d \cdot d_{\text{state}})$** *(Linear!)* | **$\mathcal{O}(N)$** *(via block matrix multiplication — 2–8× lebih cepat dari Mamba-1 di GPU!)* |
| **Memori saat Inferensi (per token baru)** | $\mathcal{O}(N d)$ (*KV-Cache membesar terus*) | **$\mathcal{O}(1)$** (*state $h_t$ tetap!*) | **$\mathcal{O}(1)$** (*state lebih besar tapi tetap konstan!*) |
| **Kecepatan Generate Token Panjang** | Melambat seiring panjang $N$ | **Konstan super cepat** (hingga 5× throughput Transformer) | **Sangat cepat** (ramah GPU Tensor Core) |
| **Kemampuan *Exact Recall / Copying*** | **Sangat Kuat** (bisa lihat ulang token ke-5 secara persis di KV-Cache) | **Lebih Lemah** (semua info lama dikompres ke vektor $h_t$ terbatas) | Lebih baik dari Mamba-1 (state $8\times$ lebih besar), tapi Transformer murni masih unggul di *exact lookup* |
| **Cara Pakai di Gambar (Computer Vision)** | Potong gambar jadi *patch*, semua *patch* langsung saling lihat 2D | Harus **di-scan jadi urutan 1D** (*bidirectional* di **Vim**, 4-arah di **VMamba** / **MTMamba**) | Sama — *multi-directional 2D scan* |
| **Kapan Paling Cocok Dipakai?** | *Reasoning* rumit, *in-context copying*, sekuens pendek–menengah | Sekuens super panjang (DNA, audio, buku, video panjang), **citra resolusi tinggi**, **edge / VRAM terbatas** | Pengganti Mamba-1 atau digabung jadi **Hybrid Transformer + Mamba** (misal Jamba, Zamba, Nemotron-H) |

> **Catatan Penting Mamba-2 (Mei 2024):** Lewat paper *Structured State Space Duality (SSD)* ([arXiv:2405.21060](https://arxiv.org/abs/2405.21060)), Tri Dao & Albert Gu membuktikan secara matematis bahwa **SSM dan Linear Attention sebenarnya adalah dua sisi dari koin matematis yang sama (duality!)**. Di Mamba-2, matriks $A$ dibuat *scalar-times-identity*, sehingga komputasinya bisa dieksekusi memakai perkalian matriks blok (*Tensor Core GPU*) alih-alih sekadar *parallel scan* — jauh lebih cepat saat training!

---

## 6. Silsilah Sejarah Mamba: Dari Tahun Berapa & Daftar Link Referensi Resmi

Banyak yang mengira Mamba muncul tiba-tiba dari nol. Sebenarnya Mamba adalah puncak evolusi riset **State Space Models (SSM)** sejak tahun **2020**:

```mermaid
flowchart LR
    T["2017<br/>Transformer<br/>(Vaswani et al.)"] -.->|"Masalah O(N²)"| S4
    H["2020<br/>HiPPO<br/>(Gu et al.)"] --> S4["Nov 2021<br/>S4<br/>(Gu, Goel, Ré)"]
    S4 -->|"Tambah Selectivity<br/>+ Hardware Scan"| M1["Des 2023<br/>MAMBA (Mamba-1)<br/>(Albert Gu & Tri Dao)"]
    M1 --> VM["Jan 2024<br/>Vision Mamba (Vim)<br/>& VMamba"]
    M1 --> M2["Mei 2024<br/>MAMBA-2 (SSD)<br/>(Tri Dao & Albert Gu)"]
    VM --> MTM["Jul 2024<br/>MTMamba (ECCV 2024)<br/>Mamba untuk MTL!"]
```

### Tabel Sumber Paper & Link Referensi Resmi (Terverifikasi)

| Tahun | Nama Model / Paper | Penulis & Venue | Peran Penting dalam Sejarah | Link Resmi (arXiv) |
|---|---|---|---|---|
| **Jun 2017** | **Attention Is All You Need** *(Transformer)* | Ashish Vaswani, Noam Shazeer, et al. (*NeurIPS 2017*) | Paper fondasi arsitektur Transformer dan Self-Attention $\mathcal{O}(N^2)$. | [https://arxiv.org/abs/1706.03762](https://arxiv.org/abs/1706.03762) |
| **Agu 2020** | **HiPPO: Recurrent Memory with Optimal Polynomial Projections** | Albert Gu, Tri Dao, Stefano Ermon, Atri Rudra, Christopher Ré (*NeurIPS 2020*) | Teori matematis cara mengompres sejarah sinyal kontinu ke dalam matriks $A$ menggunakan proyeksi polinomial optimal — cikal bakal memori SSM modern. | [https://arxiv.org/abs/2008.07669](https://arxiv.org/abs/2008.07669) |
| **Nov 2021** | **Efficiently Modeling Long Sequences with Structured State Spaces (S4)** | Albert Gu, Karan Goel, Christopher Ré (*ICLR 2022*) | Pendahulu langsung Mamba; mempopulerkan SSM $\mathcal{O}(N)$ untuk sekuens panjang, tapi masih belum *selective* (masih *time-invariant*). | [https://arxiv.org/abs/2111.00396](https://arxiv.org/abs/2111.00396) |
| **Des 2023** | **Mamba: Linear-Time Sequence Modeling with Selective State Spaces** *(Mamba-1 — Paper Asli!)* | **Albert Gu & Tri Dao** (*arXiv Des 2023 / COLM 2024*) | **Kelahiran resmi Mamba!** Memperkenalkan *Selective SSM* ($\Delta_t, B_t, C_t = f(x_t)$) + algoritma *Hardware-Aware Parallel Scan* di SRAM GPU. | [https://arxiv.org/abs/2312.00752](https://arxiv.org/abs/2312.00752) |
| **Jan 2024** | **Vision Mamba: Efficient Visual Representation Learning with Bidirectional State Space Model (Vim)** | Lianghui Zhu, Bencheng Liao, Qian Zhang, et al. (*ICML 2024*) | Adaptasi pertama Mamba ke Computer Vision menggunakan *bidirectional SSM scan* untuk patch gambar 2D. | [https://arxiv.org/abs/2401.09417](https://arxiv.org/abs/2401.09417) |
| **Jan 2024** | **VMamba: Visual State Space Model** | Yue Liu, Yunjie Tian, Yuzhong Zhao, et al. (*NeurIPS 2024*) | Memperkenalkan *Cross-Scan Module (CSM)* 4-arah (kiri-kanan, kanan-kiri, atas-bawah, bawah-atas) agar Mamba lebih paham struktur spasial 2D. | [https://arxiv.org/abs/2401.10166](https://arxiv.org/abs/2401.10166) |
| **Mei 2024** | **Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality (Mamba-2)** | **Tri Dao & Albert Gu** (*ICML 2024*) | Menyatukan teori SSM dan Transformer via *State Space Duality (SSD)*; memungkinkan training 2–8× lebih cepat memakai GPU Tensor Core. | [https://arxiv.org/abs/2405.21060](https://arxiv.org/abs/2405.21060) |
| **Jul 2024** | **MTMamba: Enhancing Multi-Task Dense Scene Understanding by Mamba-Based Decoders** | Baijiong Lin, Weisen Jiang, Peng-Guang Chen, Yu Zhang, Shu Liu, Ying-Cong Chen (*ECCV 2024*) | Penerapan langsung Mamba ke **Multi-Task Learning** (*Self-Task Mamba* + *Cross-Task Mamba*) untuk NYUD-v2 & PASCAL-Context! | [https://arxiv.org/abs/2407.02228](https://arxiv.org/abs/2407.02228) |

---

## 7. Ringkasan Paling Penting untuk Riset Kamu di Folder Ini

- Jika riset kamu di **Multi-Task Learning** (lihat `01_Multi_Task_Learning/04_Bank_Ide_Riset_MTL_untuk_Jurnal_Q2_Q3.md` → **Ide 5 `LiteMamba-MTL`**) atau **Computer Vision** (`02_Computer_Vision_dan_Image_Generation/03_Bank_Ide_Riset_CV_dan_ImageGen_untuk_Q2_Q3.md` → **CV-2 `WaveMamba-Restore`**):
  - **Nilai jual utama Mamba di depan reviewer Q2/Q3** adalah **efisiensi $\mathcal{O}(N)$ pada citra resolusi tinggi** (medis, satelit, restorasi citra, perangkat *edge*) di mana Transformer standar kehabisan VRAM.
  - **Kelemahan Mamba yang jadi celah riset (*unsolved*):** arah *scanning* 1D pada gambar 2D (bagaimana urutan membaca piksel agar objek 2D tidak terpecah) dan menggabungkan kelebihan *detail lokal* CNN dengan *konteks global linear* Mamba!
