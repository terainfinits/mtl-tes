# 08 — Apa Itu MTL di MTMamba (ECCV 2024) dan MTMamba++ (IEEE TPAMI 2025)?

> **Tentang dokumen ini:** Penjelasan paling jernih dan terstruktur mengenai **tugas Multi-Task Learning (MTL) apa saja yang dikerjakan** oleh paper **MTMamba** dan **MTMamba++**, **dataset dan metrik resminya**, **bagaimana arsitektur decoder MTL-nya bekerja** (`ECR`, `STM`, `F-CTM`, `S-CTM`), serta **perbedaan spesifik antara MTMamba dan MTMamba++**.

---

## 1. Jawaban Singkat: Jenis MTL Apa yang Dikerjakan?

MTL di **MTMamba** dan **MTMamba++** adalah **Multi-Task Dense Scene Understanding** (atau **Multi-Task Dense Prediction**).

Artinya:
- **Input:** **1 gambar RGB** (misalnya foto ruangan dalam rumah, foto jalan raya, atau foto orang & objek).
- **Output:** Bukan cuma 1 label kelas untuk seluruh gambar, melainkan **beberapa peta prediksi tingkat piksel (*pixel-level maps*) secara bersamaan**!
- **Tipe Arsitektur MTL:** **Decoder-Focused MTL** — memakai **1 *Shared Encoder*** standar (umumnya *Swin Transformer*) untuk mengekstrak fitur awal, lalu seluruh kecerdasan multi-task terjadi di **Mamba-Based Decoder** yang bertugas melakukan dua hal besar:
  1. Menangkap **konteks spasial jarak jauh (*long-range dependency*)** di dalam masing-masing tugas secara hemat ($\mathcal{O}(N)$), dan
  2. Melakukan **pertukaran informasi lintas-tugas (*cross-task interaction*)** agar tugas-tugas saling membantu (misal: tahu batas objek dari *Segmentation* membantu memperhalus tepi peta *Depth*!).

---

## 2. Daftar Lengkap 6 Tugas (*Tasks*) & 3 Dataset Resmi di Paper

| Dataset Benchmark | Lingkungan Citra | Jumlah & Daftar Tugas (*Tasks*) | Jenis Output & Metrik Evaluasi Utama | Dipakai di Paper Mana? |
|---|---|---|---|---|
| **NYUDv2** | Ruangan dalam (*indoor* RGB-D) | **4 Tugas:**<br>1. *Semantic Segmentation*<br>2. *Monocular Depth Estimation*<br>3. *Surface Normal Estimation*<br>4. *Object Boundary Detection* | • Seg: Klasifikasi piksel (`mIoU` ↑)<br>• Depth: Regresi jarak piksel (`RMSE` ↓)<br>• Normals: Regresi vektor 3D (`mErr` ↓)<br>• Boundary: Deteksi tepi biner (`odsF` ↑) | **MTMamba** & **MTMamba++** |
| **PASCAL-Context** | Pemandangan umum & manusia | **5 Tugas:**<br>1. *Semantic Segmentation*<br>2. *Human Parts Parsing*<br>3. *Saliency Detection*<br>4. *Surface Normal Estimation*<br>5. *Object Boundary Detection* | • Seg: 21 kelas (`mIoU` ↑)<br>• Human Parts: kepala/tangan/kaki (`mIoU` ↑)<br>• Saliency: area paling menonjol (`maxF` ↑)<br>• Normals: sudut permukaan (`mErr` ↓)<br>• Boundary: tepi objek (`odsF` ↑) | **MTMamba** & **MTMamba++** |
| **Cityscapes** | Jalanan kota (*autonomous driving*) | **2 Tugas:**<br>1. *Semantic Segmentation*<br>2. *Depth / Disparity Estimation* | • Seg: 19 kelas jalan/mobil/orang (`mIoU` ↑)<br>• Depth: Jarak/disparitas (`RMSE` / `AbsErr` ↓) | **MTMamba++** *(tambahan versi jurnal TPAMI!)* |

### Penjelasan Intuitif 6 Tugas Tersebut (Bahasa Mahasiswa Semester 4)
Bayangkan kamu melihat 1 foto kamar tidur atau jalan raya:
1. **Semantic Segmentation:** Mewarnai setiap piksel sesuai jenis bendanya (*kasur = biru, dinding = abu-abu, orang = merah*).
2. **Depth Estimation:** Menebak seberapa jauh (dalam meter) setiap piksel dari kamera (*dekat = terang, jauh = gelap*).
3. **Surface Normal Estimation:** Menebak arah hadap permukaan 3D tiap piksel (vektor $(n_x, n_y, n_z)$: menghadap ke atas seperti lantai, menghadap ke depan seperti tembok, atau miring?).
4. **Human Parts Parsing:** Memecah tubuh manusia menjadi bagian detail (*kepala, badan, lengan atas, lengan bawah, kaki*).
5. **Saliency Detection:** Menandai objek mana yang paling menarik perhatian mata manusia di gambar itu (*foreground* utama vs latar belakang).
6. **Object Boundary Detection:** Menggambar garis tipis batas pinggiran antar objek.

**Metrik Gabungan Wajib MTL ($\Delta m\%$):**
Semua tugas di atas punya satuan berbeda (`mIoU`, `RMSE`, `mErr`, `odsF`). Maka kedua paper meringkas performa keseluruhan menggunakan **$\Delta m\%$** (rata-rata persentase kenaikan/penurunan relatif terhadap model *Single-Task Learning / STL*).

---

## 3. Cara Kerja Arsitektur MTL di MTMamba & MTMamba++

```mermaid
flowchart LR
    Img["Input 1 Gambar RGB<br/>(H × W × 3)"] --> Enc["Shared Encoder<br/>(Swin Transformer)<br/>Fitur Multi-Skala"]
    Enc --> ECR["ECR Block<br/>(Expand, Concatenate, Reduce)<br/>Upsample 2× + Gabung Skip"]
    ECR --> STM["STM Block<br/>(Self-Task Mamba / SS2D)<br/>Konteks Global tiap Tugas"]
    STM --> CTM["CTM Block<br/>(Cross-Task Mamba)<br/>MTMamba++: F-CTM & S-CTM"]
    CTM --> H1["Head 1: Segmentation Map"]
    CTM --> H2["Head 2: Depth Map"]
    CTM --> H3["Head 3: Surface Normals"]
    CTM --> H4["Head 4/5: Boundary / Saliency / Parts"]
```

### Empat Blok Kunci pada Decoder MTMamba++:
1. **ECR (*Expand, Concatenate, Reduce*) Block:**
   - Berada di setiap tahap *decoder* untuk **menaikkan resolusi spasial $2\times$** (mengembalikan ukuran fitur kecil menjadi peta piksel padat), memotong jumlah kanal, lalu menggabungkannya dengan fitur *skip connection* dari *Shared Encoder*.
2. **STM (*Self-Task Mamba*) Block:**
   - Bekerja **sendiri-sendiri di tiap cabang tugas** menggunakan **2D Selective Scan (SS2D)** agar masing-masing tugas bisa melihat konteks seluruh gambar dengan biaya linear $\mathcal{O}(N)$ (menggantikan *Self-Attention* Transformer yang $\mathcal{O}(N^2)$).
3. **F-CTM (*Feature-level Cross-Task Mamba*) — di MTMamba & diperhalus di MTMamba++:**
   - Menyatukan peta fitur dari **semua tugas** menjadi satu representasi gabungan, memprosesnya lewat Mamba 2D, lalu memakai mekanisme gerbang (*gating*) spesifik-tugas agar setiap tugas hanya menyerap fitur yang berguna dari tugas lain (**perspektif fitur**).
4. **S-CTM (*Semantic-level Cross-Task Mamba* via *Cross-SSM*) — Inovasi Utama MTMamba++:**
   - Memperkenalkan **Cross-SSM (CSSM)** di mana urutan fitur satu tugas berinteraksi langsung secara semantik dengan tugas lainnya di dalam dinamika *state-space* (**perspektif semantik**), sehingga hubungan tingkat tinggi antar-tugas (misal *Human Parts* ↔ *Semantic Segmentation*) makin selaras!

---

## 4. Perbedaan Spesifik: `MTMamba` (ECCV 2024) vs. `MTMamba++` (IEEE TPAMI 2025)

| Aspek | **MTMamba** (Konferensi — ECCV 2024) | **MTMamba++** (Jurnal — IEEE TPAMI 2025) |
|---|---|---|
| **Link Paper** | [arXiv:2407.02228](https://arxiv.org/abs/2407.02228) | [arXiv:2408.15101](https://arxiv.org/abs/2408.15101) / DOI `10.1109/TPAMI.2025.3593621` |
| **Status Publikasi** | Paper konferensi awal (perkenalan ide Mamba untuk MTL) | Versi ekstensi jurnal *flagship* IEEE TPAMI (lebih matang & lengkap) |
| **Blok Interaksi Lintas-Tugas (CTM)** | Memperkenalkan konsep dasar **CTM** (interaksi fitur antar-tugas) | Memformalkan & memecah CTM menjadi **2 perspektif eksplisit**: **F-CTM** (*feature-level*) dan **S-CTM** (*semantic-level* via **Cross-SSM / CSSM**) |
| **Dataset Evaluasi** | **2 dataset:** NYUDv2 & PASCAL-Context | **3 dataset:** NYUDv2, PASCAL-Context, **+ Cityscapes** (*outdoor driving*) |
| **Pembanding Baseline** | CNN-based & Transformer-based MTL | Diperluas membandingkan melawan **CNN, Transformer, sekaligus Diffusion-based MTL** + analisis ablasi & efisiensi lebih mendalam |
| **Kode Resmi** | https://github.com/EnVision-Research/MTMamba | Repo yang sama (`EnVision-Research/MTMamba`) |

---

## 5. Kaitan dengan Pipeline `Multi-Fashion+MNIST` di Folder 4

Agar kamu tidak bingung antara **paper asli** vs **pipeline latihan ringan** di [04_Implementasi_MTMamba_Pipeline](../04_Implementasi_MTMamba_Pipeline/mtmamba_multifashion_mnist.py):

| Perbandingan | Paper Asli (`MTMamba / MTMamba++`) | Pipeline Latihan (`Multi-Fashion+MNIST` di Folder 4) |
|---|---|---|
| **Jenis Tugas MTL** | **Dense Prediction (per piksel):** Seg + Depth + Normals + Parts + Saliency + Boundary | **Multi-Task Classification (per gambar):** Klasifikasi Fashion (10 kelas) + Klasifikasi Digit (10 kelas) dari citra overlay $36\times 36$ |
| **Arsitektur Decoder** | `ECR` + `STM` + `F-CTM` + `S-CTM` → *Pixel Head* ($H \times W \times C_t$) | `STM` + `F-CTM` + `S-CTM` (*sama persis konsepnya!*) → *Global Avg Pool* + *Linear Head* |
| **Kebutuhan GPU & Waktu** | Butuh GPU besar (16–48 GB VRAM) & dataset besar (NYUDv2/PASCAL-Context/Cityscapes, beberapa jam–hari) | **Sangat ringan** — bisa jalan di CPU laptop / Colab gratis dalam hitungan menit untuk belajar, *debugging*, dan *prototyping* ide! |

> **Saran Praktis:** Gunakan pipeline `Multi-Fashion+MNIST` di Folder 4 untuk **menguji cepat ide modifikasi kamu** (misal ganti scan 1D ke *Hilbert/Wavelet*, coba loss weighting baru, atau tes *Hybrid CNN–Mamba*). Setelah terbukti bekerja dan mengalahkan baseline, baru skala eksperimennya ke dataset **NYUDv2 / Cityscapes / Medis** untuk naskah paper Q2/Q3!
