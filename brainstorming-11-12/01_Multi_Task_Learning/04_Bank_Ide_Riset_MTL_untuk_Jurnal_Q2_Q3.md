# 04 — Bank 10 Ide Riset Multi-Task Learning Siap Eksekusi untuk Jurnal Scopus Q2 & Q3

> **Tentang dokumen ini:** Kumpulan **10 ide topik riset MTL konkret** yang dirancang khusus agar **realistis dikerjakan (1 GPU 12–24 GB)**, memiliki **novelty yang jelas dan terukur**, merujuk ke literatur 2024–2026, serta **cocok dengan ekspektasi reviewer Jurnal Scopus Q2 dan Q3**.

---

## Matriks Ringkas 10 Ide Riset MTL

| No | Codename & Topik Singkat | Fokus Pilar MTL | Kompleksitas Compute | Target Jurnal Utama | Tingkat Keberhasilan |
|---|---|---|---|---|---|
| 1 | **Sparse-FairMTL** (Sparse Training + FairGrad/FAMO) | Optimasi & Konflik Gradien | Rendah (1 GPU 16 GB) | *Applied Intelligence* (Q2) / *Neural Processing Letters* (Q2) | Sangat Tinggi |
| 2 | **Partial-Label Medical MTL** (Missing-Label Consistency) | Domain Medis + Heterogeneity | Rendah–Sedang (1 GPU 16 GB) | *Signal, Image and Video Processing* (Q2) / *Journal of Imaging* (Q2) | Sangat Tinggi |
| 3 | **Multi-LoRA Vision Merging** (Heterogeneous Task Merging) | Arsitektur PEFT / Merging | Rendah (1 GPU 16 GB) | *Pattern Analysis and Applications* (Q2) / *IET Computer Vision* (Q2) | Sangat Tinggi |
| 4 | **Robust Degraded MTL** (All-Weather Dense Prediction) | Robust Vision MTL | Sedang (1 GPU 24 GB) | *Signal Processing: Image Communication* (Q2) / *Machine Vision and Applications* (Q2) | Tinggi |
| 5 | **Lightweight Mamba-MTL** (Edge / Real-Time Scene Parsing) | Arsitektur Mamba / Edge | Sedang (1 GPU 16–24 GB) | *The Visual Computer* (Q2) / *EURASIP JIVP* (Q2) | Tinggi |
| 6 | **Frequency-Routed MoE-MTL** (Low-Freq vs High-Freq Routing) | Arsitektur MoE | Sedang (1 GPU 24 GB) | *Pattern Analysis and Applications* (Q2) / *IET Image Processing* (Q2) | Tinggi |
| 7 | **Empirical Benchmark Modern MTO** (Studio Ablasi Komprehensif) | Evaluasi / Benchmark Optimasi | Rendah (1 GPU 16 GB) | *SN Computer Science* (Q2/Q3) / *Intelligent Data Analysis* (Q3) | Sangat Tinggi |
| 8 | **Task-Aware TTA-MTL** (Zero-Label Test-Time Adaptation) | Domain Shift / TTA | Rendah (1 GPU 16 GB) | *Machine Vision and Applications* (Q2) / *Pattern Recognition and Image Analysis* (Q3) | Tinggi |
| 9 | **Pareto LoRA-Soup untuk Citra Medis / Remote Sensing** | Pareto Front Learning Praktis | Rendah (1 GPU 16 GB) | *IJMLC* (Q2) / *The Imaging Science Journal* (Q3) | Sangat Tinggi |
| 10 | **Auxiliary-Task Self-Distillation untuk Data Terbatas** | Auxiliary MTL / Low-Data | Rendah (1 GPU 12–16 GB) | *Neural Processing Letters* (Q2) / *IJAIT* (Q3) / *AI Communications* (Q3) | Sangat Tinggi |

---

## Detail Lengkap 10 Ide Riset MTL

---

### IDE 1: `Sparse-FairMTL` — Mitigasi Konflik Gradien Proaktif Berbasis *Dynamic Sparsity* + *Fast Resource Allocation*
- **Latar Belakang & Gap:** Paper Nov 2024 (*Proactive Gradient Conflict Mitigation via Sparse Training*, arXiv:2411.18615) menunjukkan *sparse training* mencegah konflik secara proaktif, sementara **FAMO (2024)** dan **FairGrad (ICML 2024)** menyeimbangkan alokasi gradien secara efisien. Belum ada studi mendalam yang menggabungkan **task-specific dynamic sparse mask** dengan **fast $\mathcal{O}(1)$ adaptive weighting (FAMO/FairGrad)** untuk mengatasi konflik arah sekaligus ketidakseimbangan skala loss secara bersama-sama.
- **Metode Usulan:** Setiap epoch, hitung *gradient conflict score* per layer/blok; layer dengan konflik tinggi diberi *dynamic sparse update mask* yang disjoint antar tugas, sedangkan bobot loss diatur secara adaptif menggunakan *$\alpha$-fairness* ringan.
- **Dataset:** NYUD-v2 (3 task), Cityscapes (2 task), UTKFace (3 task: age, gender, ethnicity), CelebA (subset 10–40 atribut).
- **Baseline:** Equal Weighting, Uncertainty Weighting, DWA, PCGrad, CAGrad, Nash-MTL, FAMO, FairGrad.
- **Metrik:** $\Delta m\%$, frekuensi konflik gradien (%), waktu latih/epoch.
- **Target Jurnal:** *Applied Intelligence* (Q2), *Neural Processing Letters* (Q2), *International Journal of Machine Learning and Cybernetics* (Q2).

---

### IDE 2: `Partial-MedMTL` — Pembelajaran Multi-Task pada Citra Medis dengan Label Parsial (*Missing Labels*) via Konsistensi Fitur Lintas-Tugas
- **Latar Belakang & Gap:** Survei 2025 (*Multi-task Deep Learning in Medical Image Processing: A Systematic Review*) menegaskan kendala terbesar di rumah sakit adalah **ketidaklengkapan label**: dataset A hanya punya label klasifikasi penyakit, dataset B hanya punya mask segmentasi organ/lesi. Jika dilatih langsung, *masked loss* standar sering tidak stabil dan memicu *negative transfer*.
- **Metode Usulan:** Gabungkan *shared encoder* pretrained (ConvNeXt-Tiny / Swin-Tiny / DINOv2-Small + LoRA) dengan: (1) *Cross-Task Pseudo-Labeling* berdasar ambang ketidakpastian (*uncertainty-filtered*), dan (2) *Task-Uncertainty Adaptive Weighting* agar sampel tanpa label tetap memberi sinyal regularisasi tanpa meracuni gradien.
- **Dataset (Publik & Ringan):** ISIC Skin Lesion (klasifikasi + segmentasi), Breast Ultrasound (BUSI: klasifikasi jinak/ganas + segmentasi tumor), atau Chest X-Ray (NIH/CheXpert + JSRT lung segmentation).
- **Metrik:** Dice / IoU (segmentasi), AUC / Macro-F1 (klasifikasi), $\Delta m\%$ pada rasio *missing label* 25%, 50%, 75%.
- **Target Jurnal:** *Journal of Imaging* (MDPI, Q2), *Signal, Image and Video Processing* (Springer, Q2), *IET Image Processing* (Wiley, Q2).

---

### IDE 3: `HeteroLoRA-Merge` — Penggabungan Multi-LoRA Berbasis Disentanglement untuk Multi-Task Vision Heterogen Tanpa Akses Data Ulang
- **Latar Belakang & Gap:** Paper *LoRA Soups* (Dec 2024), *Multi LoRA Meets Vision* (Nov 2024), dan *Adaptive Weight Disentanglement* (Nov 2024) membuka tren **training-free / data-free multi-task merging**. Namun, menggabungkan LoRA dari tugas **klasifikasi** dan tugas **regresi spasial** (*depth/normals*) pada Vision Transformer sering mengalami degradasi tajam akibat *norm imbalance* dan *sign conflict* di subruang singular yang sama.
- **Metode Usulan:** Lakukan dekomposisi SVD pada tiap adapter LoRA tugas ($\Delta W_t = U_t \Sigma_t V_t^\top$), lakukan *orthogonal projection / singular-value trimming* untuk menghilangkan tumpang-tindih destruktif, lalu kalibrasi koefisien penggabungan menggunakan sedikit sampel tak berlabel (*unlabeled entropy/feature alignment*).
- **Dataset:** UTKFace (age + gender + race), CelebA, atau PASCAL-Context / NYUD-v2 dengan backbone ViT-B / DINOv2-B.
- **Baseline:** Single-Task LoRA, Simple Weight Averaging, Task Arithmetic, TIES-Merging, DARE, AdaMerging.
- **Target Jurnal:** *Pattern Analysis and Applications* (Springer, Q2), *IET Computer Vision* (Wiley, Q2), *Applied Intelligence* (Springer, Q2).

---

### IDE 4: `DegradeAware-MTL` — Multi-Task Dense Scene Understanding Tahan Cuaca Buruk & Degradasi Citra dengan *Degradation-Guided Gate*
- **Latar Belakang & Gap:** Terinspirasi langsung oleh **ALLNet (CVPR 2026)** (*Multi-task Dense Prediction for Degraded Images*), model MTL di dunia nyata (mobil otonom, drone, CCTV) harus menghadapi hujan, kabut, blur, dan *low-light*. Namun ALLNet cukup kompleks; versi yang lebih ringan dengan **auxiliary degradation classification/restoration head** + *degradation-conditioned feature gating* sangat menarik dan praktis untuk jurnal Q2!
- **Metode Usulan:** Tambahkan modul *Degradation-Prompt Estimator* ringan yang mengekstrak vektor kondisi lingkungan (hujan/kabut/malam/noise) untuk memodulasi fitur *shared* (via FiLM / AdaLN) sebelum masuk ke *head* Segmentasi & Depth.
- **Dataset:** NYUD-v2 / Cityscapes yang disintesis dengan degradasi standar (fog, rain, motion blur, Gaussian noise, low-light — mengikuti protokol *ImageNet-C / Cityscapes-C*) + ACDC (cuaca buruk nyata).
- **Target Jurnal:** *Signal Processing: Image Communication* (Elsevier, Q2), *Machine Vision and Applications* (Springer, Q2), *The Visual Computer* (Springer, Q2).

---

### IDE 5: `LiteMamba-MTL` — Decoder Hybrid CNN–Mamba Ringan untuk *Real-Time Multi-Task Dense Prediction* di Perangkat Edge
- **Latar Belakang & Gap:** **MTMamba (ECCV 2024)** membuktikan efektivitas State-Space Models untuk MTL, namun varian standar masih cukup berat untuk *real-time edge deployment* (Jetson/mobile). Sebaliknya, arsitektur *lightweight* klasik (MobileNetV3/SegFormer-B0) lemah dalam pertukaran konteks global antar-tugas.
- **Metode Usulan:** Rancang *encoder* ringan (ConvNeXt-Nano / MobileViT / SegFormer-B0) + **Compact Cross-Task Mamba Block** yang hanya beroperasi pada resolusi fitur $1/16$ dan $1/32$ (sehingga sangat cepat!), dipadukan dengan *depthwise convolution* untuk detail resolusi tinggi.
- **Metrik Utama:** Selain akurasi ($\Delta m\%$, mIoU, RMSE), tonjolkan **FPS, Latency (ms), Parameter Count (M), dan GFLOPs** — reviewer Q2/Q3 sangat menyukai analisis efisiensi perangkat keras yang jujur!
- **Target Jurnal:** *The Visual Computer* (Springer, Q2), *EURASIP Journal on Image and Video Processing* (Springer Nature, Q2), *Journal of Electronic Imaging* (SPIE, Q3).

---

### IDE 6: `FreqMoE-MTL` — *Frequency-Aware Mixture of Experts* untuk Memisahkan Tugas Semantik dan Geometri
- **Latar Belakang & Gap:** Dalam *dense vision MTL*, tugas seperti **Edge Detection** dan **Surface Normals** sangat bergantung pada **komponen frekuensi tinggi** (tepi, gradien spasial tajam), sedangkan **Semantic Segmentation** dan **Saliency** lebih bergantung pada **frekuensi rendah–menengah** (bentuk & konteks global). Mencampur keduanya di FFN yang sama adalah sumber utama *negative transfer*!
- **Metode Usulan:** Dekomposisi fitur menggunakan transformasi frekuensi cepat (2D FFT / Discrete Wavelet Transform / Haar Wavelet), lalu arahkan ke **Frequency-Specialized MoE Experts** dengan *task-conditioned gating*.
- **Dataset:** NYUD-v2, PASCAL-Context, atau Cityscapes.
- **Target Jurnal:** *Pattern Analysis and Applications* (Q2), *IET Image Processing* (Q2), *International Journal of Wavelets, Multiresolution and Information Processing* (Q3 — sangat pas jika berbasis Wavelet!).

---

### IDE 7: `MTO-Bench-2026` — Studi Empiris & Komparatif Sistematis Metode Optimasi MTL Modern pada *Pretrained Vision Foundation Models*
- **Latar Belakang & Gap:** Mayoritas paper optimasi MTL klasik (PCGrad, CAGrad, Nash-MTL) dulu dievaluasi pada ResNet/SegNet yang dilatih dari nol (*from scratch*). Pertanyaan krusial yang jarang dijawab secara sistematis: **"Apakah metode *gradient surgery* masih menang di atas *linear scalarization* ketika kita melakukan *fine-tuning* atau LoRA pada Foundation Models modern (DINOv2, Swin, ConvNeXt)?"**
- **Metode Usulan:** Rancang eksperimen super-rapi membandingkan 10+ metode optimasi (EW, UW, DWA, RLW, PCGrad, CAGrad, Nash-MTL, FAMO, FairGrad, Sparse-MTL) lintas 3 rezim: (1) *Full fine-tuning*, (2) *LoRA fine-tuning*, dan (3) *Frozen backbone + multi-head*, di 4 dataset (UTKFace, CelebA, NYUD-v2, Cityscapes) dengan 3–5 random seeds + uji signifikansi statistik (Wilcoxon/Friedman).
- **Mengapa Cepat Terbit di Q2/Q3?** Paper *empirical benchmark & insight* yang jujur, reproducible (kode rapi), dan mengungkap temuan praktis ("kapan PCGrad tidak berguna", "kapan FAMO paling hemat") sangat dicari dan banyak disitasi!
- **Target Jurnal:** *SN Computer Science* (Springer, Q2/Q3), *Intelligent Data Analysis* (IOS Press, Q3), *Journal of Experimental & Theoretical Artificial Intelligence* (Taylor & Francis, Q2).

---

### IDE 8: `ZeroLabel-TTA-MTL` — Adaptasi Multi-Task Saat Uji (*Test-Time Adaptation*) dengan Konsistensi Entropi Lintas-Tugas
- **Latar Belakang & Gap:** Saat model MTL menghadapi *domain shift* di lapangan (misal dilatih di cuaca cerah, diuji saat hujan/kabut), metode TTA standar (seperti Tent) hanya meminimalkan entropi untuk 1 tugas klasifikasi. Pada MTL, kita justru punya keunggulan ekstra: **konsistensi antar-tugas (misalnya batas objek di Segmentasi harus selaras dengan lonjakan gradien di Depth!)** dapat dipakai sebagai sinyal adaptasi *self-supervised* tanpa label!
- **Metode Usulan:** Perbarui hanya parameter *BatchNorm/LayerNorm* (atau *AdaLN/LoRA bias*) saat inferensi menggunakan gabungan *marginal entropy minimization* + **Cross-Task Boundary Consistency Loss** (selaras tepi Depth–Segmentation) dengan mekanisme *conflict-free gradient clipping*.
- **Dataset:** Cityscapes → Cityscapes-C / Foggy Cityscapes; NYUD-v2 → NYUD-v2-C.
- **Target Jurnal:** *Machine Vision and Applications* (Q2), *Signal, Image and Video Processing* (Q2), *Pattern Recognition and Image Analysis* (Q3).

---

### IDE 9: `Pareto-MedSoup` — Eksplorasi Trade-Off Pareto Berbasis *LoRA Interpolation* untuk Aplikasi Praktis (Medis / Remote Sensing)
- **Latar Belakang & Gap:** Terinspirasi dari **PaLoRA (ICLR 2025)** dan *Mode Connectivity*, di aplikasi nyata (misal diagnosis kanker kulit atau pemetaan bencana satelit), pengguna punya prioritas berbeda (sensitivitas deteksi tinggi vs. presisi batas segmentasi tinggi). Melatih model terpisah untuk tiap skenario tidak efisien.
- **Metode Usulan:** Latih adapter LoRA berbasis preferensi sederhana (menggunakan *Chebyshev/Linear scalarization* + *preference conditioning*) di atas backbone pretrained untuk menghasilkan **kurva Pareto interaktif** khusus domain medis atau citra satelit (misal: *Building Segmentation + Road Extraction + Height Estimation*).
- **Metrik:** Hypervolume (HV), $\Delta m\%$, memori tambahan (< 2% parameter), serta visualisasi *trade-off slider*.
- **Target Jurnal:** *International Journal of Machine Learning and Cybernetics* (Q2), *The Imaging Science Journal* (Taylor & Francis, Q3), *Applied Artificial Intelligence* (Q2).

---

### IDE 10: `AuxDistill-MTL` — Pemanfaatan *Auxiliary-Task Self-Distillation* untuk Mengatasi *Data Scarcity* pada Klasifikasi & Regresi Tabular/Citra
- **Latar Belakang & Gap:** Pada dataset domain lokal/spesifik (pertanian, kualitas manufaktur, kesehatan lokal, *remote sensing* skala kecil), data berlabel sangat terbatas (500–3.000 sampel). Terinspirasi dari **ForkMerge (NeurIPS 2024)**, menambahkan tugas pembantu (*auxiliary tasks* seperti *rotation prediction*, *masked reconstruction*, atau atribut metadata tambahan) sering membantu—tetapi kalau bobotnya salah, malah terjadi *negative transfer*.
- **Metode Usulan:** Gunakan mekanisme **Cosine-Similarity Dynamic Auxiliary Gate**: gradien tugas pembantu hanya dibiarkan memperbarui *backbone* jika $\cos(g_{\mathrm{main}}, g_{\mathrm{aux}}) > \tau$, dipadukan dengan *self-distillation* dari *exponential moving average (EMA) teacher*.
- **Kelebihan:** Sangat sederhana, sangat stabil, bisa jalan di 1 GPU standar (bahkan Colab/RTX 3060), dan cocok sekali untuk studi kasus data spesifik + validasi di benchmark publik!
- **Target Jurnal:** *Neural Processing Letters* (Q2), *International Journal on Artificial Intelligence Tools* (World Scientific, Q3), *AI Communications* (IOS Press, Q3), *Progress in Artificial Intelligence* (Springer, Q2).

---

## Tips Memilih 1–2 Ide Terbaik dari Daftar Ini

1. **Ingin cepat terbit & peluang diterima sangat tinggi?** Pilih **Ide 1 (`Sparse-FairMTL`)**, **Ide 2 (`Partial-MedMTL`)**, atau **Ide 7 (`MTO-Bench-2026`)**.
2. **Ingin selaras dengan riset utama Anda (`KBFS-PE` / Pareto MTL)?** Pilih **Ide 3 (`HeteroLoRA-Merge`)** atau **Ide 9 (`Pareto-MedSoup`)** — kodenya bahkan bisa berbagi *pipeline* evaluasi dengan proyek utama!
3. **Ingin visualisasi gambar yang memukau reviewer?** Pilih **Ide 4 (`DegradeAware-MTL`)** atau **Ide 5 (`LiteMamba-MTL`)**.

---

> **Lanjut baca:**
> - [05_Daftar_Paper_Referensi_MTL_Terbaru_2023_2026.md](./05_Daftar_Paper_Referensi_MTL_Terbaru_2023_2026.md) — Daftar lengkap referensi paper MTL terbaru!
> - [06_Panduan_Jurnal_Target_Q2_Q3_untuk_MTL.md](./06_Panduan_Jurnal_Target_Q2_Q3_untuk_MTL.md) — Profil detail jurnal target Q2 & Q3!
