# 03 — Optimasi Multi-Task Learning: Konflik Gradien, Negative Transfer & Pareto MTL (2024–2026)

> **Tentang dokumen ini:** Penjelasan menyeluruh tentang sisi **optimasi** dalam Multi-Task Learning—mengapa *loss weighting* biasa gagal, bagaimana *gradient manipulation* bekerja, pergeseran tren 2024–2026 dari *reactive gradient surgery* ke *proactive conflict mitigation*, serta peta lengkap **Pareto Front Learning (PFL)** & hubungannya dengan riset **KBFS-PE** yang sudah ada di workspace ini.

---

## 1. Akar Masalah: Mengapa Pelatihan MTL Sering Gagal?

Ketika kita mengoptimalkan total loss $\mathcal{L}(\theta) = \sum_{t=1}^T w_t \mathcal{L}_t(\theta)$ dengan SGD/Adam, pembaruan parameter bersama mengikuti penjumlahan vektor gradien:
$$g_{\mathrm{total}} = \sum_{t=1}^{T} w_t \, g_t, \qquad g_t = \nabla_{\theta^{\mathrm{sh}}} \mathcal{L}_t.$$

Ada **3 patologi optimasi** yang memicu *Negative Transfer*:
1. **Imbalanced Loss Scales:** Skala loss regresi (misal MSE *depth*) bisa 100× lebih besar dari *cross-entropy* segmentasi.
2. **Conflicting Gradient Directions:** Sudut antar dua gradien tugas tumpul ($\cos(g_i, g_j) < 0$), sehingga langkah yang menurunkan $\mathcal{L}_i$ justru menaikkan $\mathcal{L}_j$.
3. **High Curvature & Different Convergence Speeds:** Satu tugas cepat konvergen lalu mulai *overfit*, sementara tugas lain baru mulai belajar.

---

## 2. Peta Evolusi Metode Optimasi MTL (Klasik hingga 2026)

```mermaid
flowchart TD
    Root["Optimasi Multi-Task Learning"] --> A["1. Loss Weighting<br/>(Cepat: O(1) backward)"]
    Root --> B["2. Reactive Gradient Surgery<br/>(Mahal: O(T) backward)"]
    Root --> C["3. Proactive & Fast MTO<br/>(Tren 2024–2026)"]
    Root --> D["4. Pareto Front Learning (PFL)<br/>& Post-Hoc Continuation"]

    A --> A1["Uncertainty Weighting (Kendall 2018)<br/>DWA (Liu 2019)<br/>MT-CP (WACV 2025)"]
    B --> B1["MGDA-UB (Sener 2018)<br/>PCGrad (Yu 2020)<br/>CAGrad (Liu 2021)<br/>Nash-MTL (Navon 2022)"]
    C --> C1["FAMO (NeurIPS 2023/2024)<br/>FairGrad (ICML 2024)<br/>Sparse Training (arXiv 2411)<br/>ForkMerge (NeurIPS 2024)<br/>Orthogonal Decomp (2026)"]
    D --> D1["COSMOS / ParetoHyperNet<br/>PaLoRA (ICLR 2025)<br/>Mode Connectivity NURBS<br/>MT²O (2024)<br/>KBFS-PE / Post-Hoc Continuation"]
```

---

## 3. Membedah Terobosan Optimasi Terbaru (2024–2026)

### A. Dari *Reactive Gradient Surgery* Menuju *Proactive Mitigation*
Metode terkenal era 2020–2022 seperti **PCGrad** (memproyeksikan gradien yang berlawanan ke bidang normal gradien lain), **CAGrad**, dan **Nash-MTL** (memandang pembobotan gradien sebagai permainan *Nash bargaining*) memiliki dua kelemahan besar yang disorot literatur 2024–2026:
1. **Biaya komputasi $\mathcal{O}(T)$:** Harus menyimpan dan menghitung gradien terpisah untuk setiap tugas di setiap iterasi.
2. **Bersifat reaktif, bukan preventif:** Memperbaiki gradien *setelah* konflik terjadi tidak menurunkan frekuensi konflik di iterasi berikutnya.

Terobosan 2024–2026 yang menjawab kelemahan ini:
1. **FAMO — Fast Adaptive Multitask Optimization** (Liu et al., NeurIPS 2023 / indexed 2024):
   - Menyeimbangkan laju penurunan loss secara adaptif hanya dengan kompleksitas **$\mathcal{O}(1)$ waktu dan memori** terhadap jumlah tugas (tidak perlu *per-task gradient*!), sambil mempertahankan jaminan konvergensi teoritis.
2. **FairGrad — Fair Resource Allocation in Multi-Task Learning** (Ban & Ji, **ICML 2024**, arXiv:2402.15638):
   - Memformulasikan optimasi MTL sebagai masalah **alokasi sumber daya yang adil ($\alpha$-fairness)** antar tugas—menyatukan MGDA, Nash-MTL, dan *linear scalarization* dalam satu payung teoretis, dengan keseimbangan kecepatan dan akurasi yang sangat baik.
3. **Proactive Gradient Conflict Mitigation via Sparse Training** (arXiv:2411.18615, Nov 2024):
   - Menunjukkan bahwa *gradient surgery* reaktif gagal menurunkan frekuensi konflik. Sebagai gantinya, **Sparse Training (ST)** hanya memperbarui subset parameter terarah per langkah sehingga secara *proaktif* mencegah tabrakan gradien dari akarnya.
4. **ForkMerge: Mitigating Negative Transfer in Auxiliary-Task Learning** (NeurIPS 2024):
   - Khusus untuk skenario *auxiliary-task* (1 tugas utama + beberapa tugas pembantu), memisahkan cabang pembaruan lalu menggabungkannya (*model merging*) secara selektif agar tugas pembantu tidak merusak tugas utama.
5. **MT-CP — Optimizing Dense Visual Predictions Through Multi-Task Coherence and Prioritization** (Fontana et al., **WACV 2025**):
   - Menggabungkan mekanisme koherensi lintas-tugas (*Trace-Back*) dengan skema prioritas loss dinamis yang **parameter-free** (sangat cocok dijadikan baseline/inspirasi untuk paper Q2/Q3 karena sederhana namun efektif!).
6. **Deconstructing Multi-Task Active Learning: The Paradox of Gradient Conflict and Orthogonal Decomposition** (NeurIPS 2026):
   - Membedah paradoks konflik gradien dalam *multi-task active learning* dan memisahkan skor akuisisi dari tabrakan gradien menggunakan dekomposisi ortogonal.
7. **Token Space Manipulation for Transformer-Based Multi-Task Learning** (2025):
   - Menangani konflik gradien bukan di ruang bobot, melainkan dengan memanipulasi interaksi di **ruang token** pada Transformer.

---

## 4. Pareto Front Learning (PFL) & Multi-Objective MTL

### Apa Bedanya MTL Biasa dengan Pareto MTL / PFL?
- **MTL Biasa:** Hanya mencari **1 model tunggal** (1 titik kompromi).
- **Pareto Front Learning (PFL):** Mempelajari **seluruh spektrum solusi optimal** (*Pareto Front*) sehingga saat inferensi, pengguna dapat memilih preferensi $\beta \in \Delta^{T-1}$ (misalnya: 80% prioritas Segmentasi + 20% Depth, atau 50%-50%) tanpa melatih ulang model.

### Paper Kunci Pareto MTL Terbaru (2024–2026):
1. **PaLoRA: Pareto Low-Rank Adapters** (Dimitriadis, Frossard, Fleuret, **ICLR 2025**):
   - Menyuntikkan adapter *low-rank* spesifik-tugas dan memparameterisasi seluruh *Pareto front* di dalam *convex hull*-nya. Memangkas memori hingga 23–31× dibanding *Hypernetworks* / *PaMaL*.
2. **Multi-Task Learning with Multi-Task Optimization ($\mathrm{MT}^2\mathrm{O}$)** (Bai, Gupta, Ong, arXiv 2024):
   - Mendekomposisi masalah MOO menjadi banyak sub-masalah skalar yang diselesaikan bersamaan dengan transfer parameter iteratif antar sub-masalah untuk mempercepat konvergensi *Hypervolume (HV)*.
3. **Exploring Tradeoffs through Mode Connectivity for Multi-Task Learning** (NeurIPS):
   - Menggunakan *Mode Connectivity* (kurva NURBS) untuk menyambungkan titik-titik model dengan profil trade-off berbeda melalui lembah *low-loss* di *loss landscape*.
4. **Pareto Multi-Objective Alignment (PAMA / ParetoPO)** (ECML/PKDD 2025 & ICML):
   - Membawa optimasi Pareto ke penyelarasan LLM dan *tool-integrated agents* (menyeimbangkan *helpfulness* vs. *safety* vs. efisiensi *tool-use*).
5. **Koneksi Langsung dengan Riset Anda (`KBFS-PE` di Workspace):**
   - Seperti tercatat pada [ICCV2027_High_Novelty_Brainstorming_Report.md](../ICCV2027_High_Novelty_Brainstorming_Report.md), **KBFS-PE** mengambil posisi unik sebagai **Post-Hoc First-Order Continuation of Pareto Sets** menggunakan kurvatur Bregman–Fisher.
   - **Strategi Cerdas untuk Jurnal Q2/Q3:** Sambil membidik venue top (JCGS / ICCV 2027) untuk lompatan paradigma besar (`SpatialBFS-PE`, `FlowBFS-PE`, `GeoBFS-PE`), Anda bisa memecah/menurunkan **studi empiris, aplikasi domain spesifik, atau varian praktis** dari optimasi konflik gradien / Pareto MTL / LoRA-Pareto menjadi paper-paper terpisah untuk **Jurnal Scopus Q2/Q3** agar portofolio publikasi jalan terus secara paralel!

---

## 5. Metrik Evaluasi Standar yang Wajib Ada di Paper Optimasi MTL

Reviewer jurnal Q2/Q3 hingga Q1 akan langsung memeriksa apakah Anda memakai metrik yang benar:
1. **$\Delta m\%$ (Relative Improvement over Single-Task Learning):**
   $$\Delta m\% = \frac{1}{T} \sum_{t=1}^{T} (-1)^{l_t} \frac{M_{m,t} - M_{b,t}}{M_{b,t}} \times 100\%$$
   ($l_t = 1$ jika metrik makin kecil makin baik seperti MAE/RMSE, $l_t = 0$ jika makin besar makin baik seperti mIoU/Accuracy). **Ini metrik paling standar di hampir semua paper MTL!**
2. **Mean Rank (MR):** Rata-rata peringkat metode di seluruh tugas.
3. **Hypervolume (HV):** Khusus untuk Pareto MTL / PFL — mengukur luas/volume area yang didominasi oleh titik-titik Pareto terhadap *reference point*.
4. **Sparsity / Spacing / Uniformity:** Mengukur seberapa merata titik-titik pada Pareto front.
5. **Efisiensi Komputasi:** Wall-clock time per epoch, Peak GPU VRAM, jumlah *trainable parameters*, dan FLOPs (sangat disukai reviewer jurnal Q2/Q3!).
6. **Diagnostik Konflik Gradien:** Persentase iterasi dengan $\cos(g_i, g_j) < 0$ dan rasio norma gradien antar tugas (membuktikan secara visual bahwa metode Anda benar-benar mengurangi konflik!).

---

> **Lanjut baca:** [04_Bank_Ide_Riset_MTL_untuk_Jurnal_Q2_Q3.md](./04_Bank_Ide_Riset_MTL_untuk_Jurnal_Q2_Q3.md) untuk 10 ide konkret siap garap!
