# DCGR: Drift-Compensated Gaussian Rebalancing (ADAIL 0.7)

DCGR adalah perubahan ADAIL yang ditujukan untuk menyaingi LO2LN pada CIL medis yang imbalance (HAM10000, RetinaMNIST, EyePACS). Semua opsi baru default-nya mati, jadi config 0.6 tetap menghasilkan run yang sama. Untuk menyalakan semuanya:

```python
from adail import ADAILConfig
config = ADAILConfig.dcgr(num_classes=7, memory_size=140)          # Python
# atau: ADAILConfig.from_yaml("configs/dcgr/ham10000_3_1.yaml")     # YAML
```

## 1. Masalah yang dijawab

Dari hasil HAM10000 (3 urutan kelas, memori 140, protokol sama dengan LO2LN):

| Gejala | Bukti | Penyebab di kode |
|---|---|---|
| Kelas besar dan sulit kekurangan exemplar | NV 5, MEL 7–10, BKL 7 exemplar. DF 33–46. Recall MEL turun ke 2–23% | Kuota adaptif berbasis rarity (`memory.compute_quotas`). Kuota kelas lama tidak bisa naik lagi karena kandidatnya hanya exemplar yang tersisa |
| Accuracy sangat bergantung urutan kelas | 39,5% (NV di task basis) vs 76% (NV di task terakhir) | Sama seperti di atas. NV mencakup sekitar 67% dari test set |
| 0.6 bias ke kelas baru/langka | Recall lama 34–42%, recall baru 89%, old→new 50–71%, rasio prediksi kelas baru 5,7–7× | Sampler seimbang + bobot CB + logit adjustment, semuanya dari jumlah data asli (`trainer.py`, `weight_counts`) |

## 2. Algoritma

Untuk setiap task *t* dengan kelas baru $C_t$, kelas lama $O_t$, dan teacher $f_{t-1}$:

1. **Training representasi (sama seperti ADAIL).** Ekspansi `layer4`, fase new/old bergantian, distilasi, ranking, dan sampler class-balanced (`proportional`, `pool`). Perbedaannya, loss klasifikasi memakai **CE biasa** (`use_class_balanced_focal=False`, `logit_adjust_tau=0`, `class_weight_counts="effective"`). Imbalance sudah ditangani oleh sampler, jadi tidak dikoreksi lagi.
2. **Gaussian kelas baru.** Untuk setiap $c \in C_t$, dari **semua** data latih kelas itu (transform evaluasi):
   $\mu_c = \frac{1}{n_c}\sum_i f_t(x_i)$, dan
   $\Sigma_c = (1-\alpha)\,\hat\Sigma_c + \alpha\,\frac{\operatorname{tr}\hat\Sigma_c}{d} I$ (shrinkage $\alpha$ = `gaussian_shrinkage`).
   Distribusi NV atau MEL tersimpan utuh walaupun memori hanya menyimpan 20 exemplar.
3. **Kompensasi drift kelas lama** (`drift_compensation="exemplar"`). Setelah task basis, trunk bersama dan semua cabang lama dibekukan, sehingga
   $f_t(x) = f_{t-1}(x) + g_t\,P_t\,b_t(x)$.
   Pergeseran rata-rata per kelas diukur langsung pada exemplar $E_c$, yang bisa dilewatkan ke teacher maupun model sekarang:
   $\mu_c \leftarrow \mu_c + \frac{1}{|E_c|}\sum_{x\in E_c}\big(f_t(x)-f_{t-1}(x)\big)$.
   Kovarians ditambah dengan kovarians pergeserannya (`drift_compensate_covariance`).
4. **Rekalibrasi classifier seimbang** (`recalibrate_classifier`). Backbone dibekukan, lalu hanya bobot cosine classifier dan skalanya yang dilatih selama `recalib_epochs` epoch. Setiap epoch, setiap kelas terlihat mendapat tepat `recalib_samples_per_class` fitur:
   * `recalib_real_fraction` bagian dari fitur nyata: data kelas baru, atau exemplar untuk kelas lama;
   * sisanya diambil dari $\mathcal N(\mu_c, \Sigma_c)$.

   Loss-nya CE biasa. Inilah satu-satunya tempat bias lama/baru dan bias mayoritas dikoreksi.
5. **Evaluasi, lalu update memori** dengan kuota **sama rata** (`memory_quota_mode="equal"`) dan seleksi herding, seperti iCaRL/LO2LN.

Head prediksi (`inference_head`):
* `classifier`: classifier hasil rekalibrasi.
* `ncm`: cosine ke $\mu_c$ yang sudah dikompensasi.
* `mahalanobis`: $-\tfrac12 (z-\mu_c)^\top\Sigma_c^{-1}(z-\mu_c)$.

Dengan `report_all_heads=True`, ketiga head dilaporkan dari run yang sama sebagai `head_<nama>_{accuracy,balanced_accuracy,f1,old_to_new}`.

## 3. Rencana ablation (HAM10000 3-1 dan 3-2, 3 urutan, seed 1993)

Base config: `configs/dcgr/ham10000_3_{1,2}.yaml`, memori 140, `dynamic_gate_init=0.0`, protokol sama dengan run LO2LN Anda.

| Arm | Override dari config DCGR | Pertanyaan |
|---|---|---|
| A0 | config ADAIL 0.5 yang lama | baseline (sudah ada) |
| A1 | `gaussian_bank=False, drift_compensation="none", recalibrate_classifier=False, report_all_heads=False` | Cukupkah kuota rata + CE biasa? |
| A2 | `drift_compensation="none"` | Seberapa besar kontribusi rekalibrasi Gaussian? |
| A3 | (DCGR penuh) | Apakah kompensasi drift menambah? |
| A4 | A3 + `inference_head="ncm"` atau lihat `head_ncm_*` | Classifier atau NCM? |

Laporkan kolom yang sama seperti tabel Anda: macro recall akhir dan rata-rata, recall lama dan baru, old→new, rasio prediksi baru. Bandingkan dengan LO2LN (61,2 / 67,3 macro recall akhir) dan lihat apakah selisihnya lebih besar dari standar deviasi antar urutan.

Hyperparameter yang paling layak di-tune di split val: `recalib_epochs` (10–50), `recalib_real_fraction` (0,25–0,75), `gaussian_shrinkage` (0,05–0,5), dan `recalib_lr`.

## 4. Status verifikasi

* Unit test: `tests/test_dcgr.py` (11 test) dan seluruh 67 test lama lulus.
* Cek sintetis (`scripts/synthetic_imbalance_check.py`, 6 seed, long tail mirip HAM, MLP kecil, CPU). Nilai = rata-rata ± SD:

| Arm | Accuracy akhir | Balanced acc. akhir | Old→new rata-rata |
|---|---|---|---|
| 0.6 default | 38,6 ± 25,2 | 51,6 ± 11,0 | 32,8 ± 10,5 |
| A1 kuota rata + CE | 73,3 ± 10,7 | 52,3 ± 7,4 | 23,0 ± 9,7 |
| A2 + rekalibrasi Gaussian | 70,6 ± 10,6 | 55,7 ± 2,8 | 20,4 ± 6,0 |
| A3 DCGR penuh | 75,5 ± 9,9 | 59,3 ± 5,6 | 23,5 ± 9,3 |

  Data ini sintetis. Hasilnya hanya menunjukkan arah efek setiap komponen, **bukan** bukti bahwa DCGR mengalahkan LO2LN di HAM10000. Itu hanya bisa dipastikan dengan run GPU di protokol yang sama.

## 5. Keterbatasan

* Fitur kelas baru diambil dari data latih yang baru saja dipelajari, jadi Gaussian-nya cenderung lebih rapat daripada fitur test. Jika old→new tetap tinggi, naikkan `gaussian_cov_scale` (misalnya 1,5) atau turunkan `recalib_real_fraction` untuk kelas baru.
* Kompensasi drift hanya tepat untuk backbone ekspansi ADAIL, di mana bagian lama dibekukan. Dengan `dynamic_expansion=False`, kompensasi ini hanya pendekatan.
* Kovarians penuh 512×512 per kelas cukup ringan untuk 5–8 kelas (sekitar 2 MB per kelas dalam float64).
