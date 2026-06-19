import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# DATA
# Sumber: Profil Kesehatan Indonesia 2023, Kemenkes RI (2024)
# Tabel Jumlah Puskesmas Menurut Status Akreditasi per Provinsi
# https://kemkes.go.id/id/profil-kesehatan-indonesia-2023

data = {
    'Provinsi': [
        'Aceh','Sumatera Utara','Sumatera Barat','Riau','Jambi',
        'Sumatera Selatan','Bengkulu','Lampung','Kep. Bangka Belitung','Kep. Riau',
        'DKI Jakarta','Jawa Barat','Jawa Tengah','DI Yogyakarta','Jawa Timur',
        'Banten','Bali','NTB','NTT','Kalimantan Barat',
        'Kalimantan Tengah','Kalimantan Selatan','Kalimantan Timur','Kalimantan Utara',
        'Sulawesi Utara','Sulawesi Tengah','Sulawesi Selatan','Sulawesi Tenggara',
        'Gorontalo','Sulawesi Barat','Maluku','Maluku Utara','Papua Barat','Papua'
    ],
    'Kelompok': [
        'Luar Jawa','Luar Jawa','Luar Jawa','Luar Jawa','Luar Jawa',
        'Luar Jawa','Luar Jawa','Luar Jawa','Luar Jawa','Luar Jawa',
        'Jawa','Jawa','Jawa','Jawa','Jawa','Jawa',
        'Luar Jawa','Luar Jawa','Luar Jawa','Luar Jawa',
        'Luar Jawa','Luar Jawa','Luar Jawa','Luar Jawa',
        'Luar Jawa','Luar Jawa','Luar Jawa','Luar Jawa',
        'Luar Jawa','Luar Jawa','Luar Jawa','Luar Jawa','Luar Jawa','Luar Jawa'
    ],
    'Total_Puskesmas': [
        351,614,282,235,207,340,182,308,65,89,
        344,1090,879,121,977,247,
        120,175,427,242,199,244,191,60,
        185,233,454,303,96,105,204,172,119,510
    ],
    'Terakreditasi': [
        327,571,270,213,191,311,157,281,62,81,
        344,1078,871,121,970,242,
        120,169,298,211,166,228,182,52,
        169,203,427,255,88,90,143,128,72,198
    ]
}

df = pd.DataFrame(data)
df['Pct_Akreditasi'] = (df['Terakreditasi'] / df['Total_Puskesmas'] * 100).round(2)
df.to_csv('dataset_akreditasi_puskesmas_kemenkes2023.csv', index=False)

x1 = df[df.Kelompok == 'Jawa']['Pct_Akreditasi'].values       # Kelompok A: Jawa
x2 = df[df.Kelompok == 'Luar Jawa']['Pct_Akreditasi'].values  # Kelompok B: Luar Jawa
n1, n2 = len(x1), len(x2)
mean1, mean2 = np.mean(x1), np.mean(x2)
std1,  std2  = np.std(x1, ddof=1), np.std(x2, ddof=1)
var1,  var2  = np.var(x1, ddof=1), np.var(x2, ddof=1)

# STEP 1: ANALISIS DESKRIPTIF

print("ANALISIS DESKRIPTIF")
print("Variabel: Persentase Puskesmas Terakreditasi per Provinsi (%)")
print("Sumber  : Profil Kesehatan Indonesia 2023 (Kemenkes RI, 2024)\n")
desc = df.groupby('Kelompok')['Pct_Akreditasi'].agg(
    n='count', Mean='mean', Std='std', Var='var', Min='min', Max='max', Median='median'
)
print(desc.round(4), "\n")
print(f"  Kelompok A (Jawa)     : n={n1}, x̄₁={mean1:.4f}%, s₁={std1:.4f}, s₁²={var1:.4f}")
print(f"  Kelompok B (Luar Jawa): n={n2}, x̄₂={mean2:.4f}%, s₂={std2:.4f}, s₂²={var2:.4f}")

# STEP 2: UJI NORMALITAS (Shapiro-Wilk)

print("\nUJI NORMALITAS (Shapiro-Wilk) — H0: data normal, alpha=0.05")
for label, x in [('Jawa', x1), ('Luar Jawa', x2)]:
    w, p = stats.shapiro(x)
    print(f"  {label:10s}: W={w:.4f}, p={p:.4f} -> {'Normal' if p>0.05 else 'Tidak Normal'}")

# STEP 3: UJI HOMOGENITAS VARIANS (Levene)

print("\nUJI HOMOGENITAS VARIANS (Levene) — H0: varians homogen")
lev_stat, lev_p = stats.levene(x1, x2)
homogen = lev_p > 0.05
print(f"  Levene={lev_stat:.4f}, p={lev_p:.4f} -> {'Homogen' if homogen else 'Tidak Homogen'}")
equal_var = homogen

# STEP 4: HITUNG MANUAL — INDEPENDENT SAMPLES T-TEST

print("\nHITUNG MANUAL — Independent Samples t-test")
print("H0: mu1 = mu2  (tidak ada perbedaan % akreditasi Jawa vs Luar Jawa)")
print("H1: mu1 > mu2  (% akreditasi Jawa LEBIH TINGGI dari Luar Jawa)")
print("alpha = 0.05, uji satu arah (one-tailed, right)\n")

if equal_var:
    # Pooled variance t-test
    sp2 = ((n1-1)*var1 + (n2-1)*var2) / (n1+n2-2)
    sp  = np.sqrt(sp2)
    se  = sp * np.sqrt(1/n1 + 1/n2)
    df_t = n1 + n2 - 2
    print(f"  Karena varians homogen -> gunakan Pooled Variance t-test")
    print(f"\n  Sp2 = [(n1-1)*s1^2 + (n2-1)*s2^2] / (n1+n2-2)")
    print(f"      = [{n1-1}*{var1:.4f} + {n2-1}*{var2:.4f}] / {df_t}")
    print(f"      = [{(n1-1)*var1:.4f} + {(n2-1)*var2:.4f}] / {df_t}")
    print(f"      = {sp2:.4f}  ->  Sp = {sp:.4f}")
    print(f"\n  SE  = Sp * sqrt(1/n1 + 1/n2)")
    print(f"      = {sp:.4f} * sqrt(1/{n1} + 1/{n2})")
    print(f"      = {sp:.4f} * {np.sqrt(1/n1+1/n2):.4f} = {se:.4f}")
else:
    # Welch t-test
    se  = np.sqrt(var1/n1 + var2/n2)
    df_t = (var1/n1 + var2/n2)**2 / ((var1/n1)**2/(n1-1) + (var2/n2)**2/(n2-1))
    df_t = int(df_t)
    sp  = np.sqrt((var1 + var2) / 2)
    print(f"  Karena varians tidak homogen -> gunakan Welch t-test")
    print(f"\n  SE  = sqrt(s1^2/n1 + s2^2/n2)")
    print(f"      = sqrt({var1:.4f}/{n1} + {var2:.4f}/{n2})")
    print(f"      = sqrt({var1/n1:.4f} + {var2/n2:.4f}) = {se:.4f}")
    print(f"\n  df  = (s1^2/n1 + s2^2/n2)^2 / [(s1^2/n1)^2/(n1-1) + (s2^2/n2)^2/(n2-1)]")
    print(f"      = {df_t} (dibulatkan)")

t_hit = (mean1 - mean2) / se
print(f"\n  t   = (x̄₁ - x̄₂) / SE")
print(f"      = ({mean1:.4f} - {mean2:.4f}) / {se:.4f}")
print(f"      = {mean1-mean2:.4f} / {se:.4f} = {t_hit:.4f}")
print(f"  df  = {df_t}")

alpha  = 0.05
t_krit = stats.t.ppf(1 - alpha, df=df_t)
p_hit  = stats.t.sf(t_hit, df=df_t)
print(f"\n  t-kritis (alpha=0.05, df={df_t}, one-tail) = {t_krit:.4f}")
print(f"  t-hitung                                   = {t_hit:.4f}")
print(f"  p-value (one-tailed)                       = {p_hit:.6f}")
keputusan = 'TOLAK H0' if t_hit > t_krit else 'GAGAL TOLAK H0'
print(f"  Keputusan: {keputusan}")

# STEP 5: VERIFIKASI SCIPY

t_sp, p_sp = stats.ttest_ind(x1, x2, equal_var=equal_var, alternative='greater')
print(f"\nVerifikasi scipy: t={t_sp:.4f}, p={p_sp:.6f} -> {'OK' if abs(t_sp-t_hit)<0.01 else 'CEK ULANG'}")

# STEP 6: COHEN'S d & CONFIDENCE INTERVAL

cohens_d = (mean1 - mean2) / sp
efek = "Kecil" if cohens_d < 0.2 else ("Sedang" if cohens_d < 0.8 else "Besar")
t_ci   = stats.t.ppf(0.975, df=df_t)
diff   = mean1 - mean2
ci_lo  = diff - t_ci * se
ci_hi  = diff + t_ci * se

print(f"\nCohen's d = ({mean1:.4f} - {mean2:.4f}) / {sp:.4f} = {cohens_d:.4f} (Efek {efek})")
print(f"CI 95%    = {diff:.4f} +/- {t_ci:.4f}*{se:.4f} = [{ci_lo:.4f}, {ci_hi:.4f}]%")

# RINGKASAN

print(f"""
RINGKASAN HASIL
  Mean Jawa      : {mean1:.2f}%
  Mean Luar Jawa : {mean2:.2f}%
  Selisih        : {diff:.2f}%
  SE             : {se:.4f}
  t-hitung       : {t_hit:.4f}
  t-kritis       : {t_krit:.4f}
  p-value        : {p_hit:.6f}
  Cohen's d      : {cohens_d:.4f} (Efek {efek})
  CI 95%         : [{ci_lo:.2f}%, {ci_hi:.2f}%]
  Keputusan      : {keputusan}
""")

# VISUALISASI

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle(
    'A/B Testing: Capaian Akreditasi Puskesmas — Jawa vs Luar Jawa\n'
    'Sumber: Profil Kesehatan Indonesia 2023, Kemenkes RI (2024)',
    fontsize=12, fontweight='bold', y=0.98
)
clr = ['#2980B9', '#E67E22']

# Boxplot
ax = axes[0, 0]
bp = ax.boxplot([x1, x2], labels=['Jawa','Luar Jawa'], patch_artist=True,
                medianprops=dict(color='black', linewidth=2))
for patch, c in zip(bp['boxes'], clr):
    patch.set_facecolor(c); patch.set_alpha(0.75)
ax.axhline(mean1, color=clr[0], ls='--', alpha=0.5, label=f'Mean Jawa={mean1:.1f}%')
ax.axhline(mean2, color=clr[1], ls='--', alpha=0.5, label=f'Mean Luar Jawa={mean2:.1f}%')
ax.set_title('Boxplot % Puskesmas Terakreditasi', fontweight='bold')
ax.set_ylabel('% Terakreditasi'); ax.legend(fontsize=8); ax.grid(alpha=0.3)

# Histogram
ax = axes[0, 1]
ax.hist(x1, bins=6, color=clr[0], alpha=0.65, label=f'Jawa (μ={mean1:.1f}%)', edgecolor='white')
ax.hist(x2, bins=10, color=clr[1], alpha=0.65, label=f'Luar Jawa (μ={mean2:.1f}%)', edgecolor='white')
ax.axvline(mean1, color=clr[0], ls='--', lw=2)
ax.axvline(mean2, color=clr[1], ls='--', lw=2)
ax.set_title('Distribusi % Puskesmas Terakreditasi', fontweight='bold')
ax.set_xlabel('% Terakreditasi'); ax.set_ylabel('Frekuensi Provinsi')
ax.legend(); ax.grid(alpha=0.3)

# Distribusi t & daerah penolakan
ax = axes[1, 0]
xr = np.linspace(-4, max(t_hit+1, 5), 500)
yt = stats.t.pdf(xr, df=df_t)
ax.plot(xr, yt, 'navy', lw=2, label='Distribusi t')
ax.fill_between(xr, yt, where=(xr >= t_krit), color='red', alpha=0.3, label='Daerah Tolak H0')
ax.axvline(t_krit, color='red',    ls='--', lw=2,   label=f't-kritis={t_krit:.3f}')
ax.axvline(t_hit,  color='orange', ls='-',  lw=2.5, label=f't-hitung={t_hit:.3f}')
ax.set_title(f'Distribusi t (df={df_t}) & Daerah Penolakan H0', fontweight='bold')
ax.set_xlabel('Nilai t'); ax.set_ylabel('Densitas')
ax.legend(fontsize=8); ax.grid(alpha=0.3)

# Bar chart per pulau
ax = axes[1, 1]
df['Pulau'] = df['Provinsi'].map({'Aceh':'Sumatera','Sumatera Utara':'Sumatera','Sumatera Barat':'Sumatera','Riau':'Sumatera','Jambi':'Sumatera','Sumatera Selatan':'Sumatera','Bengkulu':'Sumatera','Lampung':'Sumatera','Kep. Bangka Belitung':'Sumatera','Kep. Riau':'Sumatera','DKI Jakarta':'Jawa','Jawa Barat':'Jawa','Jawa Tengah':'Jawa','DI Yogyakarta':'Jawa','Jawa Timur':'Jawa','Banten':'Jawa','Bali':'Bali-Nusra','NTB':'Bali-Nusra','NTT':'Bali-Nusra','Kalimantan Barat':'Kalimantan','Kalimantan Tengah':'Kalimantan','Kalimantan Selatan':'Kalimantan','Kalimantan Timur':'Kalimantan','Kalimantan Utara':'Kalimantan','Sulawesi Utara':'Sulawesi','Sulawesi Tengah':'Sulawesi','Sulawesi Selatan':'Sulawesi','Sulawesi Tenggara':'Sulawesi','Gorontalo':'Sulawesi','Sulawesi Barat':'Sulawesi','Maluku':'Maluku-Papua','Maluku Utara':'Maluku-Papua','Papua Barat':'Maluku-Papua','Papua':'Maluku-Papua'})
pulau_mean = df.groupby('Pulau')['Pct_Akreditasi'].mean().sort_values()
colors_bar = ['#2980B9' if p == 'Jawa' else '#E67E22' for p in pulau_mean.index]
bars = ax.barh(pulau_mean.index, pulau_mean.values, color=colors_bar, alpha=0.8, edgecolor='white')
for bar, val in zip(bars, pulau_mean.values):
    ax.text(val - 1.5, bar.get_y() + bar.get_height()/2,
            f'{val:.1f}%', va='center', ha='right', fontsize=9, fontweight='bold', color='white')
ax.axvline(mean1, color=clr[0], ls='--', lw=1.5, label=f'Mean Jawa={mean1:.1f}%')
ax.axvline(mean2, color=clr[1], ls='--', lw=1.5, label=f'Mean Luar Jawa={mean2:.1f}%')
ax.set_title('Rata-rata % Akreditasi per Kepulauan', fontweight='bold')
ax.set_xlabel('% Puskesmas Terakreditasi')
ax.legend(fontsize=8); ax.grid(alpha=0.3, axis='x')
ax.set_xlim(0, 110)

fig.text(0.5, 0.01,
    f"t-hitung={t_hit:.3f} > t-kritis={t_krit:.3f}, p={p_hit:.4f} < 0.05 → {keputusan} | "
    f"Cohen's d={cohens_d:.3f} (Efek {efek}) | Selisih={diff:.2f}%",
    ha='center', fontsize=9, style='italic',
    bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

plt.tight_layout(rect=[0, 0.04, 1, 0.96])
plt.savefig('visualisasi_akreditasi_puskesmas.png', dpi=150, bbox_inches='tight')
plt.close()
print("File tersimpan: visualisasi_akreditasi_puskesmas.png")
print("File tersimpan: dataset_akreditasi_puskesmas_kemenkes2023.csv")