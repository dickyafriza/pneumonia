"""
Penyelesaian 5 Butir Revisi Tambahan (B, C, D, E, F):
- B: Sinkronisasi jumlah pasien Tabel 2, Catatan Tabel 2, dan Sub-bab 4.1 agar
     identik eksak (2.704 + 959 - 545 = 3.118; 2.861 + 427 - 170 = 3.118; 2.650 + 468 = 3.118).
- C: Pembaruan Lampiran A (Tabel 21, 27 konfigurasi ablasi) dengan hasil terbaru
     bebas kebocoran (`c05_ablation_27_leakage_free.csv`).
- D: Penyisipan kurva ROC & Precision-Recall 300 DPI (`fig_e5_roc_pr_curves.png`)
     langsung ke naskah Word sebagai Gambar 6, dan penggeseran PFI menjadi Gambar 7.
- E: Komputasi & pelaporan 95% Confidence Interval (t-CI 10-split & Bootstrap 1.000x
     tingkat citra + kluster pasien) untuk perbandingan P1, P2, dan P3.
- F: Koreksi salah ketik inkonsistensi konfigurasi SVM pada Sub-bab 3.3
     ("SVM RBF C=1,0" -> "SVM Linear C=1,0" sesuai `src/pipelines.py` dan Tabel 4).

Semua perubahan diterapkan pada salinan `experiments_revisi/Revisi_Jurnal_SISTEMASI_Layout_Rapi.docx`
serta mengemas ulang `experiments_revisi/Supplementary_Materials_Revisi_Lengkap.zip`.
"""

import os
import copy
import time
import zipfile
import warnings
import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats
import xml.etree.ElementTree as ET

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
)

warnings.filterwarnings('ignore')

BASE_DIR = '/Users/dicky/Desktop/pneumonia'
OUT_DIR = os.path.join(BASE_DIR, 'experiments_revisi')
DOCX_PATH = os.path.join(OUT_DIR, 'Revisi_Jurnal_SISTEMASI_Layout_Rapi.docx')
FEAT_COLS = ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation', 'asm']

W_NS = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
WP_NS = 'http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing'
A_NS = 'http://schemas.openxmlformats.org/drawingml/2006/main'
PIC_NS = 'http://schemas.openxmlformats.org/drawingml/2006/picture'
R_NS = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'


def make_p1_split(df, seed):
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    tv_idx, te_idx = next(sss1.split(df, df['label']))
    return tv_idx, te_idx


def make_p3_split(df, seed):
    pat_df = df.groupby('patient_id', as_index=False)['label'].max()
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    tv_p, te_p = next(sss1.split(pat_df, pat_df['label']))
    tv_pids = set(pat_df.iloc[tv_p]['patient_id'])
    te_pids = set(pat_df.iloc[te_p]['patient_id'])
    return np.where(df['patient_id'].isin(tv_pids))[0], np.where(df['patient_id'].isin(te_pids))[0]


def build_models():
    svm = Pipeline([('s', StandardScaler()), ('m', SVC(C=100, kernel='rbf', cache_size=300, probability=True, random_state=42))])
    rf = Pipeline([('s', StandardScaler()), ('m', RandomForestClassifier(n_estimators=300, max_depth=None, min_samples_leaf=2, random_state=42, n_jobs=-1))])
    knn = Pipeline([('s', StandardScaler()), ('m', KNeighborsClassifier(n_neighbors=11))])
    voting = VotingClassifier([('svm', svm), ('rf', rf), ('knn', knn)], voting='soft')
    return [('SVM Tuned (RBF, C=100)', svm), ('Soft Voting Ensemble', voting)]


def calc_all(y_t, y_p, y_pr):
    tn, fp, fn, tp = confusion_matrix(y_t, y_p, labels=[0, 1]).ravel()
    acc = (tp + tn) / len(y_t) * 100.0
    prec = tp / (tp + fp) * 100.0 if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) * 100.0 if (tp + fn) > 0 else 0.0
    spe = tn / (tn + fp) * 100.0 if (tn + fp) > 0 else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) * 100.0 if (2 * tp + fp + fn) > 0 else 0.0
    bal = (rec + spe) / 2.0
    mcc = float(matthews_corrcoef(y_t, y_p))
    auc = float(roc_auc_score(y_t, y_pr))
    ap = float(average_precision_score(y_t, y_pr))
    return acc, prec, rec, spe, f1, bal, mcc, auc, ap


def bootstrap_ci(y_t, y_p, y_pr, pids, scheme='image', n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y_t)
    unique_pids = np.unique(pids)
    pid_map = {pid: np.where(pids == pid)[0] for pid in unique_pids}
    res = {k: [] for k in ['Acc', 'Prec', 'Rec', 'Spe', 'F1', 'BalAcc', 'MCC', 'ROC_AUC', 'PR_AUC']}
    for _ in range(n_boot):
        if scheme == 'image':
            idx = rng.integers(0, n, size=n)
        else:
            sampled_p = rng.choice(unique_pids, size=len(unique_pids), replace=True)
            idx = np.concatenate([pid_map[p] for p in sampled_p])
        yt_b, yp_b, ypr_b = y_t[idx], y_p[idx], y_pr[idx]
        if len(np.unique(yt_b)) < 2:
            continue
        acc, prec, rec, spe, f1, bal, mcc, auc, ap = calc_all(yt_b, yp_b, ypr_b)
        res['Acc'].append(acc); res['Prec'].append(prec); res['Rec'].append(rec)
        res['Spe'].append(spe); res['F1'].append(f1); res['BalAcc'].append(bal)
        res['MCC'].append(mcc); res['ROC_AUC'].append(auc); res['PR_AUC'].append(ap)
    return res


def compute_item_e_csv():
    print("\n=== [Item E] Menghitung 95% Confidence Interval Lintas P1, P2, P3 ===")
    t0 = time.time()
    df = pd.read_csv(os.path.join(OUT_DIR, 'glcm_features_150x150.csv'))
    e3_det = pd.read_csv(os.path.join(OUT_DIR, 'e3_10split_p1_p3_detail.csv'))

    rows = []
    # 1. 10-split t-CI for P1 and P3
    t_crit = float(stats.t.ppf(0.975, df=9))
    for proto_lbl in ['P1 (Acak Citra 70:10:20)', 'P3 (Ketat Pasien 70:15:15)']:
        for mname in ['SVM Tuned (RBF, C=100)', 'Soft Voting Ensemble']:
            sub = e3_det[(e3_det['Protokol'] == proto_lbl) & (e3_det['Model'] == mname)]
            r = {'Protokol': proto_lbl, 'Model': mname, 'Metode_CI': '10-Split Mean ± SD & 95% t-CI (df=9)', 'N_Uji': int(sub['N_Test'].mean())}
            for col, out_k, dec in [
                ('Accuracy (%)', 'Acc (%)', 2),
                ('Recall/Sen (%)', 'Sensitivity (%)', 2),
                ('Specificity (%)', 'Specificity (%)', 2),
                ('F1-Score (%)', 'F1-Score (%)', 2),
                ('Balanced Accuracy (%)', 'Balanced Acc (%)', 2),
                ('MCC', 'MCC', 4),
                ('ROC-AUC', 'ROC-AUC', 4),
            ]:
                vals = sub[col].values
                mu, sd = float(vals.mean()), float(vals.std(ddof=1))
                half = t_crit * sd / np.sqrt(len(vals))
                r[out_k] = f"{mu:.{dec}f} ± {sd:.{dec}f} [95% CI: {mu-half:.{dec}f}, {mu+half:.{dec}f}]"
            rows.append(r)

    # 2. Image-Level & Patient-Cluster Bootstrap 95% CI for P1(seed=42), P2(Official), P3(seed=42)
    X_all = df[FEAT_COLS].values
    y_all = df['label'].values
    pids_all = df['patient_id'].values

    tv1, te1 = make_p1_split(df, 42)
    tv2 = np.where(df['split'].isin(['train', 'val']))[0]
    te2 = np.where(df['split'] == 'test')[0]
    tv3, te3 = make_p3_split(df, 42)

    for proto_lbl, tr_i, te_i in [
        ('P1 (Acak Citra, seed=42)', tv1, te1),
        ('P2 (Resmi Kaggle, N=624)', tv2, te2),
        ('P3 (Ketat Pasien, seed=42)', tv3, te3),
    ]:
        for mname, clf in build_models():
            clf.fit(X_all[tr_i], y_all[tr_i])
            yp = clf.predict(X_all[te_i])
            ypr = clf.predict_proba(X_all[te_i])[:, 1]
            yt = y_all[te_i]
            pt = calc_all(yt, yp, ypr)
            pt_map = {'Acc': pt[0], 'Prec': pt[1], 'Rec': pt[2], 'Spe': pt[3], 'F1': pt[4], 'BalAcc': pt[5], 'MCC': pt[6], 'ROC_AUC': pt[7]}

            for b_scheme, b_lbl in [('image', 'Bootstrap 1000x Image-Level 95% CI'), ('cluster', 'Bootstrap 1000x Patient-Cluster 95% CI')]:
                b_res = bootstrap_ci(yt, yp, ypr, pids_all[te_i], scheme=b_scheme, n_boot=1000, seed=42)
                r = {'Protokol': proto_lbl, 'Model': mname, 'Metode_CI': b_lbl, 'N_Uji': len(te_i)}
                for k_in, k_out, dec in [
                    ('Acc', 'Acc (%)', 2),
                    ('Rec', 'Sensitivity (%)', 2),
                    ('Spe', 'Specificity (%)', 2),
                    ('F1', 'F1-Score (%)', 2),
                    ('BalAcc', 'Balanced Acc (%)', 2),
                    ('MCC', 'MCC', 4),
                    ('ROC_AUC', 'ROC-AUC', 4),
                ]:
                    lo, hi = np.percentile(b_res[k_in], [2.5, 97.5])
                    r[k_out] = f"{pt_map[k_in]:.{dec}f} [95% CI: {lo:.{dec}f}, {hi:.{dec}f}]"
                rows.append(r)

    df_ci = pd.DataFrame(rows)
    out_csv = os.path.join(OUT_DIR, 'e_p1_p2_p3_95ci_comparison.csv')
    df_ci.to_csv(out_csv, index=False)
    print(f"Saved P1/P2/P3 95% CI table -> {out_csv} ({len(df_ci)} rows) in {time.time()-t0:.2f}s")
    print(df_ci[df_ci['Model'] == 'Soft Voting Ensemble'][['Protokol', 'Metode_CI', 'Acc (%)', 'F1-Score (%)', 'MCC']].to_string(index=False))
    return df_ci


def set_cell_text(tc, new_text):
    """Ganti seluruh teks dalam sel <w:tc> dengan mempertahankan styling run/paragraf pertama."""
    p = tc.find(f'{{{W_NS}}}p')
    if p is None:
        return
    t_elems = p.findall(f'.//{{{W_NS}}}t')
    if t_elems:
        t_elems[0].text = str(new_text)
        for extra in t_elems[1:]:
            extra.text = ''
    else:
        r = ET.SubElement(p, f'{{{W_NS}}}r')
        t = ET.SubElement(r, f'{{{W_NS}}}t')
        t.text = str(new_text)


def set_paragraph_text(p, new_text):
    t_elems = p.findall(f'.//{{{W_NS}}}t')
    if t_elems:
        t_elems[0].text = str(new_text)
        for extra in t_elems[1:]:
            extra.text = ''


def patch_docx(df_ci):
    print("\n=== [Items B, C, D, E, F] Memperbarui Revisi_Jurnal_SISTEMASI_Layout_Rapi.docx ===")
    ns_map = {
        'mc': 'http://schemas.openxmlformats.org/markup-compatibility/2006',
        'o': 'urn:schemas-microsoft-com:office:office',
        'r': R_NS,
        'm': 'http://schemas.openxmlformats.org/officeDocument/2006/math',
        'v': 'urn:schemas-microsoft-com:vml',
        'wp': WP_NS,
        'w10': 'urn:schemas-microsoft-com:office:word',
        'w': W_NS,
        'wne': 'http://schemas.microsoft.com/office/word/2006/wordml',
        'sl': 'http://schemas.openxmlformats.org/schemaLibrary/2006/main',
        'a': A_NS,
        'pic': PIC_NS,
        'w14': 'http://schemas.microsoft.com/office/word/2010/wordml',
        'w15': 'http://schemas.microsoft.com/office/word/2012/wordml',
        'w16': 'http://schemas.microsoft.com/office/word/2018/wordml',
        'w16cex': 'http://schemas.microsoft.com/office/word/2018/wordml/cex',
        'w16cid': 'http://schemas.microsoft.com/office/word/2016/wordml/cid',
        'wps': 'http://schemas.microsoft.com/office/word/2010/wordprocessingShape',
        'wpg': 'http://schemas.microsoft.com/office/word/2010/wordprocessingGroup',
    }
    for k, v in ns_map.items():
        ET.register_namespace(k, v)

    roc_img_path = os.path.join(OUT_DIR, 'fig_e5_roc_pr_curves.png')
    im_w, im_h = Image.open(roc_img_path).size
    target_cx = 5943600  # 6.50 in (exact margin width)
    target_cy = int(round(target_cx * im_h / im_w))

    with zipfile.ZipFile(DOCX_PATH, 'r') as zin:
        items = {it.filename: zin.read(it.filename) for it in zin.infolist()}
        infolist = zin.infolist()

    doc_root = ET.fromstring(items['word/document.xml'])
    rels_root = ET.fromstring(items['word/_rels/document.xml.rels'])
    ct_root = ET.fromstring(items['[Content_Types].xml'])

    body = doc_root.find(f'{{{W_NS}}}body')
    tbls = doc_root.findall(f'.//{{{W_NS}}}tbl')

    # ------------------------------------------------------------------
    # ITEM B: Perbaiki jumlah pasien pada Tabel 2, Catatan Tabel 2, & 4.1
    # ------------------------------------------------------------------
    tbl2 = tbls[1]
    t2_rows = tbl2.findall(f'{{{W_NS}}}tr')
    # Row mapping in Tabel 2 (col 1=All, col 2=P2, col 3=P1, col 4=P3)
    t2_updates = {
        2: {3: 'Latih 2.704 / Uji 959'},
        3: {3: '646 pasien'},
        4: {3: '511 pasien (79,10% Pneu uji)'},
        5: {3: '34 pasien (10,86% Norm uji)'},
        6: {3: '545 pasien (56,83% uji)'},
        7: {2: '320 citra (51,28% uji)', 3: '727 citra (62,03% uji)'},
        8: {1: '30 grup (34 pasang) berkas identik'},
    }
    for r_i, col_map in t2_updates.items():
        tcs = t2_rows[r_i].findall(f'{{{W_NS}}}tc')
        for c_i, val in col_map.items():
            set_cell_text(tcs[c_i], val)

    # ------------------------------------------------------------------
    # ITEM C: Perbaiki Lampiran A (Tbl 21) dengan 27 baris terbaru dari c05
    # ------------------------------------------------------------------
    df_c05 = pd.read_csv(os.path.join(OUT_DIR, 'c05_ablation_27_leakage_free.csv'))
    assert len(df_c05) == 27
    tbl21 = tbls[20]
    t21_rows = tbl21.findall(f'{{{W_NS}}}tr')
    assert len(t21_rows) == 28, f"Expected 28 rows in Tbl 21, got {len(t21_rows)}"
    # Update header col 11 to Rank CV5 MCC
    set_cell_text(t21_rows[0].findall(f'{{{W_NS}}}tc')[11], 'Rank CV5 MCC')
    for idx_r, row_c05 in df_c05.iterrows():
        tcs = t21_rows[idx_r + 1].findall(f'{{{W_NS}}}tc')
        vals = [
            str(row_c05['Konfigurasi']),
            str(row_c05['Pra_Pengolahan']),
            str(int(row_c05['Ng'])),
            str(row_c05['Varian_Fitur']),
            str(int(row_c05['Dimensi'])),
            f"{row_c05['Val_Acc (%)']:.2f}",
            f"{row_c05['Val_F1 (%)']:.2f}",
            f"{row_c05['Val_Spe (%)']:.2f}",
            f"{row_c05['Test_Acc (%)']:.2f}",
            f"{row_c05['Test_F1 (%)']:.2f}",
            f"{row_c05['Test_Spe (%)']:.2f}",
            str(int(row_c05['Rank_CV5_MCC'])),
        ]
        for c_i, v in enumerate(vals):
            set_cell_text(tcs[c_i], v)

    # ------------------------------------------------------------------
    # ITEM E (Lampiran B table 6x6 = tbls[21]): lengkapi CI 95% P1, P2, P3
    # ------------------------------------------------------------------
    e3_sub = pd.read_csv(os.path.join(OUT_DIR, 'e3_subsampling_100x_full_metrics.csv'))
    p1_10split = df_ci[(df_ci['Protokol'] == 'P1 (Acak Citra 70:10:20)') & (df_ci['Model'] == 'Soft Voting Ensemble') & (df_ci['Metode_CI'].str.startswith('10-Split'))].iloc[0]
    p3_10split = df_ci[(df_ci['Protokol'] == 'P3 (Ketat Pasien 70:15:15)') & (df_ci['Model'] == 'Soft Voting Ensemble') & (df_ci['Metode_CI'].str.startswith('10-Split'))].iloc[0]
    p2_boot = df_ci[(df_ci['Protokol'] == 'P2 (Resmi Kaggle, N=624)') & (df_ci['Model'] == 'Soft Voting Ensemble') & (df_ci['Metode_CI'].str.contains('Patient-Cluster'))].iloc[0]

    p1_sub_row = e3_sub[e3_sub['Skema Subsampling'].str.contains('P1 Pooled')].iloc[0]
    p3_sub_row = e3_sub[e3_sub['Skema Subsampling'].str.contains('P3 Pooled')].iloc[0]

    def fmt_ci_short(s):
        # "87.20 ± 1.38 [95% CI: 86.22, 88.19]" -> "87.20 ± 1.38 (CI: 86.22–88.19)"
        return s.replace(' [95% CI: ', ' (95% CI: ').replace(', ', '–').replace(']', ')')

    tbl22 = tbls[21]
    t22_rows = tbl22.findall(f'{{{W_NS}}}tr')
    # Keep header row; update rows 1..5
    b_updates = [
        ['P1 (10-Split Acak) - Asli', '1.172', '72,95',
         f"{p1_10split['Acc (%)'].split(' [')[0]}", f"{p1_10split['F1-Score (%)'].split(' [')[0]}",
         f"Acc 95% CI: [{p1_10split['Acc (%)'].split('95% CI: ')[1]}; MCC 95% CI: [{p1_10split['MCC'].split('95% CI: ')[1]}"],
        ['P1 Subsampled (100x Pooled)', '624', '62,50',
         p1_sub_row['Accuracy (%)'].split(' [')[0], p1_sub_row['F1-Score (%)'].split(' [')[0],
         f"Acc 95% CI: [{p1_sub_row['Accuracy (%)'].split('[')[1]}; Spe: {p1_sub_row['Specificity (%)'].split(' [')[0]}"],
        ['P3 (10-Split Pasien) - Asli', '876', '70,25',
         f"{p3_10split['Acc (%)'].split(' [')[0]}", f"{p3_10split['F1-Score (%)'].split(' [')[0]}",
         f"Acc 95% CI: [{p3_10split['Acc (%)'].split('95% CI: ')[1]}; MCC 95% CI: [{p3_10split['MCC'].split('95% CI: ')[1]}"],
        ['P3 Subsampled (100x Pooled)', '592', '62,50',
         p3_sub_row['Accuracy (%)'].split(' [')[0], p3_sub_row['F1-Score (%)'].split(' [')[0],
         f"Acc 95% CI: [{p3_sub_row['Accuracy (%)'].split('[')[1]}; Spe: {p3_sub_row['Specificity (%)'].split(' [')[0]}"],
        ['P2 (Resmi Kaggle)', '624', '62,50',
         '79,17 (SVM 79,33)', '84,74 (SVM 84,62)',
         f"Cluster Boot Acc 95% CI: [{p2_boot['Acc (%)'].split('95% CI: ')[1]}; MCC 95% CI: [{p2_boot['MCC'].split('95% CI: ')[1]}"],
    ]
    for idx_u, row_vals in enumerate(b_updates):
        tcs = t22_rows[idx_u + 1].findall(f'{{{W_NS}}}tc')
        for c_i, val in enumerate(row_vals):
            set_cell_text(tcs[c_i], val)

    # ------------------------------------------------------------------
    # ITEM B + E + F + D text updates across paragraphs
    # ------------------------------------------------------------------
    # Gather P1/P2/P3 exact 95% CI strings for Section 4.1
    ci_sentence = (
        f" Pada evaluasi kestabilan 10 pengulangan split acak P1 dan split ketat pasien P3 beserta bootstrap kluster pasien 1.000× pada P2 (Soft Voting Ensemble), "
        f"selang kepercayaan 95% (95% CI) terukur secara berurutan: P1 meraih akurasi {fmt_ci_short(p1_10split['Acc (%)'])} dan F1 {fmt_ci_short(p1_10split['F1-Score (%)'])}; "
        f"P3 meraih akurasi {fmt_ci_short(p3_10split['Acc (%)'])} dan F1 {fmt_ci_short(p3_10split['F1-Score (%)'])}; "
        f"sedangkan P2 resmi (624 citra uji) meraih akurasi {fmt_ci_short(p2_boot['Acc (%)'])}, F1 {fmt_ci_short(p2_boot['F1-Score (%)'])}, serta MCC {fmt_ci_short(p2_boot['MCC'])}."
    )

    for p in doc_root.iter(f'{{{W_NS}}}p'):
        append_ci_to_end = False
        for t_el in p.findall(f'.//{{{W_NS}}}t'):
            if not t_el.text:
                continue
            txt = t_el.text

            # Item B & E: Section 4.1 paragraph (cek duluan sebelum Catatan Tabel 2 karena substringnya overlap)
            if 'mengidentifikasi 510 dari 593 pasien Pneumonia uji' in txt:
                txt = txt.replace(
                    '510 dari 593 pasien Pneumonia uji (86,00%) dan 115 dari 366 pasien Normal uji (31,42%) tumpang tindih dengan data latih (total 625 dari 959 pasien uji atau 65,17%), mencakup 92,15% citra uji yang berbagi identitas pasien',
                    '511 dari 646 pasien Pneumonia uji (79,10%) dan 34 dari 313 pasien Normal uji (10,86%) tumpang tindih dengan data latih (total 545 dari 959 pasien uji atau 56,83%; sehingga 2.704 + 959 − 545 = 3.118 pasien unik), mencakup 727 dari 1.172 citra uji (62,03%) yang berbagi identitas pasien'
                )
                append_ci_to_end = True
            # Item B: Catatan Tabel 2
            elif '86,00% pasien Pneumonia uji (510 dari 593) dan 31,42%' in txt:
                txt = txt.replace(
                    '86,00% pasien Pneumonia uji (510 dari 593) dan 31,42% pasien Normal uji (115 dari 366) tumpang tindih dengan data latih (total 625 dari 959 pasien uji atau 65,17%), mencakup 92,15% citra uji',
                    '79,10% pasien Pneumonia uji (511 dari 646) dan 10,86% pasien Normal uji (34 dari 313) tumpang tindih dengan data latih (total 545 dari 959 pasien uji atau 56,83%, memenuhi identitas himpunan 2.704 + 959 − 545 = 3.118 pasien unik), mencakup 727 dari 1.172 citra uji (62,03%)'
                )

            # Item F: SVM RBF C=1,0 -> SVM Linear C=1,0 in Section 3.3
            if 'SVM RBF C=1,0' in txt:
                txt = txt.replace('SVM RBF C=1,0', 'SVM Linear C=1,0')

            # Item D: Rename existing Gambar 6 (PFI) -> Gambar 7 before inserting new Gambar 6 (ROC/PR)
            if 'Gambar 6' in txt and ('Permutation Feature Importance' in txt or '(Gambar 6)' in txt):
                txt = txt.replace('Gambar 6', 'Gambar 7')

            # Item D: Add mention of Gambar 6 (ROC/PR) in Section 4.2 prose
            if 'Berdasarkan hasil evaluasi himpunan uji resmi P2 (Tabel 4)' in txt and 'Gambar 6' not in txt:
                txt = txt.replace(
                    'Berdasarkan hasil evaluasi himpunan uji resmi P2 (Tabel 4), di antara konfigurasi model',
                    'Berdasarkan hasil evaluasi himpunan uji resmi P2 (Tabel 4 dan kurva ROC/PR pada Gambar 6), di antara konfigurasi model'
                )

            t_el.text = txt

        if append_ci_to_end:
            non_empty_ts = [te_el for te_el in p.findall(f'.//{{{W_NS}}}t') if te_el.text]
            if non_empty_ts:
                non_empty_ts[-1].text = non_empty_ts[-1].text + ci_sentence

    # ------------------------------------------------------------------
    # ITEM D: Sisipkan Gambar 6 (Kurva ROC & Precision-Recall) setelah Gambar 5
    # ------------------------------------------------------------------
    # 1. Add media/image_roc_pr.png to zip items
    with open(roc_img_path, 'rb') as f:
        items['word/media/image_roc_pr.png'] = f.read()

    # 2. Register PNG in [Content_Types].xml if missing
    has_png_ct = any(
        el.attrib.get('Extension', '').lower() == 'png'
        for el in ct_root.findall('{http://schemas.openxmlformats.org/package/2006/content-types}Default')
    )
    if not has_png_ct:
        ET.SubElement(ct_root, '{http://schemas.openxmlformats.org/package/2006/content-types}Default', {'Extension': 'png', 'ContentType': 'image/png'})

    # 3. Add Relationship in document.xml.rels
    existing_rids = [el.attrib['Id'] for el in rels_root]
    new_rid = 'rIdRocPr'
    idx_rid = 100
    while new_rid in existing_rids:
        idx_rid += 1
        new_rid = f'rId{idx_rid}'
    ET.SubElement(
        rels_root,
        '{http://schemas.openxmlformats.org/package/2006/relationships}Relationship',
        {
            'Id': new_rid,
            'Type': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships/image',
            'Target': 'media/image_roc_pr.png',
        },
    )

    # 4. Find Gambar 5 drawing (Body 116) & caption (Body 117) dynamically
    idx_cap5 = None
    idx_draw5 = None
    for idx_b, ch in enumerate(list(body)):
        txt = ''.join(t.text or '' for t in ch.findall(f'.//{{{W_NS}}}t'))
        if txt.strip().startswith('Gambar 5 '):
            idx_cap5 = idx_b
            # drawing paragraph is right above caption
            if idx_b > 0 and body[idx_b - 1].find(f'.//{{{WP_NS}}}inline') is not None:
                idx_draw5 = idx_b - 1
            break
    assert idx_cap5 is not None and idx_draw5 is not None, "Could not locate Gambar 5 drawing & caption"

    max_docpr_id = max(
        (int(el.attrib.get('id', '0')) for el in doc_root.iter(f'{{{WP_NS}}}docPr') if el.attrib.get('id', '0').isdigit()),
        default=10
    )

    p_draw6 = copy.deepcopy(body[idx_draw5])
    docpr6 = p_draw6.find(f'.//{{{WP_NS}}}docPr')
    if docpr6 is not None:
        docpr6.attrib['id'] = str(max_docpr_id + 1)
        docpr6.attrib['name'] = 'image_roc_pr.png'
        docpr6.attrib['descr'] = 'Gambar 6 Kurva ROC dan Precision-Recall Antar-Model pada Uji Resmi P2'
    cnv6 = p_draw6.find(f'.//{{{PIC_NS}}}cNvPr')
    if cnv6 is not None:
        cnv6.attrib['name'] = 'image_roc_pr.png'
        cnv6.attrib['descr'] = 'Gambar 6 Kurva ROC dan Precision-Recall Antar-Model pada Uji Resmi P2'
    blip6 = p_draw6.find(f'.//{{{A_NS}}}blip')
    if blip6 is not None:
        blip6.attrib[f'{{{R_NS}}}embed'] = new_rid
    for ext_tag in (f'{{{WP_NS}}}extent', f'{{{A_NS}}}ext'):
        el = p_draw6.find(f'.//{ext_tag}')
        if el is not None:
            el.attrib['cx'] = str(target_cx)
            el.attrib['cy'] = str(target_cy)

    p_cap6 = copy.deepcopy(body[idx_cap5])
    set_paragraph_text(
        p_cap6,
        'Gambar 6 Kurva Receiver Operating Characteristic (ROC) dan Precision-Recall (PR) Antar-Model pada Data Uji Resmi P2 (624 Citra)'
    )

    # Insert p_draw6 and p_cap6 right after Gambar 5 caption
    body.insert(idx_cap5 + 1, p_draw6)
    body.insert(idx_cap5 + 2, p_cap6)

    # Serialize & validate XML
    items['word/document.xml'] = ET.tostring(doc_root, encoding='utf-8', xml_declaration=True)
    items['word/_rels/document.xml.rels'] = ET.tostring(rels_root, encoding='utf-8', xml_declaration=True)
    items['[Content_Types].xml'] = ET.tostring(ct_root, encoding='utf-8', xml_declaration=True)

    for xml_k in ['word/document.xml', 'word/_rels/document.xml.rels', '[Content_Types].xml']:
        ET.fromstring(items[xml_k])

    with zipfile.ZipFile(DOCX_PATH, 'w', zipfile.ZIP_DEFLATED) as zout:
        written = set()
        for it in infolist:
            zout.writestr(it, items[it.filename])
            written.add(it.filename)
        for fname, data in items.items():
            if fname not in written:
                zout.writestr(fname, data)

    print(f"Updated {DOCX_PATH} ({os.path.getsize(DOCX_PATH):,} bytes) with Items B, C, D, E, F!")


def update_zip():
    zip_out = os.path.join(OUT_DIR, 'Supplementary_Materials_Revisi_Lengkap.zip')
    orig_zip = os.path.join(BASE_DIR, 'Supplementary_Materials.zip')
    with zipfile.ZipFile(zip_out, 'w', zipfile.ZIP_DEFLATED) as zout:
        if os.path.exists(orig_zip):
            with zipfile.ZipFile(orig_zip, 'r') as zin:
                for it in zin.infolist():
                    zout.writestr(f"original/{it.filename}", zin.read(it.filename))
        for fn in sorted(os.listdir(OUT_DIR)):
            if fn.endswith(('.csv', '.png', '.docx')):
                zout.write(os.path.join(OUT_DIR, fn), arcname=f"revisi_experiments/{fn}")
        for script in ['run_revisi_experiments.py', 'run_checklist_experiments.py', 'fix_docx_layout.py', 'run_fix_bcdef.py', 'app.py']:
            sp = os.path.join(BASE_DIR, script)
            if os.path.exists(sp):
                zout.write(sp, arcname=f"code/{script}")
    print(f"Repacked {zip_out} ({os.path.getsize(zip_out)/1024/1024:.2f} MB)")


def main():
    csv_ci = os.path.join(OUT_DIR, 'e_p1_p2_p3_95ci_comparison.csv')
    if os.path.exists(csv_ci):
        df_ci = pd.read_csv(csv_ci)
    else:
        df_ci = compute_item_e_csv()
    patch_docx(df_ci)
    update_zip()


if __name__ == '__main__':
    main()
