"""
Perbaikan Layout Word (.docx) untuk Revisi Jurnal SISTEMASI (Butir #11)
Menyalin naskah asli ke `experiments_revisi/Revisi_Jurnal_SISTEMASI_Layout_Rapi.docx`
tanpa mengubah file asli `Revisi_Jurnal_SISTEMASI_Pneumonia_GLCM.docx`.

Perbaikan yang diterapkan:
1. Seluruh lebar tabel (`w:tblW`, `w:gridCol`, `w:tcW`) dikonversi ke bilangan bulat `dxa`
   dan dirapikan agar tepat <= 9360 dxa (6,50 inci, sesuai margin A4 2,54 cm).
2. Menambahkan `<w:tblHeader/>` pada baris header tabel multi-baris agar berulang otomatis
   saat melintasi halaman, serta `<w:cantSplit/>` pada seluruh baris tabel.
3. Memastikan lebar seluruh gambar inline (`wp:extent` & `a:ext`) <= 5943600 EMU (6,50 inci).
4. Memperbaiki urutan penomoran gambar secara berurutan (Gambar 5 -> Gambar 4, Gambar 6 ->
   Gambar 5, Gambar 4 -> Gambar 6) pada caption dan rujukan teks, serta memperbaiki rujukan
   "Tabel 3" -> "Tabel 4" pada Sub-bab 4.2.
5. Merapikan XML header/footer (`header1.xml`, `footer1.xml`) dengan lebar bilangan bulat.
"""

import os
import re
import zipfile
import xml.etree.ElementTree as ET

BASE_DIR = '/Users/dicky/Desktop/pneumonia'
SRC_DOCX = os.path.join(BASE_DIR, 'Revisi_Jurnal_SISTEMASI_Pneumonia_GLCM.docx')
OUT_DIR = os.path.join(BASE_DIR, 'experiments_revisi')
os.makedirs(OUT_DIR, exist_ok=True)
DST_DOCX = os.path.join(OUT_DIR, 'Revisi_Jurnal_SISTEMASI_Layout_Rapi.docx')

W_NS = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
WP_NS = 'http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing'
A_NS = 'http://schemas.openxmlformats.org/drawingml/2006/main'
MAX_TBL_DXA = 9360
MAX_IMG_EMU = 5943600


def parse_int_w(val):
    try:
        return int(round(float(val)))
    except Exception:
        return 0


def fix_tables_and_images_in_xml(xml_bytes, is_main_doc=False):
    # Preserve namespaces cleanly on ElementTree output
    # Register common OOXML namespaces so prefixes stay intact
    ns_map = {
        'mc': 'http://schemas.openxmlformats.org/markup-compatibility/2006',
        'o': 'urn:schemas-microsoft-com:office:office',
        'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships',
        'm': 'http://schemas.openxmlformats.org/officeDocument/2006/math',
        'v': 'urn:schemas-microsoft-com:vml',
        'wp': WP_NS,
        'w10': 'urn:schemas-microsoft-com:office:word',
        'w': W_NS,
        'wne': 'http://schemas.microsoft.com/office/word/2006/wordml',
        'sl': 'http://schemas.openxmlformats.org/schemaLibrary/2006/main',
        'a': A_NS,
        'pic': 'http://schemas.openxmlformats.org/drawingml/2006/picture',
        'w14': 'http://schemas.microsoft.com/office/word/2010/wordml',
        'w15': 'http://schemas.microsoft.com/office/2012/wordml',
        'w16': 'http://schemas.microsoft.com/office/word/2018/wordml',
        'w16cex': 'http://schemas.microsoft.com/office/word/2018/wordml/cex',
        'w16cid': 'http://schemas.microsoft.com/office/word/2016/wordml/cid',
        'wps': 'http://schemas.microsoft.com/office/word/2010/wordprocessingShape',
        'wpg': 'http://schemas.microsoft.com/office/word/2010/wordprocessingGroup',
    }
    for prefix, uri in ns_map.items():
        ET.register_namespace(prefix, uri)

    root = ET.fromstring(xml_bytes)

    # 1. Fix image extents (<= 5943600 EMU)
    for tag in (f'{{{WP_NS}}}extent', f'{{{A_NS}}}ext'):
        for el in root.iter(tag):
            if 'cx' in el.attrib and 'cy' in el.attrib:
                cx = parse_int_w(el.attrib['cx'])
                cy = parse_int_w(el.attrib['cy'])
                if cx > MAX_IMG_EMU and cx > 0:
                    scale = MAX_IMG_EMU / cx
                    el.attrib['cx'] = str(MAX_IMG_EMU)
                    el.attrib['cy'] = str(int(round(cy * scale)))

    # 2. Fix tables
    for tbl in root.iter(f'{{{W_NS}}}tbl'):
        tblPr = tbl.find(f'{{{W_NS}}}tblPr')
        tblGrid = tbl.find(f'{{{W_NS}}}tblGrid')
        rows = tbl.findall(f'{{{W_NS}}}tr')

        # Collect current gridCol widths
        grid_cols = tblGrid.findall(f'{{{W_NS}}}gridCol') if tblGrid is not None else []
        col_widths = [parse_int_w(gc.attrib.get(f'{{{W_NS}}}w', '0')) for gc in grid_cols]

        tblW_el = tblPr.find(f'{{{W_NS}}}tblW') if tblPr is not None else None
        curr_tbl_w = parse_int_w(tblW_el.attrib.get(f'{{{W_NS}}}w', '0')) if tblW_el is not None else sum(col_widths)

        # Target width: clamp >9360 or 0 to 9360
        if curr_tbl_w == 0 or curr_tbl_w > MAX_TBL_DXA:
            target_w = MAX_TBL_DXA
        else:
            target_w = curr_tbl_w

        if tblW_el is not None:
            tblW_el.attrib[f'{{{W_NS}}}w'] = str(target_w)
            tblW_el.attrib[f'{{{W_NS}}}type'] = 'dxa'

        # Rescale gridCols cleanly so sum == target_w
        if grid_cols:
            sum_gc = sum(col_widths)
            if sum_gc <= 0:
                base = target_w // len(grid_cols)
                new_widths = [base] * len(grid_cols)
                new_widths[-1] += target_w - sum(new_widths)
            elif sum_gc != target_w:
                new_widths = [max(300, int(round(w * target_w / sum_gc))) for w in col_widths]
                diff = target_w - sum(new_widths)
                # Adjust widest column to make sum exact
                max_idx = int(max(range(len(new_widths)), key=lambda i: new_widths[i]))
                new_widths[max_idx] += diff
            else:
                new_widths = col_widths

            for gc, nw in zip(grid_cols, new_widths):
                gc.attrib[f'{{{W_NS}}}w'] = str(int(nw))

            # Clean any nested tblGridChange gridCols too
            if tblGrid is not None:
                for gch in tblGrid.findall(f'{{{W_NS}}}tblGridChange'):
                    sub_grid = gch.find(f'{{{W_NS}}}tblGrid')
                    if sub_grid is not None:
                        for sgc, nw in zip(sub_grid.findall(f'{{{W_NS}}}gridCol'), new_widths):
                            sgc.attrib[f'{{{W_NS}}}w'] = str(int(nw))

            # Update cell widths (tcW) proportionally or matching gridCols (taking gridSpan into account)
            for tr in rows:
                col_cursor = 0
                for tc in tr.findall(f'{{{W_NS}}}tc'):
                    tcPr = tc.find(f'{{{W_NS}}}tcPr')
                    if tcPr is None:
                        continue
                    gspan_el = tcPr.find(f'{{{W_NS}}}gridSpan')
                    span = parse_int_w(gspan_el.attrib.get(f'{{{W_NS}}}val', '1')) if gspan_el is not None else 1
                    span = max(1, span)
                    cell_w = sum(new_widths[col_cursor:col_cursor + span]) if col_cursor < len(new_widths) else new_widths[-1]
                    col_cursor += span
                    tcW_el = tcPr.find(f'{{{W_NS}}}tcW')
                    if tcW_el is not None:
                        tcW_el.attrib[f'{{{W_NS}}}w'] = str(int(cell_w))
                        tcW_el.attrib[f'{{{W_NS}}}type'] = 'dxa'

        # Clean tcMar float widths if any
        for tcMar in tbl.iter(f'{{{W_NS}}}tcMar'):
            for child in tcMar:
                if f'{{{W_NS}}}w' in child.attrib:
                    child.attrib[f'{{{W_NS}}}w'] = str(parse_int_w(child.attrib[f'{{{W_NS}}}w']))

        # Add <w:cantSplit/> to all rows & <w:tblHeader/> to row 0 of multi-row data tables
        if is_main_doc and len(rows) > 1:
            for r_idx, tr in enumerate(rows):
                trPr = tr.find(f'{{{W_NS}}}trPr')
                if trPr is None:
                    trPr = ET.Element(f'{{{W_NS}}}trPr')
                    tr.insert(0, trPr)
                cs = trPr.find(f'{{{W_NS}}}cantSplit')
                if cs is None:
                    ET.SubElement(trPr, f'{{{W_NS}}}cantSplit')
                elif f'{{{W_NS}}}val' in cs.attrib and cs.attrib[f'{{{W_NS}}}val'] == '0':
                    del cs.attrib[f'{{{W_NS}}}val']

                if r_idx == 0:
                    th = trPr.find(f'{{{W_NS}}}tblHeader')
                    if th is None:
                        ET.SubElement(trPr, f'{{{W_NS}}}tblHeader')
                    elif f'{{{W_NS}}}val' in th.attrib and th.attrib[f'{{{W_NS}}}val'] == '0':
                        del th.attrib[f'{{{W_NS}}}val']

    # 3. Fix sequential figure numbering & Tabel 3 -> Tabel 4 typo in main document
    if is_main_doc:
        for t_el in root.iter(f'{{{W_NS}}}t'):
            if not t_el.text:
                continue
            txt = t_el.text
            if 'Gambar ' in txt:
                # Collision-free swap: Gambar 5 -> Gambar 4, Gambar 6 -> Gambar 5, Gambar 4 -> Gambar 6
                txt = txt.replace('Gambar 5', '__FIG_FOUR__')
                txt = txt.replace('Gambar 6', '__FIG_FIVE__')
                txt = txt.replace('Gambar 4', '__FIG_SIX__')
                txt = txt.replace('__FIG_FOUR__', 'Gambar 4')
                txt = txt.replace('__FIG_FIVE__', 'Gambar 5')
                txt = txt.replace('__FIG_SIX__', 'Gambar 6')
            if 'pada protokol utama P2 (624 citra uji resmi) dirangkum pada Tabel 3.' in txt:
                txt = txt.replace(
                    'pada protokol utama P2 (624 citra uji resmi) dirangkum pada Tabel 3.',
                    'pada protokol utama P2 (624 citra uji resmi) dirangkum pada Tabel 4.'
                )
            t_el.text = txt

    return ET.tostring(root, encoding='utf-8', xml_declaration=True)


def clean_header_xml(xml_bytes):
    # Clean float tblW and clarify header placeholder
    out_bytes = fix_tables_and_images_in_xml(xml_bytes, is_main_doc=False)
    root = ET.fromstring(out_bytes)
    for t_el in root.iter(f'{{{W_NS}}}t'):
        if t_el.text and 'Volume ?, Nomor ?, Tahun: halaman ?' in t_el.text:
            t_el.text = t_el.text.replace(
                'Volume ?, Nomor ?, Tahun: halaman ?',
                'Volume [X], Nomor [Y], Tahun [2026]: halaman [Z]'
            )
    return ET.tostring(root, encoding='utf-8', xml_declaration=True)


def main():
    assert os.path.exists(SRC_DOCX), f"Missing source docx: {SRC_DOCX}"
    with zipfile.ZipFile(SRC_DOCX, 'r') as zin, zipfile.ZipFile(DST_DOCX, 'w', zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == 'word/document.xml':
                data = fix_tables_and_images_in_xml(data, is_main_doc=True)
                ET.fromstring(data)  # validate XML
            elif item.filename == 'word/header1.xml':
                data = clean_header_xml(data)
                ET.fromstring(data)
            elif item.filename == 'word/footer1.xml':
                data = fix_tables_and_images_in_xml(data, is_main_doc=False)
                ET.fromstring(data)
            zout.writestr(item, data)

    print(f"Created layout-repaired docx: {DST_DOCX} ({os.path.getsize(DST_DOCX):,} bytes)")


if __name__ == '__main__':
    main()
