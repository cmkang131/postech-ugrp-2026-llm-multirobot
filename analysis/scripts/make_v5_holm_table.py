#!/usr/bin/env python3
"""Generate Appendix A longtable (all tests) from data_v5/stats_v5_all.csv.
Usage: python3 make_v5_holm_table.py [out.tex] [--plain-g]   (v6 paper: holm_table_v6.tex --plain-g)"""
import sys
import csv, re
rows = list(csv.DictReader(open('data_v5/stats_v5_all.csv')))
def fp(x):
    v = float(x)
    if v >= 0.001: return f"{v:.4f}" if v < 0.9995 else "1.000"
    m, e = f"{v:.2e}".split('e'); return f"${m}{{\\times}}10^{{{int(e)}}}$"
def esc(s):
    s = s.replace('\\', '').replace('_', r'\_').replace('&', r'\&').replace('%', r'\%')
    s = s.replace('>=', r'$\ge$').replace('<', r'$<$').replace('>', r'$>$')
    s = re.sub(r'med=([0-9.]+)\(n=(\d+)\)', lambda m: f"{float(m.group(1)):g}", s)
    for a, b in [('Bolt 4B roi3v2 ', 'Bolt '), ('Super 12-robot ', ''), ('Bolt h12 ', ''), ('N12 NIM ', 'NIM '),
                 ('N12 16k Super ', ''), ('N12 PROVIDER DRIFT: ', 'drift: '), ('N12 OR ', 'OR '),
                 ('Ultra 550B roi3v2 ', 'Ultra '), ('GLM-5.3-Flash roi3v2 ', 'GLM '), ('GLM-5.3-Flash ', 'GLM '),
                 ('Ultra 550B ', 'Ultra '), ('Bolt 4B ', 'Bolt '), (' makespan', ''), ('(unique 42)', '(uniq.42)')]:
        s = s.replace(a, b)
    return s
out = []
fam_prev = None
for r in rows:
    fam = r['family']
    if fam != fam_prev and fam_prev is not None: out.append(r'\midrule')
    famcell = esc(fam).replace(r'\_', r'\_\allowbreak ') + f" ($m{{=}}{r['family_m']}$)" if fam != fam_prev else ''
    fam_prev = fam
    sig = ''
    if float(r['holm_global_p']) < 0.05: sig = 'G' if '--plain-g' in sys.argv else r'\textbf{G}'
    elif float(r['holm_family_p']) < 0.05: sig = 'F'
    out.append(f"{famcell} & {esc(r['contrast'])} & {r['test']} & {esc(r['a'])} & {esc(r['b'])} & {fp(r['raw_p'])} & {fp(r['holm_family_p'])} & {fp(r['holm_global_p'])} & {sig} \\\\")
open(next((a for a in sys.argv[1:] if a.endswith('.tex')), 'holm_table_v5.tex'), 'w').write('\n'.join(out) + '\n')
print(len(rows), 'rows')
