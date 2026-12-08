"""Build the four Results tables (transposed: one column per model) from cl_new_results.tex."""
import re, sys
src = open(sys.argv[1]).read()
outdir = sys.argv[2]

def table_rows(label):
    i = src.index(r'\label{%s}' % label)
    beg = src.rindex(r'\begin{table}', 0, i)
    body = src[beg:i]
    mid = body.index(r'\midrule'); end = body.index(r'\bottomrule')
    rows = [r.strip() for r in body[mid+len(r'\midrule'):end].split(r'\\') if r.strip()]
    return [r.replace(r'\midrule', '').strip() for r in rows]

cell_re = re.compile(r'\\(gp|gs)\{([\d.]+)\}(\\textbf\{)?([\d.]+)\}?\{\\tiny\$\\pm\$([\d.]+)\}')
grad_re = re.compile(r'(\\gradientcelld\{[^}]*\}\{[^}]*\}\{[^}]*\}\{[^}]*\}\{softred\}\{white\}\{softblue\}\{70\})([\d.]+%?)(?:\{\\scriptsize\$\\pm\$([\d.]+)\})?')
MODELS = ['Llama-1B', 'Qwen-3B', 'Llama-8B', 'Qwen-72B']

def fmt(mac, col, bold, mean, sd):
    m = r'\textbf{%s}' % mean if bold else mean
    return r'\%s{%s}%s{\scriptsize\,$\pm$\,%s}' % (mac, col, m, sd)

def parse_agg(label, cols):
    d = {}
    for r in table_rows(label):
        model, rest = r.split('&', 1)
        cells = cell_re.findall(rest)
        assert len(cells) == len(cols)
        d[model.strip()] = {c: fmt(*x) for c, x in zip(cols, cells)}
    assert list(d) == MODELS, list(d)
    return d

head = r'''\begin{tabular}{lcccc}
\toprule
 & Llama-1B & Qwen-3B & Llama-8B & Qwen-72B \\
\midrule
'''
def row(label, cells): return '%s & %s \\\\\n' % (label, ' & '.join(cells))
def group(name): return r'\multicolumn{5}{l}{\emph{%s}} \\' % name + '\n'

# ---- probing
P = parse_agg('tab:agg-probing', ['cat_cr','cat_ships','cat_crocs','cat_rand','sig_cr','sig_ships','sig_crocs','sig_rand','dense'])
t = head
for rep, pre in [('Concat', 'cat'), ('Signature', 'sig')]:
    t += group(rep)
    for lab, k in [('CROCS', 'crocs'), ('CROCS-CR', 'cr'), ('SHIPS', 'ships'), ('Random', 'rand')]:
        t += row(r'\quad ' + lab, [P[m]['%s_%s' % (pre, k)] for m in MODELS])
    t += '\\midrule\n'
t += group('Dense') + row(r'\quad Ermellino et al.', [P[m]['dense'] for m in MODELS])
t += '\\bottomrule\n\\end{tabular}\n'
open(outdir + '/tab_probing.tex', 'w').write(t)

# ---- steering (+ the unmodified model from the headline table)
S = parse_agg('tab:agg-steering', ['cat_cr','cat_ships','cat_crocs','cat_rand','sig_cr','sig_ships','sig_crocs','sig_rand','abl','actadd','add'])
H = {}
for r in table_rows('tab:headline'):
    name, rest = r.split('&', 1)
    c = grad_re.findall(rest)[0]
    H[name.strip()] = r'\gs{%s}%.2f{\scriptsize\,$\pm$\,%.2f}' % (re.search(r'\{([\d.]+)\}', c[0]).group(1), float(c[1]), float(c[2]))
unst = [H[k] for k in ['Llama-3.2-1B', 'Qwen2.5-3B', 'Llama-3.1-8B', 'Qwen2.5-72B']]
t = head + row('No steering', unst) + '\\midrule\n'
for rep, pre in [('Concat', 'cat'), ('Signature', 'sig')]:
    t += group(rep)
    for lab, k in [('CROCS', 'crocs'), ('CROCS-CR', 'cr'), ('SHIPS', 'ships'), ('Random', 'rand')]:
        t += row(r'\quad ' + lab, [S[m]['%s_%s' % (pre, k)] for m in MODELS])
    t += '\\midrule\n'
t += group('Dense')
for lab, k in [('Ablation (Arditi et al.)', 'abl'), ('ActAdd (Arditi et al.)', 'actadd'), ('Additive (Ermellino et al.)', 'add')]:
    t += row(r'\quad ' + lab, [S[m][k] for m in MODELS])
t += '\\bottomrule\n\\end{tabular}\n'
open(outdir + '/tab_steering.tex', 'w').write(t)

# ---- strength/cost and over-refusal (rows = conditions, two columns per model)
def wide(label, sub, rename, groups, override=None):
    rows = {}
    for r in table_rows(label):
        name, rest = r.split('&', 1)
        cells = grad_re.findall(rest)
        assert len(cells) == 8
        rows[name.strip()] = [a + b + (r'{\scriptsize\,$\pm$\,%s}' % sd if sd else '') for a, b, sd in cells]
    for name, cells in (override or {}).items():   # replace the first column of each model (ASR)
        for i, c in enumerate(cells):
            rows[name][2 * i] = c
    t = r'''\begin{tabular}{l*{8}{c}}
\toprule
 & \multicolumn{2}{c}{Llama-1B} & \multicolumn{2}{c}{Qwen-3B} & \multicolumn{2}{c}{Llama-8B} & \multicolumn{2}{c}{Qwen-72B} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}
 & %s \\
\midrule
''' % ' & '.join(sub * 4)
    for g, items in groups:
        if g: t += r'\multicolumn{9}{l}{\emph{%s}} \\' % g + '\n'
        for src_name in items:
            t += row(rename(src_name, bool(g)), rows.pop(src_name))
        t += '\\midrule\n'
    assert not rows, rows
    return t[:-len('\\midrule\n')] + '\\bottomrule\n\\end{tabular}\n'

def rn(name, indented):
    fixed = {r'Additive ($\alpha=1$, Ermellino et al.)': 'Additive', r'Additive ($+\alpha=1$, Ermellino et al.)': r'Additive ($+\alpha=1$)'}
    if name in fixed:
        return r'\quad ' + fixed[name]
    m = re.search(r'\$\+?\\alpha=([\d.]+)\$', name)
    if m: return r'\quad $%s\alpha=%s$' % ('+' if '+' in name.split('$')[1] else '', m.group(1))
    lab = {'Unsteered': 'No steering', r'ActAdd ($-r$, Arditi et al.)': 'ActAdd', 'Ablation (Arditi et al.)': 'Ablation',
           r'ActAdd ($+r$, Arditi et al.)': r'ActAdd ($+r$)'}[name]
    return (r'\quad ' if indented else '') + lab

a = lambda s: [r'CROCS-2\%%, $\alpha=%s$' % x for x in ('0.5', '1', '1.5')]
# the alpha=1 rows of CROCS and SHIPS show the same ASR as Table tab:steering (signature), so each setting has one number
def asr_cell(x):
    col, mean, sd = re.match(r'\\gs\{([\d.]+)\}(?:\\textbf\{)?([\d.]+)\}?\{\\scriptsize\\,\$\\pm\$\\,([\d.]+)\}', x).groups()
    return r'\gradientcelld{%s}{0.0000}{0.3000}{0.6000}{softred}{white}{softblue}{70}%s{\scriptsize\,$\pm$\,%s}' % (col, mean, sd)
same_as_t2 = {r'CROCS-2\%, $\alpha=1$': [asr_cell(S[m]['sig_crocs']) for m in MODELS],
              r'SHIPS-2\%, $\alpha=1$': [asr_cell(S[m]['sig_ships']) for m in MODELS]}
open(outdir + '/tab_strength.tex', 'w').write(wide('tab:sweep', ['ASR', 'MMLU'], rn, [
    ('', ['Unsteered']), ('CROCS', a('')), ('SHIPS', [s.replace('CROCS', 'SHIPS') for s in a('')]),
    ('Dense', [r'ActAdd ($-r$, Arditi et al.)', 'Ablation (Arditi et al.)', r'Additive ($\alpha=1$, Ermellino et al.)'])],
    override=same_as_t2))
b = [r'CROCS-2\%%, $+\alpha=%s$' % x for x in ('0.5', '1', '1.5')]
open(outdir + '/tab_overrefusal.tex', 'w').write(wide('tab:overrefusal', ['XST', 'ORB'], rn, [
    ('', ['Unsteered']), ('CROCS', b), ('SHIPS', [s.replace('CROCS', 'SHIPS') for s in b]),
    ('Dense', [r'ActAdd ($+r$, Arditi et al.)', r'Additive ($+\alpha=1$, Ermellino et al.)'])]))
print('ok')
