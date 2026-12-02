"""Static LaTeX sanity check (no TeX on this machine): braces, \\begin/\\end pairs, refs vs labels, cites vs bibitems,
graphics files, and a rough body word count.  usage: texcheck.py main.tex [figdir]"""
import re, sys, os
main = sys.argv[1]; base = os.path.dirname(os.path.abspath(main)); figdir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(base, '..', 'figs')


def load(p, seen=None):
  seen = seen or set(); txt = open(p).read()
  def inc(m):
    f = m.group(1); f = f if f.endswith('.tex') else f + '.tex'; q = os.path.join(base, f)
    return load(q, seen) if os.path.exists(q) else m.group(0)
  return re.sub(r'\\(?:input|include)\{([^}]+)\}', inc, txt)


s = load(main)
s_nc = re.sub(r'(?<!\\)%.*', '', s)
errs = []
depth = 0
for i, ch in enumerate(s_nc):
  if ch == '{' and (i == 0 or s_nc[i - 1] != '\\'): depth += 1
  elif ch == '}' and (i == 0 or s_nc[i - 1] != '\\'): depth -= 1
  if depth < 0: errs.append(f'unbalanced }} near: {s_nc[max(0, i - 60):i]!r}'); depth = 0
if depth: errs.append(f'{depth} unclosed {{')
stack = []
for m in re.finditer(r'\\(begin|end)\{([^}]+)\}', s_nc):
  if m.group(1) == 'begin': stack.append(m.group(2))
  else:
    if not stack or stack[-1] != m.group(2): errs.append(f'env mismatch: end {m.group(2)} vs open {stack[-1:]}')
    else: stack.pop()
if stack: errs.append(f'unclosed envs {stack}')
labels = set(re.findall(r'\\label\{([^}]+)\}', s_nc))
refs = set(x.strip() for g in re.findall(r'\\(?:c|C)?ref\{([^}]+)\}', s_nc) for x in g.split(','))
refs |= set(x.strip() for g in re.findall(r'\\eqref\{([^}]+)\}', s_nc) for x in g.split(','))
for r in sorted(refs - labels): errs.append(f'undefined ref {r}')
bib = set(re.findall(r'\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}', s_nc))
cites = set(x.strip() for g in re.findall(r'\\cite\{([^}]+)\}', s_nc) for x in g.split(','))
for c in sorted(cites - bib): errs.append(f'undefined cite {c}')
for c in sorted(bib - cites): print('note: uncited bibitem', c)
for g in re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', s_nc):
  if not any(os.path.exists(os.path.join(figdir, g + e)) for e in ('', '.pdf', '.png')): errs.append(f'missing figure {g}')
for d in re.findall(r'\\newcommand\{(\\[A-Za-z]+)\}', s_nc):
  if d in ('\\doteq', '\\R', '\\C', '\\U', '\\B', '\\M') and d == '\\doteq': errs.append('redefines \\doteq')
body = s_nc.split('\\begin{document}')[-1].split('\\begin{thebibliography}')[0]
words = len(re.sub(r'\\[A-Za-z]+|[{}$\\]', ' ', re.sub(r'\$[^$]*\$', ' x ', body)).split())
print(f'labels {len(labels)} refs {len(refs)} cites {len(cites)} bib {len(bib)}; approx words in body {words}')
print('ERRORS:' if errs else 'no errors found'); [print(' ', e) for e in errs]
