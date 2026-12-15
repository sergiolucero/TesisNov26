LATEXMK ?= latexmk

.PHONY: all check clean

all: article.pdf

article.pdf: article.tex refs.bib $(wildcard sections/*.tex) $(wildcard figs/*.png)
	$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error article.tex

check: article.pdf
	@python - <<'EOF'
import re, sys
log = open('article.log', encoding='utf-8', errors='replace').read()
bad = re.findall(r'LaTeX Warning: (?:Reference|Citation).*undefined.*', log)
if bad:
    print('\n'.join(bad)); sys.exit(1)
big = []
for m in re.finditer(r'Overfull \\hbox \(([0-9.]+)pt too wide\)', log):
    if float(m.group(1)) > 10.0:
        big.append(float(m.group(1)))
if big:
    print('Overfull hboxes > 10pt:', big); sys.exit(1)
print('build clean: no undefined refs/citations, no overfull hbox > 10pt')
EOF

clean:
	$(LATEXMK) -C article.tex >/dev/null 2>&1 || true
	rm -f article.aux article.log article.out article.toc article.fls article.fdb_latexmk article.bbl article.blg
