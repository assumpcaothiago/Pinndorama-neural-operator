LATEXMK ?= latexmk

.PHONY: all clean
all: build/training.pdf

build/training.pdf: training.tex
	$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error -file-line-error -outdir=build $<

clean:
	$(LATEXMK) -C -outdir=build training.tex
