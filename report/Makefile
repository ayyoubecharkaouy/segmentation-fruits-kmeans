SHELL := /bin/sh
.PHONY: all clean

all:
	cd .. && mkdir -p report/.build && \
	pdflatex -interaction=nonstopmode -halt-on-error -file-line-error -output-directory=report/.build report/rapport_projet.tex && \
	pdflatex -interaction=nonstopmode -halt-on-error -file-line-error -output-directory=report/.build report/rapport_projet.tex && \
	cp report/.build/rapport_projet.pdf report/rapport_projet.pdf

clean:
	rm -rf .build
