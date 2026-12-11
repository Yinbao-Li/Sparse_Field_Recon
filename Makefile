.PHONY: figures paper env-check

figures:
	PYTHONPATH="$(CURDIR):$(CURDIR)/scripts:$(CURDIR)/third_party/recfno:$(CURDIR)/third_party/pylib" \
	python3 scripts/make_figures.py

paper:
	cd paper && latexmk -pdf main.tex && latexmk -pdf supplementary.tex

env-check:
	PYTHONPATH="$(CURDIR):$(CURDIR)/scripts:$(CURDIR)/third_party/recfno" \
	python3 -c "import sgfdiff, torch, numpy, scipy, h5py, matplotlib; print('ok', torch.__version__)"
