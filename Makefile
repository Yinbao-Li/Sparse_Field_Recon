.PHONY: figures env-check

figures:
	PYTHONPATH="$(CURDIR):$(CURDIR)/scripts:$(CURDIR)/third_party/recfno:$(CURDIR)/third_party/pylib" \
	python3 scripts/make_figures.py

env-check:
	PYTHONPATH="$(CURDIR):$(CURDIR)/scripts:$(CURDIR)/third_party/recfno" \
	python3 -c "import sparse_field_recon, torch, numpy, scipy, h5py, matplotlib; print('ok', torch.__version__)"
