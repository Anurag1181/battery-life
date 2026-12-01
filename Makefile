PY ?= python
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MPLBACKEND=Agg
export MPLCONFIGDIR ?= $(CURDIR)/.matplotlib-cache

.PHONY: install prepare setup features eda classical deep evaluate explain figures report dashboard test reproduce
install:
	$(PY) -m pip install -r requirements.txt
prepare:
	$(PY) scripts/setup_data.py --download
setup: prepare features
features eda classical deep evaluate explain figures report:
	$(PY) scripts/run_experiments.py $@
dashboard:
	$(PY) -m streamlit run app/streamlit_app.py
test:
	$(PY) -m pytest -q
reproduce: prepare
	$(PY) scripts/run_experiments.py all
