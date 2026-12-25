.PHONY: audit-secrets figures verify dashboard

audit-secrets:
	@echo "Checking .gitignore patterns & zero-token hygiene..."
	@grep -q "data/openml_cache/" .gitignore
	@grep -q "weights/all_seeds/" .gitignore
	@grep -q "^\.env$$" .gitignore
	@echo "Scanning project files for literal secrets or forbidden tabpfn_client imports..."
	@if grep -rnE "(AIza[0-9A-Za-z_-]{20,}|AQ\.Ab[0-9A-Za-z_-]{20,}|TABPFN_TOKEN=[A-Za-z0-9]|HF_TOKEN=hf_[A-Za-z0-9])" nanotabpfn_tree src colab kaggle_kernels app .streamlit docs tests pyproject.toml requirements.txt 2>/dev/null; then \
		echo "ERROR: Potential secret found!"; exit 1; \
	fi
	@if grep -rnE "^\s*(import|from)\s+tabpfn_client" nanotabpfn_tree src colab kaggle_kernels app tests 2>/dev/null; then \
		echo "ERROR: Forbidden tabpfn_client import found (Door 22 must spend 0 TabPFN API tokens)!"; exit 1; \
	fi
	@echo "OK: zero secrets, zero raw OpenML cache tracked, zero tabpfn_client imports."

figures:
	PYTHONPATH=. OMP_NUM_THREADS=1 .venv/bin/python3 src/make_sprout_gif.py
	PYTHONPATH=. OMP_NUM_THREADS=1 .venv/bin/python3 src/make_figures.py
	@rm -rf exports/render_tmp_gif

verify: audit-secrets
	@echo "=== Running py_compile & pytest (OMP_NUM_THREADS=1, 0 TabPFN API tokens) ==="
	OMP_NUM_THREADS=1 .venv/bin/python3 -m py_compile nanotabpfn_tree/*.py src/*.py colab/*.py app/*.py tests/*.py
	PYTHONPATH=. OMP_NUM_THREADS=1 .venv/bin/pytest -W error::DeprecationWarning -q tests/

dashboard:
	OMP_NUM_THREADS=1 .venv/bin/streamlit run app/sprout_lab_app.py
