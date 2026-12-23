# Needs uv: https://docs.astral.sh/uv/getting-started/installation/

# virtual environment for the targets run, test and create_examples
VENV ?= venv
# Python versions for test_all_py_versions, downloaded by uv when missing
PY_VERSIONS ?= 3.10 3.11 3.12 3.13 3.14 3.15
# number of Python versions tested at the same time, two cores for each
JOBS ?= $(shell echo $$((($$(getconf _NPROCESSORS_ONLN) + 1) / 2)))
# additional arguments for pytest, e.g. make test ARGS="-k stereo"
ARGS ?=

PYTHON = $(VENV)/bin/python
# Python version of an existing environment, e.g. 3.14
VENV_VERSION = $(shell sed -n 's/^version[_info]* *= *\([0-9]*\.[0-9]*\).*/\1/p' $(VENV)/pyvenv.cfg 2>/dev/null)
PY_VENVS = .venvs
EXAMPLES = examples/.created
# hide the windows of the GUI tests when a virtual display is available
XVFB := $(if $(shell command -v xvfb-run 2>/dev/null),xvfb-run -a)

# the tests run in parallel, so OpenCV should not use all cores for each
export OPENCV_FOR_THREADS_NUM ?= 2

.PHONY: help run create_venv test create_examples test_all_py_versions
.DEFAULT_GOAL := help

help:
	@echo "make run                   start the toolbox"
	@echo "make create_venv           create or repair the virtual environment ($(VENV))"
	@echo "make test                  run the tests, e.g. make test ARGS=\"-k stereo\""
	@echo "make create_examples       create the example images"
	@echo "make test_all_py_versions  run the tests with Python $(PY_VERSIONS)"

run: $(VENV)/.installed
	$(PYTHON) main.py

# Existing environments are kept, only missing packages are installed. Without
# the same Python version the installed packages would not be found.
create_venv:
	uv venv --allow-existing $(if $(VENV_VERSION),--python $(VENV_VERSION)) $(VENV)
	uv pip install --python $(PYTHON) -r requirements.txt pytest
	@touch $(VENV)/.installed

$(VENV)/.installed: requirements.txt
	$(MAKE) create_venv

test: $(VENV)/.installed $(EXAMPLES)
	$(XVFB) $(PYTHON) -m pytest tests $(ARGS)

create_examples: $(VENV)/.installed
	$(PYTHON) tests/generate_examples.py
	@touch $(EXAMPLES)

# only when the images are missing or their generator was changed
$(EXAMPLES): tests/generate_examples.py
	$(MAKE) create_examples

# -k: also test the other versions when one fails
test_all_py_versions: $(EXAMPLES)
	@$(MAKE) --no-print-directory -k -j $(JOBS) $(addprefix test_py,$(PY_VERSIONS))

# e.g. make test_py3.12
test_py%: $(EXAMPLES)
	@mkdir -p $(PY_VENVS)
	@uv venv --quiet --allow-existing --python $* $(PY_VENVS)/$*
	@uv pip install --quiet --python $(PY_VENVS)/$*/bin/python -r requirements.txt pytest
	@echo "Python $*: testing ..."
	@# separate display numbers, as xvfb-run can not search in parallel
	@$(if $(XVFB),$(XVFB) -n $(subst .,,$*)0) $(PY_VENVS)/$*/bin/python -m pytest tests \
		-o cache_dir=$(PY_VENVS)/$*/pytest_cache --basetemp=$(PY_VENVS)/$*/tmp $(ARGS) \
		> $(PY_VENVS)/$*/test.log 2>&1 \
		&& echo "Python $*: $$(tail -n 1 $(PY_VENVS)/$*/test.log)" \
		|| { cat $(PY_VENVS)/$*/test.log; echo "Python $*: FAILED"; exit 1; }
