# Needs uv: https://docs.astral.sh/uv/getting-started/installation/

# virtual environment for the targets run, test and create_examples
VENV ?= .venv
# Python versions for test_all_py_versions, downloaded by uv when missing
PY_VERSIONS ?= 3.10 3.11 3.12 3.13 3.14 3.15
# Linux distributions for test_all_distros, the versions of Python and the
# libraries are defined in tests/distros/<name>.txt
DISTROS ?= $(sort $(patsubst tests/distros/%.txt,%,$(wildcard tests/distros/*.txt)))
# environments for test_versions: oldest and newest Python, oldest libraries
MAIN_VERSIONS ?= test_py3.10 test_py3.15 test_distro_ubuntu-22.04 test_distro_debian-12
# number of tests running at the same time in each of these environments, 2 to 6
# take the same time with 8 cores
MAIN_WORKERS ?= 4
# the same for all other targets with several environments
ENV_WORKERS ?= 0
# number of environments tested at the same time, two cores for each
JOBS ?= $(shell echo $$((($$(getconf _NPROCESSORS_ONLN) + 1) / 2)))
# number of tests running at the same time for make test, more were slower with
# 8 cores and 16 threads
WORKERS ?= 6
# additional arguments for pytest, e.g. make test ARGS="-k stereo"
ARGS ?=

PYTHON = $(VENV)/bin/python
# Python version of an existing environment, e.g. 3.14
VENV_VERSION = $(shell sed -n 's/^version[_info]* *= *\([0-9]*\.[0-9]*\).*/\1/p' $(VENV)/pyvenv.cfg 2>/dev/null)
PY_VENVS = .venvs
EXAMPLES = examples/.created

# the tests run in parallel, more threads for each only make them slower
THREADS = OPENCV_FOR_THREADS_NUM=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

.PHONY: help run exe create_venv test test_versions create_examples docs test_all_py_versions test_all_distros
.DEFAULT_GOAL := help

help:
	@echo "make run                   start the toolbox"
	@echo "make exe                   create a single executable file for this system in dist/"
	@echo "make create_venv           create or repair the virtual environment ($(VENV))"
	@echo "make test                  run the tests, e.g. make test ARGS=\"-k stereo\""
	@echo "make test_versions         run the tests with the most important versions in parallel:"
	@echo "                           $(patsubst test_%,%,$(MAIN_VERSIONS:test_distro_%=%))"
	@echo "make create_examples       create the example images"
	@echo "make docs                  create the images and the PDF of the user manual"
	@echo "make test_all_py_versions  run the tests with Python $(PY_VERSIONS)"
	@echo "                           and with the versions of the Linux distributions"
	@echo "make test_all_distros      only $(DISTROS)"

run: $(VENV)/.installed
	$(PYTHON) main.py

# PyInstaller is only needed here, it is not installed in the environment. The
# version is also defined in .github/workflows/executables.yml
exe:
	uv run --no-project --python 3.13 --with-requirements requirements.txt \
		--with pyinstaller==6.22.3 pyinstaller --noconfirm toolbox.spec

# Existing environments are kept, only missing packages are installed. Without
# the same Python version the installed packages would not be found.
create_venv:
	uv venv --allow-existing $(if $(VENV_VERSION),--python $(VENV_VERSION)) $(VENV)
	uv pip install --python $(PYTHON) -r requirements.txt pytest pytest-xdist
	@touch $(VENV)/.installed

# the installed packages are also defined in the Makefile
$(VENV)/.installed: requirements.txt Makefile
	$(MAKE) create_venv

test: $(VENV)/.installed $(EXAMPLES)
	$(THREADS) $(PYTHON) -m pytest tests -n $(WORKERS) --dist worksteal $(ARGS)

# WeasyPrint is only needed for the PDF, it is not installed in the environment
docs: $(VENV)/.installed $(EXAMPLES)
	$(PYTHON) docs/create_docs.py images
	uv run --no-project --with weasyprint --with markdown --with matplotlib \
		python docs/create_docs.py pdf

create_examples: $(VENV)/.installed
	$(THREADS) $(PYTHON) tests/generate_examples.py
	@touch $(EXAMPLES)

# Only when the images are missing or their generator was changed. Datasets
# which are up to date are kept, e.g. after formatting the generator.
$(EXAMPLES): tests/generate_examples.py | $(VENV)/.installed
	$(THREADS) $(PYTHON) tests/generate_examples.py --update
	@touch $(EXAMPLES)

# $(call run_tests,name): run the tests in the environment .venvs/<name>
define run_tests
	@echo "$(1): testing ..."
	@$(THREADS) $(PY_VENVS)/$(1)/bin/python -m pytest tests \
		-n $(ENV_WORKERS) --dist worksteal \
		-o cache_dir=$(PY_VENVS)/$(1)/pytest_cache --basetemp=$(PY_VENVS)/$(1)/tmp $(ARGS) \
		> $(PY_VENVS)/$(1)/test.log 2>&1 \
		&& echo "$(1): $$(tail -n 1 $(PY_VENVS)/$(1)/test.log)" \
		|| { cat $(PY_VENVS)/$(1)/test.log; echo "$(1): FAILED"; exit 1; }
endef

# All of them at the same time, -k: also test the other versions when one fails
test_versions: $(EXAMPLES)
	@$(MAKE) --no-print-directory -k -j $(words $(MAIN_VERSIONS)) ENV_WORKERS=$(MAIN_WORKERS) $(MAIN_VERSIONS)

test_all_py_versions: $(EXAMPLES)
	@$(MAKE) --no-print-directory -k -j $(JOBS) $(addprefix test_py,$(PY_VERSIONS)) $(addprefix test_distro_,$(DISTROS))

test_all_distros: $(EXAMPLES)
	@$(MAKE) --no-print-directory -k -j $(JOBS) $(addprefix test_distro_,$(DISTROS))

# e.g. make test_py3.12
test_py%: $(EXAMPLES)
	@mkdir -p $(PY_VENVS)
	@uv venv --quiet --allow-existing --python $* $(PY_VENVS)/$*
	@uv pip install --quiet --python $(PY_VENVS)/$*/bin/python -r requirements.txt pytest pytest-xdist
	$(call run_tests,$*)

# e.g. make test_distro_debian-13
# The exact versions of the distribution are installed, not requirements.txt.
test_distro_%: tests/distros/%.txt $(EXAMPLES)
	@mkdir -p $(PY_VENVS)
	@uv venv --quiet --allow-existing --python $$(sed -n 's/^# python //p' $<) $(PY_VENVS)/$*
	@uv pip install --quiet --python $(PY_VENVS)/$*/bin/python -r $< pytest pytest-xdist
	$(call run_tests,$*)
