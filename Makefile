PYTHON ?= python
SPHINXBUILD ?= $(PYTHON) -m sphinx
SPHINXOPTS ?= -D plot_gallery=0
DOCS_SRC := docs
DOCS_OUT := docs/_build/html
DIST_DIR := dist

.PHONY: all build docs package test check linkcheck links clean

all: docs package

build: all

docs:
	$(SPHINXBUILD) -b html $(SPHINXOPTS) $(DOCS_SRC) $(DOCS_OUT)
	$(PYTHON) -c "open('$(DOCS_OUT)/.nojekyll', 'w').close()"

package:
	$(PYTHON) -m build --no-isolation --outdir $(DIST_DIR)

test:
	$(PYTHON) -m pytest tests

check:
	$(PYTHON) -m compileall -q skl2onnx
	$(PYTHON) -m pytest tests/test_algebra_onnx_operator_mixin_syntax.py -q

linkcheck:
	$(SPHINXBUILD) -b linkcheck $(SPHINXOPTS) $(DOCS_SRC) docs/_build/linkcheck

links: linkcheck

clean:
	rm -rf docs/_build docs/auto_examples dist build *.egg-info .pytest_cache
