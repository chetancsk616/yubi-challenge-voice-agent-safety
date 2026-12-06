.PHONY: run test demo
PY ?= python
export PYTHONPATH := src
run: test demo
test:
	$(PY) -m unittest discover -s tests -t tests
demo:
	$(PY) -m voiceaudit demo --n 100000
