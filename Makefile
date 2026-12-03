.PHONY: check charts fetch baseline jev

STUDY ?= studies/jev-system1

check:
	python3 -m unittest discover -s tests -v
	python3 -m evals.cli render-charts --study $(STUDY) --check

charts:
	python3 -m evals.cli render-charts --study $(STUDY)

fetch:
	python3 -m evals.cli fetch-dataset --study $(STUDY)

baseline:
	python3 -m evals.cli run-baseline --study $(STUDY)
	python3 -m evals.cli render-charts --study $(STUDY)

jev:
	python3 -m evals.cli run-jev --study $(STUDY)
	python3 -m evals.cli render-charts --study $(STUDY)
