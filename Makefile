# Every target delegates to the recipes in atomic_action/reproduce.py, which hold
# the exact commands; `make -n` shows nothing useful, `make dry-<target>` does.
PYTHON ?= python
REPRODUCE = $(PYTHON) -m atomic_action.reproduce
TABLES = $(addprefix table-,$(shell seq 1 21))
FIGURES = $(addprefix fig-,$(shell seq 1 10))

.PHONY: help install test smoke all tables figures list clean $(TABLES) $(FIGURES)

help:
	@echo "make install      editable install with the analysis extras"
	@echo "make test         unit tests (synthetic data, no GPU)"
	@echo "make list         every artifact and the steps behind it"
	@echo "make table-N      run what Table N needs, then render the tables"
	@echo "make fig-N        run what Figure N needs, then draw it"
	@echo "make all          the whole paper"
	@echo "make smoke        the whole pipeline on a 4-game corpus (checks it runs)"
	@echo "make dry-<target> print the commands of a table-N / fig-N / all"

install:
	$(PYTHON) -m pip install -e ".[all]"

test:
	$(PYTHON) -m pytest tests

list:
	$(REPRODUCE) --list

$(TABLES) $(FIGURES) all:
	$(REPRODUCE) $@

tables: $(TABLES)
figures: $(FIGURES)

smoke:
	$(REPRODUCE) all --smoke --keep-going

dry-%:
	$(REPRODUCE) $* --dry-run

clean:
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	rm -rf .pytest_cache build dist *.egg-info
