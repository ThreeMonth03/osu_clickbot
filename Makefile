# An index of the commands that developers use. The scripts hold the logic.
.DEFAULT_GOAL := help
.PHONY: help install check ci-dev format

help: ## List these commands
	@awk -F ':.*## ' '/^[a-z-]+:.*## / { printf "make %-8s %s\n", $$1, $$2 }' Makefile

install: ## Install every locked package, under Linux and Windows
	bash scripts/install.sh

check: ## Check the files as they are, or run some lanes: make check LANES="lint tests"
	bash scripts/ci/check.sh $(LANES)

ci-dev: ## Check the last commit in a container with every locked package
	bash scripts/ci/ci-dev.sh $(LANES)

format: ## Format the Python files
	bash scripts/ci/check.sh format
