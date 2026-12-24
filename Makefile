# A thin index. scripts/ci/check.sh holds the checks.
.PHONY: check format

check:
	bash scripts/ci/check.sh $(LANES)

format:
	bash scripts/ci/check.sh format
