# Every command this repository needs, in one place.
#
#     make help
#
# The whole experiment is src/: the task, the model, the training loop, the
# measuring and the figures. `make` alone compiles and checks the style.
#
# Needs the .NET SDK 11 or newer. The first build downloads libtorch, which is a
# few hundred megabytes.

DOTNET ?= dotnet
ARGS   ?=

.DEFAULT_GOAL := validate

.PHONY: help build lint format validate run control seeds trace figures clean publish status

help:
	@echo make build      compile in Release
	@echo make validate   build and check the formatting
	@echo make run        one run: 6,000 steps, about 4 minutes
	@echo make control    the one-block run: it learns a habit, not the task
	@echo make seeds      the nine runs behind the article, about 35 minutes
	@echo make trace      the run that records the head and the answers at every checkpoint
	@echo make figures    redraw the three figures from the CSVs in runs/
	@echo make clean      remove the build output
	@echo make publish MESSAGE=what changed   validate, commit and push
	@echo make status     show the working tree and the branch
	@echo Extra flags go through ARGS, as in: make run ARGS="--blocks 1"

build:
	$(DOTNET) build -c Release

# dotnet format is the linter of a .NET repository: it checks the style of the
# whole project. `make format` writes the files instead of checking them.
lint:
	$(DOTNET) format --verify-no-changes

format:
	$(DOTNET) format

validate: build lint

run: build
	$(DOTNET) run -c Release --no-build -- $(ARGS)

# The control of the article: one block learns a habit and never the task.
control: build
	$(DOTNET) run -c Release --no-build -- --blocks 1

figures: build
	$(DOTNET) run -c Release --no-build -- --figures

# The nine runs of the article: three depths, three seeds each. Every one writes
# its CSV, prints the measuring tables and draws the figures.
seeds: build
	$(DOTNET) run -c Release --no-build -- --blocks 1 --seed 0
	$(DOTNET) run -c Release --no-build -- --blocks 2 --seed 0
	$(DOTNET) run -c Release --no-build -- --blocks 3 --seed 0
	$(DOTNET) run -c Release --no-build -- --blocks 1 --seed 1
	$(DOTNET) run -c Release --no-build -- --blocks 2 --seed 1
	$(DOTNET) run -c Release --no-build -- --blocks 3 --seed 1
	$(DOTNET) run -c Release --no-build -- --blocks 1 --seed 2
	$(DOTNET) run -c Release --no-build -- --blocks 2 --seed 2
	$(DOTNET) run -c Release --no-build -- --blocks 3 --seed 2

# The same three-block run, but it also records what the best head looks at and
# what the network answers on the example walk, one row per checkpoint. Those are
# the second panel of the birth figure and the answers figure.
trace: build
	$(DOTNET) run -c Release --no-build -- --blocks 3 --seed 0 --trace

clean:
	$(DOTNET) clean

publish: validate
	git add -A
	git commit -m "$(MESSAGE)"
	git push

status:
	git status --short
	git branch --show-current
