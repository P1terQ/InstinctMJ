# Contributing to InstinctMJ

Thank you for helping improve `InstinctMJ`.

This repository provides humanoid RL tasks on top of `mjlab`, so contributions should prioritize clear validation and minimal, focused changes.

## Before You Start

- For larger features or refactors, open an issue first so scope and compatibility can be discussed before implementation.
- Keep changes local to `InstinctMJ` unless the change clearly requires coordination with `mjlab` or `instinct_rl`.
- Preserve existing task semantics unless the pull request explicitly proposes a behavior change.

## Development Setup

Clone the repository, activate the Python environment that contains `mjlab`,
then install the training backend and `InstinctMJ` in editable mode:

```bash
git clone https://github.com/project-instinct/InstinctMJ.git

cd InstinctMJ
python -m pip install --upgrade pip setuptools wheel

# If mjlab is not already installed in this environment:
python -m pip install "mjlab==1.4.0"

python -m pip install -e src/instinct-rl
python -m pip install -e .
python -m instinct_mj.scripts.list_envs
```

If you want to keep an existing `mjlab` / MuJoCo stack untouched, install
`InstinctMJ` without dependency resolution after `mjlab` and `instinct_rl` are
already present:

```bash
python -m pip install -e src/instinct-rl
python -m pip install -e . --no-deps
```

## Contribution Guidelines

- Keep pull requests scoped and avoid mixing unrelated refactors with task logic changes.
- Match the existing code style and repository structure.
- Prefer `mjlab`-native implementations over compatibility layers or adapters.
- Preserve task IDs, training workflow, and command-line entry points unless the change intentionally updates public interfaces.
- Update documentation when user-facing behavior, setup, or commands change.

## Validation

At minimum, include the checks you ran in the pull request description. Typical validation includes:

- `python -m py_compile ...` for changed Python modules
- task import / registration checks such as `python -m instinct_mj.scripts.list_envs`
- focused train / play / script commands relevant to the changed task family

If a change is not easily testable in the current environment, explain what was verified and what still needs manual validation.

## Pull Request Checklist

Before submitting a PR, please confirm:

- the change is scoped to the intended behavior or repository maintenance task
- documentation and config references are updated when needed
- validation commands and outcomes are included in the PR description
- you have read and agree to `CONTRIBUTOR_AGREEMENT.md`

## License

By contributing to this repository, you agree that your contributions are provided under the repository license in `LICENSE` and the terms described in `CONTRIBUTOR_AGREEMENT.md`.
