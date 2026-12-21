# Contributing

*Placeholder:* Contribution instructions and development workflows.

See the [technical documentation](docs/technical.md) for software design and implementation details.

## Tests

With the project's runtime dependencies installed in the active environment,
install pytest and run the smoke tests from the repository root:

```bash
python -m pip install pytest
python -m pytest tests/smoke
```

The CLI help smoke tests do not require model weights or GPU access.
