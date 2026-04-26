# Azure Endpoint Limit Test Script

Runtime probe for Azure OpenAI deployment input-limit acceptance.

## Files

- `azure_runtime_probe.py`: probe script
- `pixi.toml`: Pixi environment and task config

## Use

1. Edit the config block at the top of `azure_runtime_probe.py`.
2. Export your API key:

```bash
export AZURE_OPENAI_API_KEY="YOUR_KEY"
```

3. Run:

```bash
pixi run probe
```

## Notes

- Accepts either a base Azure endpoint or a full `/openai/v1/responses` URL.
- Saves each run to `common/azure_runtime_probe_results_<timestamp>.json`.
- Output probes are disabled by default.
