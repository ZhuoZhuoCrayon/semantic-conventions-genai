# Langflow

The same graph runs through the API (`api`), a background webhook job
(`webhook`), and a local call (channel omitted). The `simple_run_flow` span
uses the FastAPI handler on the request to identify the channel.
The scenario uses a local model stub and in-memory substitutes for storage,
authorization and job scheduling.

From `reference/`, run `uv run run-scenario langflow`. The checks in
[`conformance.yaml`](conformance.yaml) verify the three workflow spans.

| Operation | Should be instrumented here | Status |
| --- | --- | --- |
| invoke_workflow | Yes, Langflow executes the graph | ✅ Implemented |
| inference | No, the model node delegates to LangChain | ➖ Not instrumentable |
