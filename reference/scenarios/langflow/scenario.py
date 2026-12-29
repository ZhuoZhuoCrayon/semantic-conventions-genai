"""Run one Langflow graph through the run API, a webhook, and a local call."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import httpx
from fastapi import FastAPI
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langflow.api.v1 import endpoints
from lfx.components.input_output.text_output import TextOutputComponent
from lfx.components.input_output.webhook import WebhookComponent
from lfx.components.models_and_agents.language_model import LanguageModelComponent
from lfx.components.processing.parser import ParserComponent
from opentelemetry.sdk.metrics.view import DropAggregation, View
from reference_shared import flush_and_shutdown, invocation_scope, is_root_invocation, reference_tracer, setup_otel


async def main():
    providers = setup_otel(metric_views=(View(meter_name="langflow", aggregation=DropAggregation()),))
    tracer = reference_tracer()
    run_flow = endpoints.simple_run_flow

    async def instrumented(flow, input_request, **kwargs):
        attrs = {"gen_ai.operation.name": "invoke_workflow", "gen_ai.agent.name": flow.name}
        if is_root_invocation():
            attrs["gen_ai.agent.invocation.root"] = True
            if request := kwargs.get("http_request"):
                handler = request.scope["endpoint"]
                if handler is endpoints.simplified_run_flow:
                    attrs["gen_ai.agent.invocation.input_channel"] = "api"
                elif handler is endpoints.webhook_run_flow:
                    attrs["gen_ai.agent.invocation.input_channel"] = "webhook"
        with tracer.start_as_current_span(f"invoke_workflow {flow.name}", attributes=attrs) as span, invocation_scope():
            result = await run_flow(flow, input_request, **kwargs)
            if result.session_id:
                span.set_attribute("gen_ai.conversation.id", result.session_id)
            return result

    hook = WebhookComponent(data='{"text":"Hello"}')
    parser = ParserComponent(mode="Stringify").set(input_data=hook.build_data)
    model = LanguageModelComponent().set(input_value=parser.parse_combined_text)
    output = TextOutputComponent().set(input_value=model.text_response)
    user = SimpleNamespace(id=uuid4(), is_superuser=False)
    flow = endpoints.Flow(name="support", data=endpoints.Graph(hook, output).dump()["data"], user_id=user.id)

    app = FastAPI(telemetry={"tracing": False, "metrics": False, "logs": False})
    app.include_router(endpoints.router)
    app.dependency_overrides[endpoints.get_flow_for_api_key_user] = lambda: flow
    app.dependency_overrides[endpoints.api_key_security] = lambda: user
    app.dependency_overrides[endpoints.get_webhook_auth] = lambda: endpoints.WebhookAuth(user, flow)
    tasks = []

    async def execute(job_id, run, *, keep_alive, **kwargs):
        return await run(**kwargs)

    # Keep storage, authorization, and model responses local.
    jobs = SimpleNamespace(create_job=AsyncMock(), execute_with_status=execute)
    with (
        patch.multiple(
            endpoints,
            simple_run_flow=instrumented,
            writing_on=lambda task, **kw: tasks.append(task),
            ensure_flow_permission=AsyncMock(),
            get_telemetry_service=AsyncMock,
            get_job_service=lambda: jobs,
            try_warm_run_graph=AsyncMock(return_value=None),
            prepare_flow_build_for_user=AsyncMock(return_value=None),
            get_authorized_legacy_flow_ids=AsyncMock(return_value=set()),
            get_authorized_extra_file_scopes=AsyncMock(return_value=set()),
            apply_global_variable_defaults=AsyncMock(side_effect=lambda data, _: data),
            caller_may_act_as_owner=AsyncMock(return_value=False),
        ),
        patch("lfx.graph.graph.base.otel_trace", None),
        patch("lfx.base.models.unified_models.get_llm", return_value=FakeListChatModel(responses=["hello"])),
    ):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://local") as client:
            (await client.post(f"/run/{flow.id}", json={"session_id": "run-session"})).raise_for_status()
            (await client.post(f"/webhook/{flow.id}", json={"text": "Hello"})).raise_for_status()
            (task,) = tasks
            assert await task is not None
        await endpoints.simple_run_flow(
            flow, endpoints.SimplifiedAPIRequest(session_id="local-session"), api_key_user=user
        )
    flush_and_shutdown(*providers)


if __name__ == "__main__":
    asyncio.run(main())
