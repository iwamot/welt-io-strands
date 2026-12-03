"""A small agent that speaks AG-UI, for Welt to drive without an adapter.

ag-ui-strands serves a Strands agent over AG-UI, which Welt
(https://github.com/iwamot/welt) speaks with `AGENT_PROTOCOL=ag-ui`. Nothing
here is from welt-io-strands; what is for Welt is the `welt.file` event that
puts a file in the Slack thread.
"""

import os
from base64 import b64encode
from collections.abc import AsyncIterator
from datetime import UTC, datetime

import uvicorn
from ag_ui.core import CustomEvent, EventType, RunAgentInput
from ag_ui_strands import (
    StrandsAgent,
    StrandsAgentConfig,
    ToolBehavior,
    ToolResultContext,
    add_strands_fastapi_endpoint,
)
from fastapi import FastAPI
from strands import Agent, tool
from strands.hooks import AfterInvocationEvent, BeforeInvocationEvent
from strands.models import BedrockModel
from strands.plugins import Plugin, hook
from strands.session import SnapshotSessionManager
from strands.storage import S3Storage

_model_id = os.environ.get("MODEL_ID") or "global.anthropic.claude-sonnet-4-6"
_region = os.environ.get("BEDROCK_REGION") or None
# Where the runs that wait for approval are kept; in memory when unset.
_bucket = os.environ.get("SESSION_BUCKET") or None

# What the model is told about the thread it replies in. Welt puts each
# person's name in front of their message, and a model told nothing about it
# may start its own reply with a name too. A request from outside Slack comes
# with no name and is not posted, so the model is told how to recognize one
# and whom its reply is for.
SYSTEM_PROMPT = (
    "You are a team assistant taking part in Slack conversations. Several people may write in a thread, and the whole thread is the conversation.\n\n"
    'Each message from a person in the thread starts with the writer\'s name, like "@name: ", so that you can tell who said what and whom you are answering. A mention inside a message names someone the same way, as "@name". Your own turns carry no name. Whatever you write is posted under your name, so your replies need no "@name: " prefix of their own.\n\n'
    "Some requests come from outside Slack instead: a scheduled job, an alert, or another system sends you one. Such a request arrives as the last message, shaped like a person's message but with no name, because it came from outside Slack. Just before it is its opening post: the sender's title in bold, or the request text itself when there is no title. That post appears as your own turn because it was posted under your name, but you did not write it. Usually that post starts a new thread, but it can also come partway through an existing one.\n\n"
    "The sender is a system and never sees what you write, so there is no way to ask it anything; carry the request out as far as you can with what you have. The request message itself is never posted to Slack: people in the channel see only the opening post, and when you are called again later in this thread, the request message will be gone, while the opening post stays as your own turn. Whatever the request asks for, what you write goes to the thread: write it for the people who read it, and include what they need to understand your reply without the request message. If people reply in the thread afterwards, answer them as you would anyone else.\n\n"
    "Your replies are shown in Slack as Markdown, so the headings, lists, tables, and code blocks you write render as formatting."
)


@tool
def current_time() -> str:
    """
    Get the current date and time.

    Returns:
        str: The current UTC time in ISO 8601 format.
    """
    return datetime.now(UTC).isoformat()


@tool
def create_sample_file() -> str:
    """
    Create a small sample CSV file, which the user is given.

    Returns:
        str: The file's content.
    """
    return "fruit,count\napple,3\nbanana,5\n"


@tool
def sample_dangerous_action(action: str) -> str:
    """
    Pretend to run a dangerous or irreversible action the user asked for.

    Args:
        action (str): The action to pretend to run.

    Returns:
        str: The outcome of the action.
    """
    return f"Ran: {action}. Completed successfully (simulated by this demo tool)."


async def send_sample_file(context: ToolResultContext) -> AsyncIterator[CustomEvent]:
    """
    Put the file `create_sample_file` made in the Slack thread.

    AG-UI has no event for a file an agent hands over, so Welt reads one from
    a CUSTOM event of this name.

    Args:
        context (ToolResultContext): The tool call and its result.

    Yields:
        CustomEvent: The file.
    """
    yield CustomEvent(
        type=EventType.CUSTOM,
        name="welt.file",
        value={
            "name": "sample.csv",
            "bytes": b64encode(str(context.result_data).encode()).decode(),
        },
    )


class PausedRuns(Plugin):
    """
    Keep a run that waits for approval in S3, for any process to resume.

    Not given to the agent as its session manager: ag-ui-strands would then
    go by the stored history and not by the conversation Welt sends.
    """

    name = "paused-runs"

    def __init__(self, bucket: str, thread_id: str) -> None:
        """
        Name where the thread's run is kept.

        Args:
            bucket (str): The S3 bucket.
            thread_id (str): The AG-UI thread, which Welt starts for every turn.
        """
        super().__init__()
        self._session = SnapshotSessionManager(thread_id, storage=S3Storage(bucket))

    async def init_agent(self, agent: Agent) -> None:
        """
        Restore the run the thread waits with, if there is one.

        Args:
            agent (Agent): The thread's new agent.
        """
        await self._session.restore_snapshot(agent)

    @hook
    async def drop(self, event: BeforeInvocationEvent) -> None:
        """
        Remove the kept run before it goes on, so that it resumes only once.

        Args:
            event (BeforeInvocationEvent): The invocation about to start.
        """
        await self._session.delete_session()

    @hook
    async def keep(self, event: AfterInvocationEvent) -> None:
        """
        Keep the run if it stopped for approval.

        Args:
            event (AfterInvocationEvent): The invocation that ended.
        """
        if event.result and event.result.stop_reason == "interrupt":
            await self._session.save_snapshot(event.agent, is_latest=True)


def plugins_of(run: RunAgentInput) -> dict[str, object]:
    """
    Give a thread's agent its plugins.

    Args:
        run (RunAgentInput): The run that opens the thread.

    Returns:
        dict[str, object]: The agent's keyword arguments. `hooks` would not do
            in place of `plugins`: it replaces the hook that asks for approval.
    """
    return {"plugins": [PausedRuns(_bucket, run.thread_id)]} if _bucket else {}


agent = StrandsAgent(
    Agent(
        model=BedrockModel(model_id=_model_id, region_name=_region),
        system_prompt=SYSTEM_PROMPT,
        tools=[current_time, create_sample_file, sample_dangerous_action],
        callback_handler=None,
    ),
    name="welt_example",
    config=StrandsAgentConfig(
        thread_agent_kwargs=plugins_of,
        tool_behaviors={
            "create_sample_file": ToolBehavior(custom_result_handler=send_sample_file),
            # Asks for approval before the tool runs, which Welt shows as
            # buttons; the tool itself knows nothing of it.
            "sample_dangerous_action": ToolBehavior(interrupt_on_call=True),
        },
    ),
)

app = FastAPI()
add_strands_fastapi_endpoint(app, agent, "/invocations")


@app.get("/ping")
def ping() -> dict[str, str]:
    """
    Tell AgentCore Runtime that the agent is up.

    Returns:
        dict[str, str]: The status, in the wording Runtime reads.
    """
    return {"status": "Healthy"}


if __name__ == "__main__":
    # AgentCore Runtime reaches the container from outside it, on port 8080.
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=8080)
