# AG-UI Agent

A Strands agent that speaks [AG-UI](https://docs.ag-ui.com), served by [ag-ui-strands](https://pypi.org/project/ag-ui-strands/). Welt talks to it without an adapter, so this example does not use welt-io-strands. See Welt's [Agents That Speak AG-UI](https://github.com/iwamot/welt/blob/v0.12.0/docs/ag-ui.md).

It can tell the time, put a file in the thread, and ask for approval before a tool runs.

## Run Locally

Download the single-file agent and start it with [uv](https://docs.astral.sh/uv/):

```sh
curl -O https://raw.githubusercontent.com/iwamot/welt-io-strands/main/examples/ag-ui/main.py
uv run --with ag-ui-strands --with uvicorn --with "botocore[crt]" main.py
```

The server listens on port 8080. Connect Welt using its [local Quick Start](https://github.com/iwamot/welt/tree/v0.12.0#quick-start), with `AGENT_PROTOCOL=ag-ui` in Welt's environment. AWS credentials are resolved through the standard SDK chain; `botocore[crt]` supports credentials from `aws login`.

`MODEL_ID` defaults to `global.anthropic.claude-sonnet-4-6`. `BEDROCK_REGION` selects the model's region; unset, it follows `BedrockModel`'s normal region resolution. Enable access to the selected model in Amazon Bedrock.

Ask "Give me a sample file" for a file, and "Run a dangerous action: restart staging" for the approval buttons.

## Approvals

The agent holds a run that waits for approval in memory, so an approval is lost when the process exits or AgentCore Runtime recycles the session. Name an S3 bucket in `SESSION_BUCKET` to keep it there as well, so that whichever process receives the answer can resume it. Nothing is kept of the turns that do not wait.

Create the bucket, and let S3 remove the runs nobody answers after a week:

```sh
aws s3 mb 's3://<session-bucket>' --region '<region>'
aws s3api put-bucket-lifecycle-configuration --bucket '<session-bucket>' \
  --lifecycle-configuration '{"Rules":[{"ID":"expire-paused-runs","Filter":{"Prefix":"session/"},"Status":"Enabled","Expiration":{"Days":7}}]}'
```

The agent needs `s3:ListBucket` on the bucket, and `s3:GetObject`, `s3:PutObject`, and `s3:DeleteObject` on its objects under `session/`.

## Deploy

For AgentCore Runtime, set `HOST=0.0.0.0` and the runtime's protocol to `AGUI`, as in [Deploy AG-UI servers in AgentCore Runtime](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-agui.html).
