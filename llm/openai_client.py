"""The only module that talks to the language model.

It knows nothing about finance, chunks, or retrieval. Give it two prompts,
get text back. That is what makes swapping in Azure OpenAI a small change.
"""

import openai


def get_client():
    """Build the OpenAI client. The key is read from the environment."""
    return openai.OpenAI()

def complete(client, model, system_prompt, user_prompt):
    """Send one request and return the reply as plain text."""
    response = client.responses.create(
        model=model,
        max_output_tokens=16000,
        instructions=system_prompt,
        input=[{"role": "user", "content": user_prompt}],
    )
    return response.output_text

def complete_structured(client, model, system_prompt, user_prompt, schema):
    """Send one request and return a validated instance of `schema`."""
    response = client.responses.parse(
        model=model,
        max_output_tokens=16000,
        instructions=system_prompt,
        input=[{"role": "user", "content": user_prompt}],
        text_format=schema,
    )
    return response.output_parsed

