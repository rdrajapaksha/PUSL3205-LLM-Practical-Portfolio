"""Small LangChain tool-calling loop shared by the lab scripts."""

from typing import Callable, Iterable
from langchain_ollama import ChatOllama
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from src.config import OLLAMA_BASE_URL, OLLAMA_MODEL

ApprovalHandler = Callable[[str, dict], bool]


def make_llm(model_name: str | None = None) -> ChatOllama:
    """Create the local Ollama chat model."""
    return ChatOllama(
        model=model_name or OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0,
    )


def run_agent_turn(
    user_input: str,
    tools: Iterable,
    system_prompt: str,
    history: list | None = None,
    approval_handler: ApprovalHandler | None = None,
    max_iterations: int = 6,
    model_name: str | None = None,
) -> tuple[str, list]:
    """Run one agent turn and return the answer plus updated chat history."""
    tool_list = list(tools)
    tool_map = {tool.name: tool for tool in tool_list}
    llm = make_llm(model_name).bind_tools(tool_list)
    messages = [SystemMessage(content=system_prompt)]
    if history:
        messages.extend(history[-12:])
    messages.append(HumanMessage(content=user_input))

    for _ in range(max_iterations):
        response = llm.invoke(messages)
        messages.append(response)
        calls = getattr(response, "tool_calls", []) or []
        if not calls:
            answer = response.content
            if isinstance(answer, list):
                answer = "\n".join(str(part) for part in answer)
            return str(answer).strip(), messages[1:]

        for call in calls:
            name = call.get("name", "")
            args = call.get("args", {}) or {}
            call_id = call.get("id", "tool-call")
            tool = tool_map.get(name)
            if tool is None:
                result = f"Tool error: '{name}' is not available."
            elif approval_handler and not approval_handler(name, args):
                result = "Action cancelled because the user did not approve it."
            else:
                try:
                    result = tool.invoke(args)
                except Exception as exc:  # Keep the agent loop alive after a tool error.
                    result = f"Tool error: {type(exc).__name__}: {exc}"
            messages.append(ToolMessage(content=str(result), tool_call_id=call_id))

    return "The agent reached its tool-call limit. Please try a simpler request.", messages[1:]


def run_chat(tools: Iterable, system_prompt: str, approval_handler: ApprovalHandler | None = None):
    """Start a simple terminal chat session."""
    print("\nAI Agent is ready. Type 'exit' to stop.\n")
    history = []
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSession ended.")
            break
        if user_input.lower() in {"exit", "quit", "q"}:
            print("Goodbye.")
            break
        if not user_input:
            continue
        try:
            answer, history = run_agent_turn(
                user_input=user_input,
                tools=tools,
                system_prompt=system_prompt,
                history=history,
                approval_handler=approval_handler,
            )
            print(f"\nAgent: {answer}\n")
        except Exception as exc:
            print(f"\nAgent error: {type(exc).__name__}: {exc}")
            print("Check that Ollama is running and the selected model is installed.\n")
