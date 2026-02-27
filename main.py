import json
import os
from dotenv import load_dotenv
from openai import OpenAI
from tools import calculator, reverse_text, word_count

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

tools = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "a tool",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number", "description": "First number"},
                    "b": {"type": "number", "description": "Second number"},
                    "operation": {
                        "type": "string",
                        "enum": ["add", "subtract", "multiply", "divide"],
                        "description": "The operation to perform",
                    },
                },
                "required": ["a", "b", "operation"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "reverse_text",
            "description": "Reverses a string",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "The string to reverse"}
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "word_count",
            "description": "Counts the number of words in a string",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "The string to count words in",
                    }
                },
                "required": ["text"],
            },
        },
    },
]


KNOWN_TOOLS = {"calculator", "reverse_text", "word_count"}
REQUIRED_ARGS = {
    "calculator": ["a", "b", "operation"],
    "reverse_text": ["text"],
    "word_count": ["text"],
}
VALID_OPERATIONS = {"add", "subtract", "multiply", "divide"}


def validate_tool_call(tool_name, arguments):
    if tool_name not in KNOWN_TOOLS:
        return False, f"Unknown tool: '{tool_name}'"

    for arg in REQUIRED_ARGS[tool_name]:
        if arg not in arguments:
            return False, f"Missing required argument: '{arg}'"

    if tool_name == "calculator":
        if not isinstance(arguments["a"], (int, float)):
            return (
                False,
                f"Argument 'a' must be a number, got {type(arguments['a']).__name__}",
            )
        if not isinstance(arguments["b"], (int, float)):
            return (
                False,
                f"Argument 'b' must be a number, got {type(arguments['b']).__name__}",
            )
        if arguments["operation"] not in VALID_OPERATIONS:
            return (
                False,
                f"Invalid operation: '{arguments['operation']}'. Must be one of {sorted(VALID_OPERATIONS)}",
            )

    return True, None


def dispatch_tool(tool_name, arguments):
    try:
        if tool_name == "calculator":
            return calculator(**arguments)
        elif tool_name == "reverse_text":
            return reverse_text(**arguments)
        elif tool_name == "word_count":
            return word_count(**arguments)
        else:
            return f"Unknown tool: {tool_name}"
    except Exception as e:
        return f"Error: {e}"


def run(user_message):
    messages = [{"role": "user", "content": user_message}]

    response = client.chat.completions.create(
        model="gpt-4o-mini", messages=messages, tools=tools
    )

    message = response.choices[0].message

    # Did the LLM want to call a tool?
    if message.tool_calls:
        messages.append(message)

        for tool_call in message.tool_calls:
            tool_name = tool_call.function.name
            arguments = json.loads(tool_call.function.arguments)

            print(f"Tool called: {tool_name}")
            print(f"Arguments: {arguments}")

            is_valid, error = validate_tool_call(tool_name, arguments)
            if not is_valid:
                result = f"Tool call failed validation: {error}"
            else:
                result = dispatch_tool(tool_name, arguments)

            print(f"Result: {result}")

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": str(result)
            })

        final_response = client.chat.completions.create(
            model="gpt-4o-mini", messages=messages, tools=tools
        )

        return final_response.choices[0].message.content
    else:
        return message.content


if __name__ == "__main__":
    print(run("what's 15 and 27?"))
    print(run("calculate the result"))
    print(run("reverse this number: 42"))
