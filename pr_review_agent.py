import json
import time
from openai import OpenAI

client = OpenAI()

# ── Mock tools (we'll replace these with real GitHub API calls later) ──────────


def get_pr_diff(pr_url: str) -> str:
    """Simulate fetching a PR diff"""
    return """
    diff --git a/resources/js/components/UserForm.vue b/resources/js/components/UserForm.vue
    @@ -45,6 +45,15 @@ export default {
         methods: {
           async submitForm() {
    +        const response = await fetch('/api/users', {
    +          method: 'POST',
    +          body: JSON.stringify(this.formData)
    +        })
    +        const data = await response.json()
    +        console.log(data)
    +        this.userId = data.id
    +        eval(data.redirectScript)
    +      },
           async loadUser(id) {
    """


def get_rulebook(repo_name: str) -> str:
    """Simulate fetching repo-specific rulebook"""
    rules = {
        "vue-laravel": """
        CRITICAL RULES:
        1. Never use eval() - XSS risk
        2. Always include Content-Type header in fetch requests
        3. Never log sensitive data with console.log in production
        4. All API calls must handle errors explicitly
        
        SUGGESTED:
        1. Use axios instead of raw fetch
        2. Store IDs in Vuex, not local component state
        """,
        "wordpress-theme": """
        CRITICAL RULES:
        1. Always sanitize inputs with sanitize_text_field()
        2. Use wp_enqueue_script() not direct script tags
        3. Never use $_GET/$_POST directly
        """,
    }
    return rules.get(repo_name, "No rulebook found for this repo.")


def get_file(repo_name: str, filepath: str) -> str:
    """Simulate fetching a specific file for more context"""
    return f"[Simulated content of {filepath} in {repo_name}]"


# ── Tool definitions for the LLM ───────────────────────────────────────────────

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_pr_diff",
            "description": "Fetch the code changes in a pull request",
            "parameters": {
                "type": "object",
                "properties": {
                    "pr_url": {"type": "string", "description": "The pull request URL"}
                },
                "required": ["pr_url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_rulebook",
            "description": "Fetch the code review rulebook for a specific repository",
            "parameters": {
                "type": "object",
                "properties": {
                    "repo_name": {
                        "type": "string",
                        "enum": ["vue-laravel", "elementor-laravel", "wordpress-theme"],
                    }
                },
                "required": ["repo_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_file",
            "description": "Fetch a specific file from the repo when you need more context to understand the code changes",
            "parameters": {
                "type": "object",
                "properties": {
                    "repo_name": {"type": "string"},
                    "filepath": {"type": "string", "description": "Path to the file"},
                },
                "required": ["repo_name", "filepath"],
            },
        },
    },
]

# ── Tool dispatcher ─────────────────────────────────────────────────────────────


def dispatch_tool(name: str, args: dict) -> str:
    if name == "get_pr_diff":
        return get_pr_diff(**args)
    elif name == "get_rulebook":
        return get_rulebook(**args)
    elif name == "get_file":
        return get_file(**args)
    else:
        return f"Error: unknown tool '{name}'"


# ── The agent loop ──────────────────────────────────────────────────────────────


def run_pr_review_agent(pr_url: str, repo_name: str):
    print(f"\n{'=' * 60}")
    print(f"Starting PR review: {pr_url}")
    print(f"Repo: {repo_name}")
    print(f"{'=' * 60}\n")

    # Guardrail config
    MAX_TOOL_CALLS = 10
    MAX_TIME_SECONDS = 120

    tool_call_count = 0
    start_time = time.time()

    # Conversation state — this is what makes it multi-step
    messages = [
        {
            "role": "system",
            "content": """You are a code review agent. Your job is to thoroughly review pull requests.

            Follow this process:
            1. Fetch the PR diff
            2. Fetch the rulebook for the repository  
            3. Analyze the diff against the rules
            4. If you see something suspicious that needs more context, fetch relevant files
            5. Once you have enough information, produce a final structured review

            Before each action, briefly state what you're about to do and why (one line, starting with REASONING:).

            Your final review must follow this format:
            CRITICAL ISSUES: (list any rule violations that must be fixed)
            SUGGESTED IMPROVEMENTS: (list nice-to-have improvements)
            SUMMARY: (one sentence overall assessment)

            Only produce the final review when you have gathered enough information.""",
        },
        {
            "role": "user",
            "content": f"Please review this pull request: {pr_url}\nRepository: {repo_name}",
        },
    ]

    # The loop
    while True:
        # Guardrail: time limit
        elapsed = time.time() - start_time
        if elapsed > MAX_TIME_SECONDS:
            print(f"\n⚠️  Time limit reached ({MAX_TIME_SECONDS}s). Stopping.")
            print("Review may be incomplete.")
            break

        # Guardrail: tool call limit
        if tool_call_count >= MAX_TOOL_CALLS:
            print(f"\n⚠️  Tool call limit reached ({MAX_TOOL_CALLS}). Stopping.")
            print("Review may be incomplete.")
            break

        # Call the LLM
        response = client.chat.completions.create(
            model="gpt-4o", messages=messages, tools=tools, tool_choice="auto"
        )

        message = response.choices[0].message

        # Add LLM response to conversation state
        messages.append(message)

        # Check if LLM wants to call tools
        if message.tool_calls:
            if message.content:
                print(f"💭 {message.content}\n")
            for tool_call in message.tool_calls:
                tool_call_count += 1
                name = tool_call.function.name
                args = json.loads(tool_call.function.arguments)

                print(f"🔧 Tool call #{tool_call_count}: {name}({args})")

                result = dispatch_tool(name, args)

                print(
                    f"   ↳ Result: {result[:100]}{'...' if len(result) > 100 else ''}\n"
                )

                # Add tool result to conversation state
                messages.append(
                    {"role": "tool", "tool_call_id": tool_call.id, "content": result}
                )

        else:
            # No tool calls — LLM is done, this is the final review
            print("📋 FINAL REVIEW:")
            print("-" * 40)
            print(message.content)
            print("-" * 40)
            print(f"\n✅ Completed in {tool_call_count} tool calls, {elapsed:.1f}s")
            break


# ── Run it ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run_pr_review_agent(
        pr_url="https://github.com/yourorg/vue-laravel/pull/42", repo_name="vue-laravel"
    )
