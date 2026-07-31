import os

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()


def _coerce_content(value):
    if value is None:
        return ""
    if hasattr(value, "content"):
        return value.content or ""
    if isinstance(value, list):
        return "\n".join(getattr(item, "content", str(item)) for item in value)
    return str(value)


class FallbackLLM:
    def __init__(self, fallback_text="No LLM API key configured. Returning a safe placeholder response."):
        self.fallback_text = fallback_text

    def invoke(self, value):
        return AIMessage(content=f"{self.fallback_text}\n\n{_coerce_content(value)}")


class AdaptiveLLM:
    def __init__(self, providers, fallback_text="The configured AI providers are unavailable right now. Returning a safe placeholder response."):
        self.providers = providers
        self.fallback_text = fallback_text

    def invoke(self, value):
        last_error = None
        for provider in self.providers:
            try:
                response = provider.invoke(value)
                if response is not None:
                    return response
            except Exception as exc:
                last_error = exc

        return AIMessage(content=f"{self.fallback_text}\n\n{_coerce_content(value)}\n\nLast error: {last_error}")


class SimpleAgent:
    def __init__(self, system_prompt, user_template, llm):
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", user_template),
        ])
        self.llm = llm

    def invoke(self, payload):
        try:
            latest = payload.get("messages", [])[-1] if payload.get("messages") else ""
            if isinstance(latest, tuple) and len(latest) >= 2:
                query = latest[1]
            else:
                query = str(latest)

            messages = self.prompt.format_messages(query=query)
            try:
                response = self.llm.invoke(messages)
            except Exception as exc:
                return {"messages": [AIMessage(content=f"Unable to generate a response right now. {exc}")]}

            text = response.content if hasattr(response, "content") else str(response)
            return {"messages": [AIMessage(content=text)]}
        except Exception as exc:
            return {"messages": [AIMessage(content=f"Unable to process request. {exc}")]}


class PromptChain:
    def __init__(self, prompt, llm):
        self.prompt = prompt
        self.llm = llm

    def invoke(self, values):
        messages = self.prompt.format_messages(**values)
        try:
            response = self.llm.invoke(messages)
        except Exception as exc:
            return f"Unable to generate a response right now. {exc}"

        return response.content if hasattr(response, "content") else str(response)


def build_llm():
    providers = []

    claude_api_key = os.getenv("claude_API_KEY") or os.getenv("ANTHROPIC_API_KEY")
    if claude_api_key:
        try:
            os.environ["ANTHROPIC_API_KEY"] = claude_api_key
            providers.append(ChatAnthropic(model="claude-3-5-sonnet-latest", temperature=0))
        except Exception:
            pass

    google_api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if google_api_key:
        try:
            providers.append(ChatGoogleGenerativeAI(model="gemini-3.5-flash", api_key=google_api_key, temperature=0))
        except Exception:
            pass

    if providers:
        return AdaptiveLLM(providers)

    return FallbackLLM()


llm = build_llm()


def build_search_agent():
    return SimpleAgent(
        "You are a careful research assistant. Summarize the topic clearly and factually.",
        "Research this topic and provide a concise but useful summary.\n\nTopic: {query}",
        llm,
    )


def build_reader_agent():
    return SimpleAgent(
        "You are a document reader. Extract the most relevant content from the provided source and summarize it.",
        "Read and summarize the following content.\n\nSource: {query}",
        llm,
    )


writer_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert research writer. Write clear, structured and insightful reports."),
    ("human", """Write a detailed research report on the topic below.

Topic: {topic}

Research Gathered:
{research}

Structure the report as:
- Introduction
- Key Findings (minimum 3 well-explained points)
- Conclusion
- Sources (list all URLs found in the research)

Be detailed, factual and professional."""),
])

writer_chain = PromptChain(writer_prompt, llm)

critic_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a sharp and constructive research critic. Be honest and specific."),
    ("human", """Review the research report below and evaluate it strictly.

Report:
{report}

Respond in this exact format:

Score: X/10

Strengths:
- ...
- ...

Areas to Improve:
- ...
- ...

One line verdict:
..."""),
])

critic_chain = PromptChain(critic_prompt, llm)