import asyncio
import os
from dotenv import load_dotenv
from ddgs import DDGS
from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient

# Load environment variables from .env file into os.environ
load_dotenv()


# 1. Define the tool: AutoGen reads the function name, type hints, and docstring
def search_weather_news(city: str) -> str:
    """Search the web for the latest weather forecast and weather news for a given city.

    Args:
        city: The name of the city to get weather news for.

    Returns:
        A formatted string containing top web and news search snippets.
    """
    try:
        with DDGS() as ddgs:
            web_results = ddgs.text(f"{city} current weather forecast", max_results=3)
            news_results = ddgs.news(f"{city} weather news", timelimit="w", max_results=2)

        snippets = []
        for item in web_results:
            snippets.append(f"[Forecast] {item.get('title')}: {item.get('body')}")
        for item in news_results:
            snippets.append(f"[News] {item.get('title')}: {item.get('body')}")

        return "\n".join(snippets) if snippets else f"No weather results found for {city}."
    except Exception as e:
        return f"Search failed: {e}"


async def main() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("OPENAI_API_KEY not found. Check your .env file.")

    # 2. Initialize the OpenAI model client (automatically reads OPENAI_API_KEY)
    model_client = OpenAIChatCompletionClient(model="gpt-4o-mini")

    # 3. Create the AutoGen agent and attach the tool
    weather_agent = AssistantAgent(
        name="weather_news_agent",
        model_client=model_client,
        tools=[search_weather_news],
        reflect_on_tool_use=True,
        system_message=(
            "You are a Weather News assistant. When given a city, always use the "
            "`search_weather_news` tool to fetch live weather and news updates. "
            "Respond strictly in 3 short lines covering: "
            "Line 1: Current temperature & conditions, "
            "Line 2: Short-term forecast, "
            "Line 3: Latest local weather news or advisory."
        ),
    )

    # 4. Take a city from the user and run the agent
    city = input("Enter a city name: ").strip()
    result = await weather_agent.run(task=f"Give me the weather news for {city}.")

    print("\n--- Weather Report ---")
    print(result.messages[-1].content)

    await model_client.close()


if __name__ == "__main__":
    asyncio.run(main())