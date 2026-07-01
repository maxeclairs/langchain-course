from dotenv import load_dotenv

load_dotenv()

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from tavily import TavilyClient

tavily = TavilyClient()

@tool
def search(query: str) -> str:
    """Tool that searches the web for a query and returns the results.
    Args:
        query: The query to search for.
    Returns:
        The search results.
    """
    print(f"Searching for: {query}")
    return tavily.search(query=query)

llm = ChatOllama(model="gemma4:cloud")
tools = [search]
agent = create_agent(model=llm, tools=tools)




def main():
    # print("Hello from langchain-course!")
    result = agent.invoke({"messages": HumanMessage(content="Search for the job posting for AI Engineer on langchain and langgraph")})
    print(result)



if __name__ == "__main__":
    main()
