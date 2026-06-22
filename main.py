from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama

load_dotenv()  # Load environment variables from .env file


def main():
    print("Hello from langchain-course!")

    information = """The labs are selling you tokens. Tokens are a commodity, and increasingly so. The gap between frontier models has been closing, open-weight models are catching up fast, and the price-per-million-tokens chart has been on a steady downward slope for two years. The labs know this. They can see the same chart you can.

    So their next move is to capture you at the harness, and you can watch them all making it at once. Claude Agent SDK, OpenAI's Agents API, Vertex AI Agent Builder. All the same shape. If they own the orchestration layer your business logic lives in, you keep consuming their tokens even when a better, cheaper, or more appropriate model exists somewhere else.

    They have no commercial incentive to make their harness a great experience for running competitors' models alongside their own. CloudFormation never had a reason to provision GCP resources at parity. Claude Agent SDK has no reason to make calling GPT, Gemini, or Llama feel first-class. From the lab's perspective, making competitors' models work well inside their harness costs revenue. They aren't going to.

    The harness lock-in is going to be harder to unwind than the model lock-in itself, because the harness is where your business logic lives.
    """
    
    summary_template = """
    Summarize the information {information} in 2 sentences.
    """

    summary_prompt_template = PromptTemplate(
        input_variables=["information"],
        template=summary_template,
    )

    llm = ChatOllama(temperature=0.1, model="gemma3:4b-cloud")
    chain = summary_prompt_template | llm

    response = chain.invoke(input={"information": information})
    print(response.content)


if __name__ == "__main__":
    main()
