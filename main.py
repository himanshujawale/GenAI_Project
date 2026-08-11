from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
# from langchain.agents import create_agent, AgentExecutor
# from langchain.agents.factory import create_agent
# from langchain.agents import AgentExecutor
# from langchain.agents import create_tools_calling_agent
# from langchain.agents.agent import AgentExecutor
# Example (depending on package layout)
from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
from tools import search_tool, wiki_tool, save_tool
from langchain_core.tools import Tool

# from langchain.agents import create_tool_calling_agent
# from langchain.agents.agent_executor import AgentExecutor

load_dotenv()

class ResearchResponse(BaseModel):
    topic:str
    summary:str
    sources:list[str]
    tools_used: list[str]


llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
# llm2 = ChatAnthropic(model="claude-haiku-4-5-20251001")
# response = llm.invoke("what is the meaning of LLM?")
# response2 = llm2.invoke("what is the indian gdp?")
# print(response.content)
# # print(response2.content)
parser =PydanticOutputParser(pydantic_object=ResearchResponse)

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            you are researcch assistant that will help genereate a research paper.
            answer the user query and use nescessary tools text\n{format_instructions}
            """,

        ),
        ("placeholder", "{chat_histroy}"),
        ("human","{query}"),
        ("placeholder","{agent_scratchpad}"),
         
    ]
).partial(format_instructions=parser.get_format_instructions())

# response = llm.invoke("what is the meaning of LLM?")imp
# print(response.content)

#creating create_tool_calling_agents
# ADDING PREBUILT TOOLS

tools =[search_tool, wiki_tool, save_tool]
agent = create_tool_calling_agent(
    llm = llm,
    prompt=prompt,
    tools=tools
)

agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
query=input("what can i help you research? ")
raw_response = agent_executor.invoke({"query":query})
# print(raw_response)

try:
    structured_response = parser.parse(raw_response.get("output")[0]["text"])
    print(structured_response)
except Exception as e:
    print("Error parsing response", e, "Raw Response -", raw_response)    

#  TOOLS are things that llm/agent can use that we can either write ourself or we can bring in from things like the langchain community hub

