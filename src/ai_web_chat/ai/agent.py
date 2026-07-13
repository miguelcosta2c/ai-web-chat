from collections.abc import AsyncGenerator
from datetime import UTC, datetime

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq

load_dotenv()


class Agent:
    def __init__(self) -> None:
        self.prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "Você é um assistente virtual prestativo. \
                    Converse em portugues. Data atual: {data}",
                ),
                MessagesPlaceholder(variable_name="history"),
                ("human", "{input}"),
            ]
        )
        self.llm = ChatGroq(model="llama-3.3-70b-versatile")
        self.chain = self.prompt | self.llm | StrOutputParser()

        self._history: list[BaseMessage] = []

    async def astream(self, message: str) -> AsyncGenerator[str]:
        answer = ""
        async for chunk in self.chain.astream(
            {
                "input": message,
                "history": self._history,
                "data": datetime.now(tz=UTC).isoformat(),
            }
        ):
            answer += chunk
            yield chunk
        self._history += [HumanMessage(message), AIMessage(answer)]
