from typing import ClassVar

from langchain.embeddings import GPT4AllEmbeddings
from langchain.llms import GPT4All

from genoss.entities.chat.chat_completion import ChatCompletion
from genoss.entities.chat.message import Message
from genoss.llm.local.base_local import BaseLocalLLM


class Gpt4AllLLM(BaseLocalLLM):
    name: str = "gpt4all"
    description: str = "GPT4ALL"
    model_path: str = "./local_models/ggml-gpt4all-j-v1.3-groovy.bin"

    _llm_cache: ClassVar[dict[str, GPT4All]] = {}
    _embeddings_cache: ClassVar[dict[str, GPT4AllEmbeddings]] = {}

    def generate_answer(self, messages: list[Message]) -> ChatCompletion:
        if self.model_path not in self._llm_cache:
            self._llm_cache[self.model_path] = GPT4All(
                model=self.model_path,  # pyright: ignore reportPrivateUsage=none
            )
        llm = self._llm_cache[self.model_path]
        return self._chat_completion_from_langchain_llm(llm=llm, messages=messages)

    def generate_embedding(self, embedding: str | list[str]) -> list[float]:
        if "default" not in self._embeddings_cache:
            self._embeddings_cache["default"] = (
                GPT4AllEmbeddings()
            )  # pyright: ignore reportPrivateUsage=none
        gpt4all_embd = self._embeddings_cache["default"]
        embedding_to_str = " ".join(embedding)
        return gpt4all_embd.embed_query(embedding_to_str)
