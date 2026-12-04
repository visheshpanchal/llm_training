from typing import List, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class SFTRecord(BaseModel):
    messages: List[Message] = Field(min_length=2)

    @field_validator("messages")
    @classmethod
    def ends_with_assistant(cls, messages):
        if messages[-1].role != "assistant":
            raise ValueError("last message must be from assistant")
        return messages


class RLHFRecord(BaseModel):
    prompt: str = Field(min_length=1)
    chosen: str = Field(min_length=1)
    rejected: str = Field(min_length=1)

    @model_validator(mode="after")
    def chosen_differs(self):
        if self.chosen.strip() == self.rejected.strip():
            raise ValueError("chosen and rejected are identical")
        return self


class RLVRRecord(BaseModel):
    prompt: str = Field(min_length=1)
    answer: str = Field(min_length=1)
