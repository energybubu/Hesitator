"""Pydantic schemas for Hesitator user agent."""

from pydantic import BaseModel, Field


class ActionResponseSchema(BaseModel):
    """Schema for action and response."""

    actions: list[str] = Field(
        default_factory=list, description="List of selected user actions"
    )
    response: str = Field(default="", description="Generated user response")


class RefinedResponseSchema(BaseModel):
    """Schema for refined response output."""

    needs_refinement: bool = Field(
        default=False,
        description="Indicates whether the response needs refinement",
    )
    issues: list[str] = Field(
        default_factory=list,
        description="List of issues found in the response, or empty list if none",
    )
    refined_response: str = Field(
        default="",
        description="The improved response, or the original if no refinement needed",
    )
