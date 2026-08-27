"""Pydantic schemas for the Decision Module (item selection & hesitation)."""

from pydantic import BaseModel, Field


class BasicRatingSchema(BaseModel):
    """Schema for basic objective rating (ablation: replaces item selector)."""

    contains_recommendation: bool = Field(
        default=False,
        description="Indicates whether the sales agent provided recommendations",
    )
    objective_score: dict = Field(
        default={"justification": "", "score": 0},
        description="Objective score (1-5) measuring how well recommendations match user's current needs",
    )


class SelectedItemSchema(BaseModel):
    contain_recommendations: bool = Field(
        default=False,
        description="Indicates whether the sales agent provided recommendations",
    )
    eba_surviving_items: list[str] = Field(
        default=[],
        description="List of item names that survived EBA filtering",
    )
    eba_elimination_reason: str = Field(
        default="",
        description="Explanation of which items were eliminated and why",
    )
    item_attribute_scores: dict[str, dict[str, float]] = Field(
        default={},
        description="Attribute scores for each surviving item: {item_name: {attr_name: score}}",
    )


class DecisionTaskDifficultySchema(BaseModel):
    """Indicator 1: Decision Task Difficulty"""

    number_of_attributes: dict = Field(
        default={"score": 2.0, "justification": ""},
        description="Score 1-3: Dimensions on which products are differentiated (1=≤2, 3=6+)",
    )
    presentation_format_complexity: dict = Field(
        default={"score": 2.0, "justification": ""},
        description="Score 1-3: Organization and clarity of options (1=simple, 3=complex)",
    )


class ChoiceSetComplexitySchema(BaseModel):
    """Indicator 2: Choice Set Complexity"""

    presence_of_dominant_option: dict = Field(
        default={"score": 2.0, "justification": ""},
        description="Score 1-3: Availability of clearly superior option (1=clear dominant, 3=no dominant)",
    )
    attribute_alignability: dict = Field(
        default={"score": 2.0, "justification": ""},
        description="Score 1-3: How options relate (1=highly alignable, 3=highly complementary)",
    )


# class PreferenceUncertaintySchema(BaseModel):
#     """Indicator 3: Preference Uncertainty"""

#     product_specific_expertise: dict = Field(
#         default={"score": 2.0, "justification": ""},
#         description="Score 1-3: Knowledge about product category (1=expert, 3=novice)",
#     )
#     articulated_ideal_point: dict = Field(
#         default={"score": 2.0, "justification": ""},
#         description="Score 1-3: Well-defined preferences (1=highly articulated, 3=unclear)",
#     )


class AssortmentSizeSchema(BaseModel):
    """Indicator 3: Assortment Size"""

    number_of_options: dict = Field(
        default={"score": 2.0, "justification": ""},
        description="Score 1-3: Total number of options presented (1=small, 3=large)",
    )


class HesitationSchema(BaseModel):
    """Schema for choice overload assessment and hesitation decision"""

    decision_task_difficulty: DecisionTaskDifficultySchema = Field(
        default_factory=DecisionTaskDifficultySchema,
        description="Factor 1: Decision Task Difficulty assessment",
    )
    choice_set_complexity: ChoiceSetComplexitySchema = Field(
        default_factory=ChoiceSetComplexitySchema,
        description="Factor 2: Choice Set Complexity assessment",
    )
    assortment_size: AssortmentSizeSchema = Field(
        default_factory=AssortmentSizeSchema,
        description="Factor 3: Assortment Size assessment",
    )

    # preference_uncertainty: PreferenceUncertaintySchema = Field(
    #     default_factory=PreferenceUncertaintySchema,
    #     description="Factor 3: Preference Uncertainty assessment",
    # )
