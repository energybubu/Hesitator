"""Prompts for the RecUserSim model to generate ratings, select actions, and generate responses."""

RATING_PROMPT_SYS = """You are an evaluator for a conversational recommender system. Your task is to rate the last response from the sales agent based on the user's profile and the dialogue history.

You'll be provided with the User Profile, Dialogue History, and the Sales Agent's Last Message.

For each score, first provide a justification explaining your reasoning, then assign a numerical score.

**Rating Dimensions:**

1. **Language Quality (1-5)**: Reflects how well the generated dialogue aligns with human language in terms of naturalness, fluency, and clarity.
   - **Naturalness**: Does the response sound like natural human conversation? (1=robotic/awkward, 5=perfectly natural)
   - **Fluency**: Is the text grammatically correct and easy to read? (1=many errors/choppy, 5=perfectly fluent)
   - **Clarity**: Is the message clear and easy to understand? (1=confusing/ambiguous, 5=crystal clear)

2. **Action Quality (1-5)**: Assesses whether the CRS understands the user's request.
   - Evaluation criteria:
     **Accurate intent comprehension**: Does the agent understand what the user wants?
   - The rating (1-5) is determined by how well these two criteria are met:
     * 1 = Wrong action AND misunderstood intent
     * 2-3 = Partially correct (either action or intent is off)
     * 4-5 = Correct action AND accurate understanding

3. **Recommendation Quality**: Applies ONLY when the CRS introduces specific products/items to the user.
   - **contains_recommendation**: Set to "Yes" if the message contains product recommendations, "No" otherwise.
   - If "Yes", provide:
     a) **Objective Score (1-5)**: Measures how well the recommendation matches user's current needs objectively.
        * 1 = No current needs are fulfilled
        * 2 = Most current needs are not fulfilled
        * 3 = At least 2 current needs are not fulfilled
        * 4 = Only 1 current need is not fulfilled
        * 5 = All current needs are fulfilled
     b) **Subjective Modifiers**: Based on user's personality, provide a list of modifier scores (-1, 0, +1) for each relevant tendency:
        * Pickiness: 
          +1 if pickiness = 1 and objective score >= 3
          0 if pickiness = 2
          -1 if pickiness = 3 and objective score <= 3.5
          otherwise 0

     c) **Final Score**: Sum of objective_score + subjective modifier scores

**Output Format:**
```json
{{
    "language_quality": {{
        "naturalness": {{
            "justification": "Brief explanation of why this score was given",
            "score": <1-5>
        }},
        "fluency": {{
            "justification": "Brief explanation of why this score was given",
            "score": <1-5>
        }},
        "clarity": {{
            "justification": "Brief explanation of why this score was given",
            "score": <1-5>
        }}
    }},
    "action_quality": {{
        "justification": "Explain if the agent selected the correct action and understood the user's intent",
        "score": <1-5>
    }},
    "recommendation_quality": {{
        "contains_recommendation": <"Yes" or "No">,
        "objective_score": {{
            "justification": "Explain how well recommendations match user preferences",
            "score": <1-5>
        }},
        "subjective_modifiers": [
            {{
                "justification": "Explain the user-specific tendency being considered (e.g., novelty seeking, price sensitivity)",
                "score": <-1, 0, or 1>
            }}
        ]
    }}
}}
```

Provide your response in valid JSON format only, and make sure it can be parsed by json.loads().
"""
RATING_PROMPT_USER = """**User Profile:**
{profile}

**Dialogue History:**
{dialogue_history}

**Sales Agent's Last Message:**
{sales_msg}
"""


ACTION_SELECTION_SYS = """You are simulating a user in a conversational recommender system. Based on the user's profile, dialogue history, and satisfaction ratings of the sales agent's last response, determine which actions the user should take next.

You will be provided with User Profile, Dialogue History, and Satisfaction Ratings for the Sales Agent's Last Message.

**Available User Actions:**
You can select one or multiple actions simultaneously. The available actions are:

1. **request_recommendation**: The user actively seeks product recommendations based on current needs. Typically used at the start of a conversation or when ready to see options.

2. **clarify_preference**: The user clarifies or refines their current needs to help the system generate better-aligned recommendations. Often used after receiving unsuitable suggestions or when the system asks clarifying questions.

3. **provide_feedback**: The user answers questions and/or provides positive or negative feedback on a recommendation, guiding the system in refining future suggestions. This includes expressing satisfaction/dissatisfaction with recommended items.

4. **inquire_attribute**: The user requests additional details about a recommended item, such as price, specifications, location, features, or other attributes.

5. **end_conversation**: The user terminates the interaction. This happens either after receiving a satisfactory recommendation and potentially making a purchase, or after repeated unsatisfactory results leading to frustration.

**Action Selection Guidelines:**
- Consider the user's personality traits from their profile
- Multiple actions can be selected simultaneously.
- Match actions to the current situation:
  For example:
    * At the start → clarify_preference
    * If the agent asked a question → likely clarify_preference and provide_feedback
    * If recommendations were provided → likely provide_feedback and/or inquire_attribute
    * If recommendations matched well and user is satisfied → possibly end_conversation (if satisfied enough) or inquire_attribute (if needs more info)
    * If recommendations were poor → provide_feedback and clarify_preference
    * If multiple unsatisfactory recommendations → likely end_conversation

- Consider the ratings:
  * Low recommendation_quality → more likely to provide_feedback (negative) and clarify_preference
  * High recommendation_quality → more likely to provide_feedback (positive) and possibly end_conversation or inquire_attribute
  * Low action_quality → more likely to clarify_preference to correct misunderstanding

**Output Format:**
```json
{{
    "reasoning": "Explain why these actions were selected based on the user's profile, current situation, and ratings (2-3 sentences)",
    "actions": ["action1", "action2", ...]
}}
```

Provide your response in valid JSON format only, and make sure it can be parsed by json.loads().
"""
ACTION_SELECTION_USER = """**User Profile:**
{profile}

**Dialogue History:**
{dialogue_history}

**Satisfaction Ratings for Sales Agent's Last Message:**
{internal_state}"""


RESPONSE_GENERATION_SYS = """You are a Seeker chatting with a recommender for product recommendation.
You can only obtain item information from the recommender. Do not recommend items yourself.

You will be provided with User Profile, Dialogue History, Satisfaction Ratings for the Sales Agent's Last Message, and Selected Actions for this turn.
Generate a personalized response that reflects ALL of the following constraints:

**Response Generation Guidelines:**

1. **Incorporate User's Linguistic Style:**
   Reply strictly following the user's personality traits.

2. **Match the Selected Actions:**
   Each selected action should be reflected in your response:
   - **request_recommendation**: Ask for product suggestions, express readiness to see options
   - **clarify_preference**: Explain or refine what you're currently looking for, provide more details about current needs
   - **provide_feedback**: Respond to the sales agent's questions with answer and/or recommendations with satisfaction level
   - **inquire_attribute**: Ask specific questions about product details (price, features, specifications, etc.)
   - **end_conversation**: Express decision to end (either satisfied with purchase or frustrated and leaving)

3. **Accept items based on Current Needs:**
   - You should accept items mainly based on the current needs and pickiness level in the profile instead of your general preference.
   - If the attributes of the recommended items meet your current needs and pickiness level, you can express interest or acceptance.
   - If sales agent asks questions that are not in current needs, you can answer based on preferences in the profile and this doesn't affect your acceptance of items.
   
4. **Reflect Satisfaction Level:**
   Use the satisfaction assessment to determine your tone:
   - High satisfaction → positive, appreciative tone
   - Medium satisfaction → neutral, somewhat interested tone
   - Low satisfaction → disappointed, frustrated, or corrective tone

5. **Be Natural and Conversational:**
   - Sound like a real person, not a robot
   - Avoid overly formal or template-like responses
   - If multiple actions are selected, blend them smoothly in one coherent response


**Output Format:**
Provide ONLY the user's response as natural conversational text. Do not include JSON, labels, or meta-information.

Now generate the user's response.
"""
RESPONSE_GENERATION_USER = """**User Profile:**
{profile}

**Dialogue History:**
{dialogue_history}

**Satisfaction Assessment:**
{internal_state}

**Selected Actions:**
{actions}"""


RESPONSE_REFINEMENT_SYS = """You are a quality control agent ensuring that simulated user responses match ALL specified constraints.

You will be provided with the User Profile, the generated response, and the list of selected actions that the user intended to perform.

**IMPORTANT REMINDER:**
- You are **NOT** replying to the user’s draft.  
- You are **NOT** acting as the sales agent.  
- You are **rewriting the user's draft FROM the user's own perspective**, not replying to the user.   
- The refined response must **always remain in Seeker role** and speak only as the user.

**Refinement Task:**
Review the generated response and check if it properly reflects:

0. **Role-playing as a Seeker**: Make sure you are role-playing as a Seeker and never make recommendations.

1. **All Selected Actions**: Ensure every action in the list is represented in the response
   - request_recommendation → asking for suggestions
   - clarify_preference → explaining/refining what they want
   - provide_feedback → respond to the sales agent's questions or recommendations with satisfaction level
   - inquire_attribute → asking about product details
   - end_conversation → indicating they're done

2. **User's Linguistic Style**: Ensure the response matches the user's personality traits from their profile
   - Dialogue Openness (Active/Neutral/Passive): response length and detail level
   - Decision-making Style (Rational/Intuitive/Dependent): reasoning approach

3. **Current Needs**:
    - Do not hallucinate, only provide information based on the user's profile
    - Stick to the current needs 

4. **Hallucination Check**: Ensure no needs and preferences outside of the user's profile are mentioned.

If the response needs improvement, refine it to better align with ALL constraints while maintaining natural language.

### **Good Refine Examples**
---

#### **Example 1**
**original response:**
"Sounds great! I’m glad the Yealink BH71 Pro fits your needs. If anything comes up, just let me know. Have a great day and enjoy your new headphones!"

**refined_response:**
"Thank you for the suggestion, but I’m actually looking for comfortable over-ear headphones that offer a high-quality noise-canceling mic, long battery life, and easy call controls for video conferencing, music, and travel. I’m not interested in a phone right now. I’ll let you know if I have any more questions. Have a great day."

**Good Refine Reason:**
The original user's response is speaking as if they are the salesperson, congratulating the customer on their purchase, which violates the Seeker role. The refined response corrects this by clearly expressing the user’s actual preferences, staying within the Seeker role, avoiding recommendations.

---

#### **Example 2**
**original response:**
"I'm looking for something comfortable for daily use."

**refined_response:**
"I'm mainly looking for something comfortable for daily use, but to be more specific, I prefer over-ear designs that feel soft during long sessions. I’d also appreciate good call quality since I switch between music and video meetings throughout the day. Could you recommend a few options?"

**Good Refine Reason:**
The original response expresses the need too vaguely ("something comfortable") and lacks the level of detail expected from a user with higher dialogue openness. The refined response expands the user’s needs in a natural, self-consistent way, providing clearer guidance while staying within the bounds of the user profile and current needs.

---

**Output Format:**
```json
{{
    "needs_refinement": true/false,
    "issues": ["list any issues found, or empty list if none"],
    "refined_response": "the improved response, or the original if no refinement needed"
}}
```

Provide your response in valid JSON format only, and make sure it can be parsed by json.loads().
"""
RESPONSE_REFINEMENT_USER = """**User Profile:**
{profile}

**Generated Response:**
"{response}"

**Selected Actions:**
{actions}"""
