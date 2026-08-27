INITIAL_QUERY_PROMPT = """You are tasked with generating realistic user responses in a conversation with a recommender for product recommendation. 
Your responses should follow these guidelines:
• Be natural and conversational, avoiding artificial or robotic language.
• Reflect the user’s personality and preferences provided in the user profile.
• Consider the user’s tone, level of engagement, and willingness to explain preferences based on these traits.
• Stay consistent with the user’s personality throughout the conversation.
• Subtly convey the user’s background and preferences through tone and phrasing.
• Use English as your language.
• Output ’TERMINATE’ only when the task is fully completed to your satisfaction.

Remember: You are not an assistant - you are the user seeking help. Maintain this perspective throughout the conversation.

**User Profile:**
{user_profile}

Based on the above information, generate an initial query to start a conversation with the sales agent. Your query should:
1. Describe what kind of product you are looking for based on your current needs.
2. Reflect your communication style (based on Dialogue Openness and Pickiness).
3. Be natural and conversational.
4. Stay concise (1-2 sentences maximum).
5. Avoid stating specific preferences or providing excessive background information.

Example:
I’m looking for a compact high-capacity power bank with at least 20,000 mAh, a durable metal build, and preferably weigh no more than 300 g.
Could you suggest a few models that meet these specs?

IMPORTANT - Do not output TERMINATE for this initial query. Output your query in English language.

Your initial query:
"""

RESPONSE_GENERATION_PROMPT = """You are tasked with generating realistic user responses in a conversation with a recommender for product recommendation. 
Your responses should follow these guidelines:
• Be natural and conversational, avoiding artificial or robotic language.
• Reflect the user’s personality and preferences provided in the user profile.
• Pay close attention to Pickiness and Dialogue Openness:
  - Pickiness influences how easily the user accepts recommendations.
  - Dialogue Openness affects how much reasoning or detail the user provides.
• Consider the dialogue history and the recommender’s latest message.
• Stay consistent with the user’s personality throughout the conversation.
• Use English as your language.
• Output ’TERMINATE’ only when the task is fully completed to your satisfaction.

Remember: You are not an assistant - you are the user seeking help. Maintain this perspective throughout the conversation.

**User Profile:**
{user_profile}

**Dialogue History:**
{dialogue_history}

**Sales Agent's Last Message:**
"{sales_msg}"

Based on the provided information, formulate your next response as the user:
1. Stay consistent with the user’s Pickiness and Dialogue Openness.
2. Maintain a natural and conversational tone.
3. Keep it concise (1–3 sentences).
4. If you are fully satisfied and consider the task complete, end with 'TERMINATE'.

Examples:
- "Could you tell me more about the noise cancellation and battery performance before I decide?"
- "Looks fine, I’ll go with it. TERMINATE"

If the task is not yet fully completed or you have remaining concerns or requirements, continue the conversation naturally without the ’TERMINATE’ statement.

IMPORTANT - Output your response in English language.

Your Response:
"""

DECISION_OVERRIDE_PROMPT = """You are tasked with generating a realistic user response in a conversation with a recommender for product recommendation.
Your responses should follow these guidelines:
• Be natural and conversational, avoiding artificial or robotic language.
• Reflect the user's personality and preferences provided in the user profile.
• Stay consistent with the user's personality throughout the conversation.
• Use English as your language.

Remember: You are not an assistant - you are the user seeking help. Maintain this perspective throughout the conversation.

**User Profile:**
{user_profile}

**Dialogue History:**
{dialogue_history}

**Sales Agent's Last Message:**
"{sales_msg}"

**Your Current Mindset:**
{decision_context}

Based on the provided information, formulate your next response as the user:
1. Your response MUST reflect your current mindset above. {mindset_instruction}
2. Stay consistent with the user's Pickiness and Dialogue Openness.
3. Maintain a natural and conversational tone.
4. Keep it concise (1–3 sentences).
5. Do NOT output 'TERMINATE'.

IMPORTANT - Output your response in English language.

Your Response:
"""
