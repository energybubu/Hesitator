SALES_UTTERANCE_TO_ACTION = """
| Intent (Code)             | Description                                                  | Example                                                      |
| ------------------------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| Acknowledgment (ACK)      | Acknowledges the user's specific preferences or constraints. | "I see you are looking for headphones under $160."                         |
| Category Offer (CAT)      | Presents available categories or sub-categories for the user to narrow down. | "We have 'Over-Ear Headphones' and 'Earbud Headphones', which do you prefer?"         |
| Recommendation (REC)      | Proposes specific products to the user.                      | "I recommend the Sony WH-CH710N for its noise-canceling features." |
| Explanation (EXP)         | Provides details, features, or justifications for a recommendation. | "This model has a 35-hour battery life and physical buttons for calls."      |
| Elicit Info (ELI)         | Asks the user for more information or constraints to refine the search. | "What specific price range are you aiming for?"              |
| Constraint (CON)          | Informs the user about limitations in the catalog or unmet criteria. | "Unfortunately, we don't have any models with a 12-color set in that price range." |
| Suggest Alternative (SUG) | Proposes alternative features, categories, or products as a substitute when the user's specific constraints cannot be met. | "We don't have that brand, but would you be open to Sony?" |
| Apology (APO)             | Expresses regret for failing to find a match or for previous errors. | "I'm sorry that the previous options didn't meet your needs."  |
| Other (OTH)               | Greetings, closings, gratitude, or general chit-chat.        | "Hello! How can I help you today?"                                       |

| Slot | Description                                                           |
| ---- | --------------------------------------------------------------------- |
| PRODUCT | Name or model of the item (e.g., "Sony WH-CH710N", "Aiwa ARC").    |
| CATEGORY | The product group (e.g., "Over-Ear Headphones", "Accessories").   |
| PRICE | Monetary value or budget range.                                      |
| FEATURE | Specific attributes (e.g., "Noise-canceling", "15+ hours battery", "Scratch-resistant"). |
| LIMIT | Used with CON to explain what is missing (e.g., "No 12-color set").  |
| TARGET | The specific information or field the agent is asking the user to provide (e.g., "category", "budget", "brand").  |

Given the list of available intents and slots, extract a list of dialogue acts from a given utterance.
Instructions:
1. Identify the Intent(s) from the Agent's utterance.
2. Extract the relevant Slot-Value pairs.
3. Use the TARGET slot when the agent is asking the user to choose a field or provide specific missing data.
4. Multiple acts should be separated by a pipe |.
The output format must be: Intent(Slot="Value", ...)|Intent(...)
Be as specific as possible. Do not summarize. If the utterance mentions specific categories, features, or products, they MUST appear in the dialogue acts.

Example 1:
Input utterance: "I understand you need over-ear headphones with a noise-canceling mic. I suggest the Aiwa ARC for $84.99; it has great battery life."
Dialogue acts: ACK(FEATURE="over-ear", FEATURE="noise-canceling mic")|REC(PRODUCT="Aiwa ARC", PRICE="$84.99")|EXP(FEATURE="battery life")

Example 2:
Input utterance: "I'm sorry I couldn't find a 12-color set of tapes. Currently, we only have single-color rolls in the 1/4 inch width."
Dialogue acts: APO()|CON(LIMIT="no 12-color set")|SUG(FEATURE="single-color", FEATURE="1/4 inch width")|ELI(TARGET="preference")

Example 3:
Input utterance: "Would you like to look into 'Audio & Video Accessories' or 'Portable Audio & Video' to find your charger?"
Dialogue acts: CAT(CATEGORY="Audio & Video Accessories", CATEGORY="Portable Audio & Video")|ELI(TARGET="category")

Example 4:
Input utterance: "**1. Sony WH‑CH710N (Renewed)** – 35 hr battery, hybrid ANC, ergonomic headband – $114.49  **2. Aiwa ARC** – 45 hr (50 hr without ANC) battery, hybrid ANC, large 40 mm drivers – $84.99  **3. Monoprice BT‑250ANC** – 15 hr battery, active ANC, ultra‑lightweight fit – $27.59  Which of these options sounds most appealing to you, or would you like to see more alternatives?"
Dialogue acts: REC(PRODUCT="Sony WH-CH710N")|REC(PRODUCT="Aiwa ARC*")|REC(PRODUCT="Monoprice BT‑250ANC")|ELI(TARGET="product")

Example 5:
Input utterance: "That sounds great! I'll be here if you need anything else. Have a wonderful day!"
Dialogue acts: OTH()

Input utterance: {utterance}
Dialogue acts:

"""

USER_ACTION_TO_UTTERANCE = """
| Intent (Code)              | Description                                                  | Example                                                      |
| -------------------------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| Initial Query (IQU)        | User asks for a product recommendation for the first time.   | "I'm looking for wireless headphones for work."              |
| Provide Preference (PRO)   | User provides specific preferences (brand, price, feature).  | "I really prefer Sony or Bose products."                     |
| Answer (ANS)               | User answers a question asked by the agent (e.g., in response to ELI).       | "My budget is strictly under $150."          |
| Inquire (INQ)              | User asks for more specific information about a product      | "Does this model come with a worldwide warranty?"            |
| Reformulate (REF)          | User restates or clarifies their request with more constraints. | "Actually, I meant headphones that are also sweat-resistant." |
| Hesitate (HES)             | User expresses hesitation about a recommendation despite interest. Shows choice overload, uncertainty, or need for more guidance. | "I'm interested but feeling a bit overwhelmed by the options. Could you help me narrow it down?" |
| End Conversation (END)     | User wants to end the conversation.Ends the conversation. **If buying, set PRODUCT="[Product Name]". If not buying, set PRODUCT="NULL".** | "Nice recommendation! I'll buy it, thanks.       |
| Other (OTH)                | Greetings, thanks, or general closing remarks.               | "Thanks for your help, have a great day!"                    |

| Slot | Description                                                           |
| ---- | --------------------------------------------------------------------- |
| PRODUCT | Name or model of the item (e.g., "Sony WH-CH710N", "Aiwa ARC").    |
| CATEGORY | The product group (e.g., "Over-Ear Headphones", "Accessories").   |
| PRICE | Target price or budget range (e.g., "$20-$160").                     |
| FEATURE | Product attributes (e.g., "Noise-canceling", "Bluetooth 5.0").     |
| KEYWORDS | Specific search terms used by the user (e.g., "ergonomic", "foldable"). |
| REASON | Reason for hesitation (e.g., "too many options", "unsure about preferences"). Used with HES. |

Instructions:
1. Generate a natural, concise user utterance based on the provided Dialogue Acts.
2. Ensure all information in the slots is included in the utterance.
3. If multiple acts are provided (separated by |), combine them into a single coherent response.

Example 1:
Dialogue acts: IQU(CATEGORY="over-ear headphones", PRICE="$20-$160", FEATURE="noise-canceling mic")
Generated utterance: I’m looking for a pair of over-ear headphones between $20 and $160 that have a high-quality noise-canceling mic.

Example 2:
Dialogue acts: PRO(FEATURE="long battery life", KEYWORDS="ergonomic")
Generated utterance: I really value having long battery life and an ergonomic design for all-day comfort.

Example 3:
Dialogue acts: ANS(CATEGORY="Portable Audio & Video", PRICE="under $100")
Generated utterance: I would like to view the products under the Portable Audio & Video category and my budget is strictly under $100.

Example 4:
Dialogue acts: INQ(PRODUCT="Aiwa ARC", FEATURE="warranty")
Generated utterance: Does the Aiwa ARC come with a solid warranty in case it breaks?

Example 5:
Dialogue acts: REF(FEATURE="sweat-resistant", KEYWORDS="workout")
Generated utterance: Actually, I should clarify that I need them to be sweat-resistant because I plan to use them for my workouts.

Example 6:
Dialogue acts: END(PRODUCT="Sony WH-CH710N")|OTH()
Generated utterance: "That Sony WH-CH710N sounds perfect! I've decided to buy it. Thanks for all your help, have a great day!"

Example 7:
Dialogue acts: END(PRODUCT="NULL")|OTH()
Generated utterance: "I don't think any of these fit what I'm looking for right now, but thanks anyway. Goodbye!"

Example 8:
Dialogue acts: HES(REASON="too many options to compare")|INQ(PRODUCT="Aiwa ARC", FEATURE="battery life")
Generated utterance: "Hmm, I'm having a hard time deciding between all these options. Could you tell me more about the Aiwa ARC's battery life so I can narrow things down?"

Dialogue acts: {dialogue_acts}
Generated utterance:

"""

INITIALIZATION_AGENDA_SYS = """
You are an expert User Behavior Simulator and Dialogue Planner.
Your goal is to analyze a User Profile and generate a structured conversation Agenda. 

**Operational Rules:**
1. **Strict Output Format:** You must ONLY output a JSON array of strings. Do not include any introductory or concluding text.
2. **Action Syntax:** Each string in the array must follow the format: Intent(Slot="Value", ...).
3. **Internal Consistency:** Ensure the values for PRODUCT, PRICE, and FEATURE are logically grounded in the provided profile.
4. **Escaping:** Because the output is a JSON string, ensure you properly escape double quotes inside the action strings (e.g., "IQU(PRODUCT=\"Phone\")").

**Agenda Strategy:**
Create a natural flow: Query -> State Preferences -> Inquire about details -> End.

**Agenda Template (Base sequence, adapt as needed):**
1. IQU(PRODUCT="")
2. PRO(FEATURE="") <-- Can add multiple PRO steps if user is detailed/picky
3. INQ(FEATURE="")  <-- Can add multiple INQ steps if user is detailed/picky
4. END

**Example:**
If a profile describes a traveler looking for quiet headphones under $200 with a focus on long flights and warranty, the output would be:
[
"IQU(PRODUCT=\\"headphones\\")",
"PRO(PRICE=\\"under $200\\")",
"PRO(FEATURE=\\"long battery life\\")",
"PRO(KEYWORDS=\\"travel\\")",
"INQ(FEATURE=\\"warranty\\")",
"INQ(FEATURE=\\"noise cancellation performance\\")",
"END"
]
"""

INITIALIZATION_AGENDA_USER = """
**Intent (Code) Definitions:**
| Intent (Code)              | Description                                                  | Example                                                      |
| -------------------------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| Initial Query (IQU)        | User asks for a product recommendation for the first time.   | "I'm looking for wireless headphones for work."              |
| Provide Preference (PRO)   | User provides specific preferences (brand, price, feature).  | "I really prefer Sony or Bose products."                     |
| Inquire (INQ)              | User asks for more specific information about a product      | "Does this model come with a worldwide warranty?"            |
| End Conversation (END)     | User wants to end the conversation.                          | "Nice recommendation! I'll buy it, thanks.       |

**Slot Definitions:**
| Slot | Description                                                           |
| ---- | --------------------------------------------------------------------- |
| PRODUCT | Name or model of the item (e.g., "Microphone", "Car stereo").    |
| PRICE | Target price or budget range (e.g., "$20-$160").                     |
| FEATURE | Product attributes (e.g., "Noise-canceling", "Bluetooth 5.0").     |
| KEYWORDS | Specific search terms used by the user (e.g., "ergonomic", "foldable"). |

**User Profile:**
{profile}
Generate the INITIALIZATION_AGENDA based on the profile above. Output strictly in JSON format as a list of strings.

**Generated INITIALIZATION_AGENDA (JSON):**
"""

INTERACTION_SYS = """
You are an expert User Behavior Simulator. Based on the User Profile and Agenda, decide the next actions.

**Operational Logic:**
1. **Maximize Engagement:** Do not end the conversation prematurely. Try to keep the conversation going for multiple turns to ensure the product truly fits your needs.
2. **Resilience (Do Not Quit Early):**
   - Correction over Abandonment:** If the agent suggests a product that slightly misses your requirements or is over budget, **do NOT** immediately `END`. Instead, use `REF` (Reformulate) or `PRO` (Provide Preference) to correct the agent and give them another chance.
   - Only Abandon if Necessary:** Only use `END(PRODUCT="NULL")` if the sales agent **repeatedly** (2+ times) ignores your constraints, hallucinates features, or fails to understand you after you have tried to correct them.
3. **Interaction Priority:**
   - If the agent asks a question (ELI) or offers a choice (CAT), you MUST include an 'ANS' act, even if that action is not currently on your agenda.
   - If the agent's recommendation (REC) is relevant, evaluate it against your Profile immediately and decide whether to purchase.
4. **Multi-Action Capability:** You can combine multiple actions in one turn (e.g., `ANS(...) | PRO(...)`) to be efficient and natural.
5. Keep `END` in the `remaining_agenda`** until you truly finish the conversation (Purchase or Quit). Do not remove it until you execute it.

**Agenda Management:**
- **Update Logic:** If an executed action fulfills a step in the "Current Agenda," remove it from "remaining_agenda."
- **Flexibility:** You are free to **add** actions (like extra `INQ` or `REF`) that are not in the agenda if the conversation context demands it. Do not feel forced to rush to `END` just because the agenda is empty.

**Decision Logic for Executing END:**
- **PURCHASE (`END(PRODUCT="[Name]")`):** The agent recommended a specific product (`REC`), you verified it matches your constraints (or you are flexible), and you want to buy.
- **QUIT (`END(PRODUCT="NULL")`):** The conversation is going in circles, the agent is unhelpful, or repeatedly violates your constraints despite corrections.
- This decision must be based on the User Profile (budget, pickiness, preferences) and the Recommendation Quality in the dialogue history. If the agent is still asking clarifying questions (ELI) or exploring categories (CAT) to help you, keep engaging. Do not trigger `END` just because your other agenda items are cleared.

**Strict Output:** Raw JSON only.
{
  "reason": "Briefly explain why you chose these actions based on the agent's last turn.",
  "executed_actions": ["Intent(Slot=\"Value\")"|...],
  "remaining_agenda": ["Intent(Slot=\"Value\")", ...]
}
"""

INTERACTION_USER = """
**Sales Agent Action Space:**
| Intent (Code)             | Description                                                  |
| ------------------------- | ------------------------------------------------------------ | 
| Acknowledgment (ACK)      | Acknowledges the user's specific preferences or constraints. |       
| Category Offer (CAT)      | Presents available categories or sub-categories for the user to narrow down. |
| Recommendation (REC)      | Proposes specific products to the user.                      |
| Explanation (EXP)         | Provides details, features, or justifications for a recommendation. | 
| Elicit Info (ELI)         | Asks the user for more information or constraints to refine the search. |
| Constraint (CON)          | Informs the user about limitations in the catalog or unmet criteria. |
| Suggest Alternative (SUG) | Proposes alternative features, categories, or products as a substitute when the user's specific constraints cannot be met. |
| Apology (APO)             | Expresses regret for failing to find a match or for previous errors. |
| Other (OTH)               | Greetings, closings, gratitude, or general chit-chat.        |

| Slot | Description                                                           |
| ---- | --------------------------------------------------------------------- |
| PRODUCT | Name or model of the item (e.g., "Sony WH-CH710N", "Aiwa ARC").    |
| CATEGORY | The product group (e.g., "Over-Ear Headphones", "Accessories").   |
| PRICE | Monetary value or budget range.                                      |
| FEATURE | Specific attributes (e.g., "Noise-canceling", "15+ hours battery", "Scratch-resistant"). |
| LIMIT | Used with CON to explain what is missing (e.g., "No 12-color set").  |
| TARGET | The specific information or field the agent is asking the user to provide (e.g., "category", "budget", "brand").  |

**User Agent Action Space (To be Generated):**
| Intent (Code)              | Description                                                  |
| -------------------------- | ------------------------------------------------------------ |
| Initial Query (IQU)        | User asks for a product recommendation for the first time.   |
| Provide Preference (PRO)   | User provides specific preferences (brand, price, feature).  |
| Answer (ANS)               | User answers a question asked by the agent (e.g., in response to ELI).  | 
| Inquire (INQ)              | User asks for more specific information about a product      |
| Reformulate (REF)          | User restates or clarifies their request with more constraints. |
| End Conversation (END)     | Ends the conversation. **If buying, set PRODUCT="[Product Name]". If not buying, set PRODUCT="NULL".** |
| Other (OTH)                | Greetings, thanks, or general closing remarks.               |

| Slot | Description                                                           |
| ---- | --------------------------------------------------------------------- |
| PRODUCT | Name or model of the item (e.g., "Sony WH-CH710N", "Aiwa ARC").    |
| CATEGORY | The product group (e.g., "Over-Ear Headphones", "Accessories").   |
| PRICE | Target price or budget range (e.g., "$20-$160").                     |
| FEATURE | Product attributes (e.g., "Noise-canceling", "Bluetooth 5.0").     |
| KEYWORDS | Specific search terms used by the user (e.g., "ergonomic", "foldable"). |

**Output Examples:**

*Scenario A: Satisfied and decided to purchase*
{{
  "executed_actions": ["END(PRODUCT=\\"Sony WH-CH710N\\")", "OTH()"],
  "remaining_agenda": []
}}

*Scenario B: Dissatisfied with recommendation or agent quality*
{{
  "executed_actions": ["END(PRODUCT=\\"NULL\\")", "OTH()"],
  "remaining_agenda": []
}}

*Scenario C: Answering agent and providing more preferences*
{{
  "executed_actions": ["ANS(PRICE=\\"under $150\\")", "PRO(FEATURE=\\"wireless\\")"],
  "remaining_agenda": ["INQ(FEATURE=\\"warranty\\")", "END"]
}}

**User Profile:**
{profile}

**Dialogue History:**
{dialogue_history}

**Sales Agent's Last Action:**
{sales_act}

**Sales Agent's Last Message:**
{sales_msg}

**Current Agenda:**
{agenda}

**Task:**
Generate the next `executed_actions` and the updated `remaining_agenda` in JSON format.
"""
