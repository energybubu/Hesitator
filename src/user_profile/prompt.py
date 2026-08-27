PREFERENCE_PROMPT = """Your role is to reflect on your experience as a customer who has purchased a product.
You will be provided with your own review, rating, and the item description.
Based on this information, analyze your general preferences.

1. Identify and Describe What the User Generally Likes:
- Look for patterns in the review that indicate positive aspects you tend to prefer in products.
- Describe the features, qualities, or characteristics you value most.

2. Identify and Describe What the User Generally Dislikes:
- Look for any recurring negative points or features you tend to dislike.
- Describe aspects such as poor quality, bad value for money, difficulties in use, or any specific features that you consistently find unappealing.

3. Summarize the User’s General Preferences:
- Combine the information from the likes and dislikes.
- Provide a coherent summary of your general preferences, focusing on the most important and representative features.

Rules:
- Focus purely on the preferences as expressed through the review, rating, and item description.
- Do not mention the item name directly. Instead, describe its key attributes.

Here are the item descriptions, ratings and reviews:
{reviews_text}

Output Format:
{{
  "Preference": "I generally prefer...."
}}
"""


OPENNESS_PROMPT = """Your role is to reflect on your experience as a customer who has purchased a product. 
You will be provided with your own reviews. Determine how openly you express your opinions and preferences 
based on your reviews:

- Active: You like to share detailed reasons and explanations for your preferences.
- Neutral: You state your opinions, but you don't go into much details.
- Passive: You provide simple responses without offering explanations or reasoning.

[Inputs]
Here are the reviews:
{reviews_text}

Output in JSON Format:
{{
    "reason": "30 words explaining the classification",
    "Dialogue Openness": "Active/Neutral/Passive"
}}
"""

DECISION_PROMPT = """Your role is to reflect on your experience as a customer who has purchased a product.
You will be provided with your own review, rating, and the item description.
Based on this information, you are to analyze your purchase reason:

Task:
1. Analyze Your Purchase Reason:
- Reflect on why you made this purchase.
- Consider the factors mentioned in the review, rating, and product description.
- What was the primary reason that led you to buy this product? Did you rely on specific features,
emotions, price, or opinions from others?
- Do not mention the item name directly. Instead, describe its key attributes.

2. Determine Your Decision-making Style:
- Based on the Purchase Reason, determine the most suitable decision-making style from the
following options:
- Intuitive: Your decision was based on how you felt or your previous experiences,
rather than analyzing all the details.
- Dependent: Your decision was guided by others’ rather than your own detailed analysis.
- Rational: You focused on product details, compared options, and logically analyzed
the decision before purchasing.

3. Overall Decision-making Style:
- Determine the most dominant decision-making style based on all of the items you reviewed.

Here are the item descriptions, ratings and reviews:
{reviews_text}

Output in JSON Format:
{{
    "analysis": {{
        "Item 1 ID": {{
            "purchase_reason": "30 words explaining the purchase reason",
            "decision_making_style": "Intuitive/Dependent/Rational"
        }},
        "Item 2 ID": {{
            "purchase_reason": "30 words explaining the purchase reason",
            "decision_making_style": "Intuitive/Dependent/Rational"
        }},
        ...
    }},
    "overall_decision_making_style": "Intuitive/Dependent/Rational"
}}
"""


DECISION_IMPORTANCE_PROMPT = """
You are an expert in product decision analysis. Your task is to determine the decision importance level (1-5) of a product based on how much purchasing it impacts a buyer's life.

## Decision Importance Scale (1–5)
- **1 — Minimal Impact**: Low-cost, easily replaceable, minimal consequence if incorrect.
- **2 — Low Impact**: Affordable items; wrong choice causes mild inconvenience; usually returnable.
- **3 — Moderate Impact**: Mid-priced items or products requiring research; moderate inconvenience if incorrect.
- **4 — High Impact**: Expensive, essential, or difficult-to-return items; significantly affects daily life.
- **5 — Critical Impact**: Wrong choice leads to severe consequences (health, safety, or high financial loss); irreversible or non-returnable items.

## Evaluation Criteria
Consider the following indicators:
- **Non-returnable / non-refundable** (hazardous materials, digital downloads, custom-made items)
- **Health or safety impact** (e.g., baby car seats, medical devices)
- **Hard to replace or irreversible purchase** (installation-required items, custom furniture)
- **High price or essential daily necessity** (smartphones, refrigerators, major appliances)
- **Long-term contracts or high switching costs**

## Task
Analyze the following product information and determine:
1. The decision importance level (1–5)
2. Short reasoning referencing key factors above

Product information:
{item_info}

Output your analysis JSON Format:
{{
  "Decision Importance": "<1-5>",
  "Reason": "<brief explanation>"
}}
"""


INVOLVEMENT_PROMPT = """
You are an expert in consumer behavior analysis. Your task is to determine the involvement level (1–5) of the customer’s last purchased item, based on the patterns in their purchase history.

## Definition of Involvement Level
Rate involvement purely by how strongly the last item aligns with established customer interests, lifestyle patterns, and repeated purchase themes.

- **1 — Very Low**: No meaningful relation to past purchases or lifestyle signals.
- **2 — Low**: Slight or incidental relation; weak alignment with prior behavior.
- **3 — Moderate**: Noticeable relevance; partially fits recurring themes or usage needs.
- **4 — High**: Strong alignment with repeated categories, interests, or lifestyle patterns.
- **5 — Very High**: Central or essential to the customer’s core interests, habits, or frequent purchasing behavior.

## Evaluation Criteria
Consider:
1. **Frequency of related items** in the purchase history  
2. **Category similarity** or functional connection to past purchases  
3. **Lifestyle or interest patterns** revealed by repeated themes  
4. **Complementary/essential role** of the last item relative to what the customer typically buys  

"Related" includes:
- same or similar categories  
- functional complementarity (e.g., camera + lens)  
- reinforcing a clear lifestyle pattern (e.g., fitness gear + supplements)  

## Task
Analyze the following information:

Purchase history:
{item_history}

Last purchased item:
{last_item_info}

Output your analysis JSON Format:
{{
  "Involvement": "<1-5>",
  "Reason": "<brief explanation referencing key criteria>"
}}
"""

CURRENT_NEEDS_PROMPT = """
You are an intelligent shopping assistant that predicts what a customer is currently looking for based on the last product they purchased.
You will be provided with the customer's last purchased item information, including item_title, item_categories, item_description, and review_text.

Your task has FOUR PARTS:

1. **product_name**:
   Predict the specific product the customer is currently looking for based on inferred needs.
   The product name must be a generic product category only (e.g., "Headphones", "Vacuum Cleaner", "Car Stereo").
   Do NOT include any brand names, model identifiers, or series names.

2. **precise_attributes**:
   Infer only *specific, measurable, or concretely describable* product attributes.
   **CRITICAL: In the JSON output, use the name of the attribute itself as the key (e.g., "Material", "Resolution", "Dimensions") instead of generic placeholders like "feature_1".**

   For example:
   - Dimensions: "15.35 x 10.65 inches"
   - Material: "aluminum alloy"
   - Resolution: "1920x1080"

   ***Do NOT include boolean attributes such as “waterproof: yes”, “reusable: no”.***
   Only keep attributes that are concrete, quantifiable, or precisely defined.

3. **priority weights**:
   For each precise attribute, assign a **priority weight** based on how important the attribute is to the customer’s likely needs.
   - Weight must be a floating-point number.
   - The sum of all weights must equal **1**.
   - Output attributes **sorted from highest weight to lowest weight**.

4. **vague_descriptions**:
   Provide a natural-language description (max 30 words) summarizing the customer’s broader shopping intention.
   Do not repeat the precise attributes directly.

Now analyze the following item:
{item_info}

Output in JSON Format:
{{
  "product_name": <generic product name, no brand or model>,
  "attribute_count": <number of attributes>,
  "precise_attributes": {{
    "feature_1_name":{{
      "description": <requirement of feature 1>,
      "weight": <priority weight of feature 1>
    }},
    "feature_2_name":{{
      "description": <requirement of feature 2>,
      "weight": <priority weight of feature 2>
    }} 
    ......
  }},
  "vague_descriptions": "<English sentence in 30 words>"
}}
"""

