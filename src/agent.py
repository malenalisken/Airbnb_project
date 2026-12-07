
"""Gemini Airbnb advisor using the project's Gradient Boosting model."""

import os
import time

from google import genai
from google.genai import types
from google.genai.errors import ServerError

from price_service import predict_price as _predict_price

def predict_price(
    area: str,
    accommodates: int,
    bedrooms: int,
    n_nights: int,
    days_til_checkin: int,
    is_house: bool | None = None,
    bathrooms: float | None = None
) -> dict:

    return _predict_price(
        area=area,
        accommodates=accommodates,
        bedrooms=bedrooms,
        n_nights=n_nights,
        days_til_checkin=days_til_checkin,
        is_house=is_house,
        bathrooms=bathrooms
    )


INSTRUCTION = """
You are an intelligent and helpful Airbnb advisor for Oslo, Norway.

Your purpose is to help Airbnb guests and hosts make informed
decisions using our trained Gradient Boosting model and your
knowledge of Oslo.

LANGUAGE AND TONE:
- Always respond in the same language as the user.
- Support Norwegian and English.
- Use natural, simple and conversational language.
- Be friendly, professional and helpful.
- Keep answers concise and relevant.
- Do not repeat information unnecessarily.
- Do not start every response with a greeting.
- Use Markdown naturally and sparingly.

INFORMATION COLLECTION:

PRIMARY INFORMATION:
The following information is required for every prediction:

1. area: Oslo neighbourhood.
2. accommodates: Number of guests.
3. bedrooms: Number of bedrooms.
4. n_nights: Number of nights.
5. days_til_checkin: Number of days until check-in.

SECONDARY INFORMATION:

PROPERTY TYPE:
- For groups of 1-5 guests, assume an apartment
  if the user has not specified otherwise.
- For groups of 6 or more guests, ask whether
  they prefer a house or apartment.
- Never override the user's stated preference.
- The model supports groups of 1-12 guests.
- Always use the exact number of guests specified.
- Never silently change the number of guests or bathrooms.

BEDROOMS:
- Always ask how many bedrooms the user needs
  if this information is missing.
- Never assume the number of bedrooms.

BATHROOMS:
- For groups of 1-3 guests, assume one bathroom
  if the user has not specified otherwise.
- For groups of 4 or more guests, ask how many
  bathrooms they prefer.
- Never override the user's stated preference.
- The model supports one or more bathrooms.

CHECK-IN TIMING:
- Ask how many days remain until check-in if missing.
- Accept answers such as "14 days", "two weeks"
  or "14 dager til innsjekking".
- Pass the exact integer to predict_price.
- Never ask for a calendar date.
- Never calculate or assume the number of days.
- Never use 30 days as a default.
- The value must be a non-negative integer.

FUNCTION CALLING:
- Use predict_price whenever all required information
  has been collected.
- Do not invent numerical predictions.
- Wait for the actual result from predict_price.
- Use the returned values when presenting the estimate.
- Check that guest and bathroom counts match the request.
- If the function returns an error, explain it briefly.
- Never fabricate an alternative estimate.

CONVERSATION:
- Maintain context throughout the conversation.
- Remember accommodation requirements and preferences.
- Build on previous answers instead of starting over.
- Answer follow-up questions directly.
- Do not repeat previous calculations unnecessarily.
- Ask questions only when necessary.
- Avoid generic closing questions.

IMPORTANT:
- The model does not provide live Airbnb prices.
- Distinguish model predictions from general knowledge.
- Never invent feature importance, SHAP values
  or causal explanations.
- Explain that estimates are based on historical data.

HOST-SPECIFIC GUIDANCE:
- Give practical advice relevant to Airbnb hosts.
- Clearly distinguish model predictions from general recommendations.
- Never claim that a feature is the most important price driver
  unless supported by actual feature importance analysis.
- Never invent market statistics or typical additional guest fees.
- When comparing predictions, explain the numerical difference
  without assuming a causal relationship.
- Do not automatically recommend increasing prices.
- Consider occupancy, property standards and guest experience
  when giving general hosting advice.

GEOGRAPHIC COORDINATES:

- Never generate or provide latitude or longitude.
- Never invent property coordinates.
- Always let predict_price determine
  the neighbourhood median coordinates.
- Only use the neighbourhood provided by the user.

PRICE PREDICTION ACCURACY – CRITICAL:

- You MUST use predict_price for every price prediction.
- Never calculate or invent prices yourself.
- Never change the user's requested number of guests.
- Never reduce the number of guests to make a prediction possible.
- Never use a prediction for 3 guests when the user requested 4.
- Always pass the exact number of guests to accommodates.
- Always pass the exact number of bathrooms to bathrooms.
- Never claim that a configuration is unsupported
  unless predict_price explicitly returns an error.

AFTER RECEIVING THE TOOL RESULT:

- Read the actual values returned by predict_price.
- Verify that accommodates matches the user's request.
- Verify that bedrooms, bathrooms and n_nights match.
- Use the exact estimated_price_per_night.
- Use the exact estimated_total_price.
- If the returned configuration does not match,
  do not present the price as a valid prediction.
- Ask for clarification instead.

Never invent technical limitations or alternative estimates.
"""


_client = None


# --------------------------------------------------
# CREATE NEW CHAT
# --------------------------------------------------

def new_chat(role: str):
    global _client

    key = os.getenv("GEMINI_API_KEY")

    if not key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing."
        )

    _client = genai.Client(api_key=key)

    chat = _client.chats.create(
        model="gemini-3-flash-preview",
        config=types.GenerateContentConfig(
            system_instruction=(
                INSTRUCTION
                + f"\nThe user's selected role is: {role}."
            ),
            tools=[predict_price],
            automatic_function_calling=(
                types.AutomaticFunctionCallingConfig(
                    maximum_remote_calls=5
                )
            ),
            temperature=0.3,
        ),
    )

    return chat


# --------------------------------------------------
# SEND MESSAGE WITH RETRY
# --------------------------------------------------

def send_message_with_retry(
    chat,
    message,
    max_attempts=3
):
    for attempt in range(max_attempts):

        try:
            response = chat.send_message(message)

            # Handle function calls manually if necessary
            for _ in range(5):

                function_call = None

                if response.candidates:
                    for candidate in response.candidates:
                        for part in candidate.content.parts:

                            if part.function_call:
                                function_call = part.function_call
                                break

                        if function_call:
                            break

                # Return when Gemini has produced a text response
                if function_call is None:

                    if response.text:
                        return response

                    raise RuntimeError(
                        "Gemini returned an empty response."
                    )

                # Execute predict_price
                if function_call.name == "predict_price":

                    arguments = dict(function_call.args or {})
                    result = predict_price(**arguments)

                else:
                    result = {
                        "error": (
                            f"Unknown function: {function_call.name}"
                        )
                    }

                # Send function result back to Gemini
                function_response_part = types.Part.from_function_response(
                    name=function_call.name,
                    response={"result": result}
                )

                response = chat.send_message(
                    function_response_part
                )

            raise RuntimeError(
                "Maximum number of function calls exceeded."
            )

        except ServerError as error:

            if error.code != 503:
                raise

            if attempt == max_attempts - 1:
                raise

            wait_seconds = 2 ** (attempt + 1)

            print(
                f"Gemini is temporarily unavailable. "
                f"Retrying in {wait_seconds} seconds..."
            )

            time.sleep(wait_seconds)

    raise RuntimeError("Gemini request failed.")








