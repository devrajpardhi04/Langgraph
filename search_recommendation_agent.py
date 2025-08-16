import numpy as np
import requests
import uuid
import dateparser
from datetime import datetime
import re
import os
import cohere
from pinecone import Pinecone

from typing import TypedDict, Optional

from History import past_users  # <-- Imported external data

def parse_duration_nights(duration_str: str) -> int:
    """
    Converts duration string like '3 nights' or '5 days' to number of nights.
    Defaults to 1 if parsing fails.
    """
    if not duration_str:
        return 1
    match = re.search(r"(\d+)", duration_str)
    if match:
        return int(match.group(1))
    return 1

# --- Constants ---
COHERE_API_KEY = os.getenv("COHERE_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = "hotel-recommendation-index"
PROPERTY_API_ENDPOINT = "http://127.0.0.1:5000/listings"
# --- Initialize Clients ---
co = cohere.Client(COHERE_API_KEY)
pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(PINECONE_INDEX_NAME)

# --- LangGraph Agent State ---
class AgentState(TypedDict):
    raw_input: Optional[str]
    extracted_input: Optional[dict]
    recommendations: Optional[dict]
    error: Optional[str]
    details: Optional[str]

# --- Search Agent ---
def search_agent(state: AgentState) -> AgentState:
    user_input = state["raw_input"]
    # Note: More examples can be added in the prompt to improve performance
    system_prompt ="""
Extract structured property search parameters from the user message below. Respond only as a Python dictionary with fields:
- location (string)
- budget (dictionary with optional min and/or max)
- room_type (string)
- facilities (list of strings)
- duration (string)
- check_in (string in YYYY-MM-DD format)
- check_out (string in YYYY-MM-DD format, calculated if needed using duration)

Examples:

"I want to book a hotel in Gao for 3 nights starting on 9th July. Should have a sea view and allow pets."
{
  "location": "Goa",
  "budget": {},
  "room_type": "regular",
  "facilities": ["sea view", "pet friendly"],
  "duration": "3 nights",
  "check_in": "2025-07-09",
  "check_out": "2025-07-12"
}

"Need a hotel in Bangalore with cost not exceeding 1500 per head per night, must be pet friendly, should allow alcohol and have free breakfast for 10 days starting from 7th April"
{
  "location": "Bangalore",
  "budget": {"max": 1500},
  "room_type": "regular",
  "facilities": ["pet friendly", "alcohol allowed", "free breakfast"],
  "duration": "10 days",
  "check_in": "2025-04-07",
  "check_out": "2025-04-17"
}

"2 guests looking for a suite in Delhi from 15th Aug for 5 nights. Should include AC and WiFi."
{
  "location": "Delhi",
  "budget": {},
  "room_type": "suite",
  "facilities": ["AC", "WiFi"],
  "duration": "5 nights",
  "check_in": "2025-08-15",
  "check_out": "2025-08-20"
}

"hey need a cheap room in bombay for me and my dog starting 1st Sept for a week"
{
  "location": "Bombay",
  "budget": {"max": 2000},
  "room_type": "regular",
  "facilities": ["pet friendly"],
  "duration": "7 nights",
  "check_in": "2025-09-01",
  "check_out": "2025-09-08"
}

"hotel at pune pls.. frm 10 jul to 15 jul. shud hv pool+wifi"
{
  "location": "Pune",
  "budget": {},
  "room_type": "regular",
  "facilities": ["pool", "wifi"],
  "duration": "5 nights",
  "check_in": "2025-07-10",
  "check_out": "2025-07-15"
}

"Looking for something premium in Ooty, July 20 for 4 days. Gym is a must."
{
  "location": "Ooty",
  "budget": {},
  "room_type": "premium",
  "facilities": ["gym"],
  "duration": "4 days",
  "check_in": "2025-07-20",
  "check_out": "2025-07-24"
}

"Need a place in Hyderabad under ₹3000 for 3 nights from Sunday, 6th July. Must allow smoking."
{
  "location": "Hyderabad",
  "budget": {"max": 3000},
  "room_type": "regular",
  "facilities": ["smoking allowed"],
  "duration": "3 nights",
  "check_in": "2025-07-06",
  "check_out": "2025-07-09"
}

"Require a villa near Jaipur with pool n barbeque. from 5 Aug, stay 2 nites"
{
  "location": "Jaipur",
  "budget": {},
  "room_type": "villa",
  "facilities": ["pool", "barbeque"],
  "duration": "2 nights",
  "check_in": "2025-08-05",
  "check_out": "2025-08-07"
}

"Pls find me a resort in Manali starting from July 11th till July 16th. Jacuzzi and mountain view preferred."
{
  "location": "Manali",
  "budget": {},
  "room_type": "resort",
  "facilities": ["jacuzzi", "mountain view"],
  "duration": "5 nights",
  "check_in": "2025-07-11",
  "check_out": "2025-07-16"
}

"luking for hotel in benagluru for 2 nights from 10 july with free wifi"
{
  "location": "Bangalore",
  "budget": {},
  "room_type": "regular",
  "facilities": ["free wifi"],
  "duration": "2 nights",
  "check_in": "2025-07-10",
  "check_out": "2025-07-12"
}

"Need a place in hydarbad under 2500 with pool n gym, 5 days starting 8th Aug"
{
  "location": "Hyderabad",
  "budget": {"max": 2500},
  "room_type": "regular",
  "facilities": ["pool", "gym"],
  "duration": "5 days",
  "check_in": "2025-08-08",
  "check_out": "2025-08-13"
}

"cheap resort in koich for me n 3 frnds from 1st sept for 3 nites. must hv breakfast"
{
  "location": "Kochi",
  "budget": {},
  "room_type": "resort",
  "facilities": ["breakfast"],
  "duration": "3 nights",
  "check_in": "2025-09-01",
  "check_out": "2025-09-04"
}

"me n my bf need a place in benaulim goa 4 3 nyts strting 5th jul, with bfast & pool pls"
{
  "location": "Benaulim, Goa",
  "budget": {},
  "room_type": "regular",
  "facilities": ["breakfast", "pool"],
  "duration": "3 nights",
  "check_in": "2025-07-05",
  "check_out": "2025-07-08"
}

"luking fr hotel in chandigrah startin 10th Aug fr 4 nights. Free wifi n balcony pls"
{
  "location": "Chandigarh",
  "budget": {},
  "room_type": "regular",
  "facilities": ["free wifi", "balcony"],
  "duration": "4 nights",
  "check_in": "2025-08-10",
  "check_out": "2025-08-14"
}

"Hey, need a hotel in jaipur for me and 2 frnds from 2nd september for three nights. Shouldn't cost more than 2k per night per person."
{
  "location": "Jaipur",
  "budget": {"max": 2000},
  "room_type": "regular",
  "facilities": [],
  "duration": "3 nights",
  "check_in": "2025-09-02",
  "check_out": "2025-09-05"
}

"From 12 jul stay at hydarbad 5 nites. neeed AC, room with TV and allows drinking"
{
  "location": "Hyderabad",
  "budget": {},
  "room_type": "regular",
  "facilities": ["AC", "TV", "alcohol allowed"],
  "duration": "5 nights",
  "check_in": "2025-07-12",
  "check_out": "2025-07-17"
}

"Delux room in Darjleeing from 18/08 to 22/08 with mountain view & breakfast"
{
  "location": "Darjeeling",
  "budget": {},
  "room_type": "deluxe",
  "facilities": ["mountain view", "breakfast"],
  "duration": "4 nights",
  "check_in": "2025-08-18",
  "check_out": "2025-08-22"
}

"kochi 7jul-10jul. ac + wifi"
{
  "location": "Kochi",
  "budget": {},
  "room_type": "regular",
  "facilities": ["AC", "wifi"],
  "duration": "3 nights",
  "check_in": "2025-07-07",
  "check_out": "2025-07-10"
}

"Stay in bombay under 1200 per head per night, must hv laundry & pets allowed. 4 days from 6th aug"
{
  "location": "Mumbai",
  "budget": {"max": 1200},
  "room_type": "regular",
  "facilities": ["laundry", "pet friendly"],
  "duration": "4 days",
  "check_in": "2025-08-06",
  "check_out": "2025-08-10"
}

"Need room in pondy between 10th and 13th july. garden view pls"
{
  "location": "Pondicherry",
  "budget": {},
  "room_type": "regular",
  "facilities": ["garden view"],
  "duration": "3 nights",
  "check_in": "2025-07-10",
  "check_out": "2025-07-13"
}

"🌴Goa villa 🌊 need from 1st Sept 5 days, must hv pvt pool 😎"
{
  "location": "Goa",
  "budget": {},
  "room_type": "villa",
  "facilities": ["private pool"],
  "duration": "5 days",
  "check_in": "2025-09-01",
  "check_out": "2025-09-06"
}

"want 2 stay at shilong frm july 9, abt 6 nites, gym important, no need for food incld"
{
  "location": "Shillong",
  "budget": {},
  "room_type": "regular",
  "facilities": ["gym"],
  "duration": "6 nights",
  "check_in": "2025-07-09",
  "check_out": "2025-07-15"
}


User Message: """ + user_input + """
Only respond with the dictionary. Do not explain or add extra text.
"""



    response = co.generate(
        model="command",
        prompt=system_prompt,
        max_tokens=300,
        temperature=0.3
    )

    raw_output = response.generations[0].text.strip()

    if raw_output.startswith(" "):
        raw_output = raw_output.split(" ", 1)[-1].strip()

    try:
        extracted = eval(raw_output)

        # Optionally fix check_in using dateparser fallback
        if "check_in" in extracted:
            parsed = dateparser.parse(extracted["check_in"])
            if parsed:
                extracted["check_in"] = parsed.strftime("%Y-%m-%d")
            else:
                extracted["check_in"] = ""

        return {
            "raw_input": user_input,
            "extracted_input": extracted,
            "recommendations": None,
            "error": None,
            "details": None
        }

    except Exception as e:
        return {
            "raw_input": user_input,
            "extracted_input": {},
            "recommendations": None,
            "error": "Parsing failed",
            "details": str(e) + f"\nModel Output: {raw_output}"
        }

# --- Convert Structured Input to Text for Embedding ---
def convert_to_text(data: dict) -> str:
    parts = []
    if data.get("location"):
        parts.append(f"Location: {data['location']}")
    budget = data.get("budget", {})
    if budget:
        if budget.get("min") and budget.get("max"):
            parts.append(f"Budget between {budget['min']} and {budget['max']}")
        elif budget.get("min"):
            parts.append(f"Budget min {budget['min']}")
        elif budget.get("max"):
            parts.append(f"Budget max {budget['max']}")
    if data.get("room_type"):
        parts.append(f"Room type: {data['room_type']}")
    facilities = data.get("facilities", [])
    if facilities:
        parts.append(f"Facilities: {', '.join(facilities)}")
    
    return " | ".join(parts)

# --- Embedding Function ---
def generate_embedding(structured_input: dict) -> np.ndarray:
    text = convert_to_text(structured_input)
    response = co.embed(model="embed-english-v3.0", texts=[text], input_type="search_document")
    embedding = np.array(response.embeddings[0])
    return embedding

# --- Store Embedding in Pinecone ---
def store_embedding(user_id: str, embedding: np.ndarray, metadata: dict) -> str:
    flat_metadata = {}
    for k, v in metadata.items():
        if isinstance(v, dict):
            for subk, subv in v.items():
                flat_metadata[f"{k}_{subk}"] = subv
        elif isinstance(v, list):
            flat_metadata[k] = ", ".join(map(str, v))  # Flatten lists as comma-separated strings
        else:
            flat_metadata[k] = v

    unique_id = f"{user_id}_{uuid.uuid4().hex[:8]}"
    index.upsert(vectors=[{"id": unique_id, "values": embedding.tolist(), "metadata": flat_metadata}])
    return unique_id

# --- Property Embedding Function ---
def embed_property(listing: dict) -> np.ndarray:
    text_parts = [
        f"Hotel: {listing.get('hotel_name', '')}",
        f"Location: {listing.get('location', '')}",
        f"Price: {listing.get('price', '')}",
        f"Room Type: {listing.get('room_type', '')}",
        f"Facilities: {', '.join(listing.get('facilities', []))}"
    ]
    full_text = " | ".join(text_parts)
    response = co.embed(model="embed-english-v3.0", texts=[full_text], input_type="search_document")
    embedding = np.array(response.embeddings[0])
    return embedding

# --- Cosine similarity ---
def cosine_similarity(vec1, vec2):
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

# --- Recommendation Agent ---
def recommendation_agent(state: AgentState) -> AgentState:
    if state["error"]:
        return state  # Early exit on previous error

    structured = state["extracted_input"]
    user_input_embedding = generate_embedding(structured)

    # Store user embedding
    user_id = "live_user_" + uuid.uuid4().hex[:8]
    store_embedding(user_id, user_input_embedding, structured)

    # Step 1: Match with past users
    best_match = None
    best_score = 0.0
    for past in past_users:
        past_emb = generate_embedding(past["structured"])
        score = cosine_similarity(user_input_embedding, past_emb)
        if score > best_score:
            best_score = score
            best_match = past

    match_threshold = 0.12

    try:
        # Step 2: Call property API
        params = {}

        city = structured.get("location")
        budget = structured.get("budget", {})
        facilities = structured.get("facilities", [])

        if city:
            params["location"] = city
        if budget.get("max"):
            params["budget"] = budget["max"]
        if facilities:
            for fac in facilities:
                params.setdefault("facility", []).append(fac)

        api_response = requests.get(PROPERTY_API_ENDPOINT, params=params, timeout=10)
        if api_response.status_code != 200:
            raise Exception(f"API Error {api_response.status_code}: {api_response.text}")

        api_results = api_response.json()

        # Step 3: If match found, rank it first
        properties = []

        if best_match and best_score > match_threshold:
            matched_property = next(
                (p for p in api_results if p["hotel_name"].lower() == best_match["booked"].lower()), None
            )
            if matched_property:
                properties.append(matched_property)
            remaining_props = [p for p in api_results if p["hotel_name"].lower() != best_match["booked"].lower()]
        else:
            remaining_props = api_results

        # Step 4: Rerank by similarity
        scored = []
        for listing in remaining_props:
            prop_embedding = embed_property(listing)
            score = cosine_similarity(user_input_embedding, prop_embedding)
            scored.append((score, listing))
        scored.sort(reverse=True, key=lambda x: x[0])
        ranked_rest = [p for _, p in scored]

        properties.extend(ranked_rest)

        return {
            "raw_input": state["raw_input"],
            "extracted_input": structured,
            "recommendations": {
                "properties": properties,
                "total": len(properties)
            },
            "error": None,
            "details": f"Found {len(properties)} matching properties"
        }

    except Exception as e:
        return {
            "raw_input": state["raw_input"],
            "extracted_input": structured,
            "recommendations": None,
            "error": "Property API failure",
            "details": str(e)
        }
