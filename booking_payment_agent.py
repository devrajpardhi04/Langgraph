import json
from typing import TypedDict, Optional
from pymongo import MongoClient
import vonage
import razorpay
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END
import streamlit as st
import os
from datetime import datetime, timedelta
import time
from datetime import datetime, timedelta

def get_booking_dates(check_in_str, check_out_str):
    """Returns list of all nights from check-in to one day before check-out"""
    try:
        check_in = datetime.strptime(check_in_str, "%Y-%m-%d")
        check_out = datetime.strptime(check_out_str, "%Y-%m-%d")
        delta = (check_out - check_in).days
        return [(check_in + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(delta)]
    except:
        return []

# --------- Config & Keys ---------
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
RAZORPAY_KEY_ID = os.getenv("RAZORPAY_KEY_ID")
RAZORPAY_KEY_SECRET = os.getenv("RAZORPAY_KEY_SECRET")
VONAGE_API_KEY = os.getenv("VONAGE_API_KEY")
VONAGE_API_SECRET = os.getenv("VONAGE_API_SECRET")
MONGO_URI = os.getenv("MONGO_URI")
MONGO_DB = os.getenv("MONGO_DB")
MONGO_COLLECTION = os.getenv("MONGO_COLLECTION")

# --------- Tools ---------
class InventoryDBTool:
    def __init__(self):
        self.client = MongoClient(MONGO_URI)
        self.db = self.client[MONGO_DB]
        self.collection = self.db[MONGO_COLLECTION]

    def check_availability(self, hotel_name: str, room_type: str, location: str, check_in: str = None) -> str:
        try:
            if not check_in:
                return "Please provide a check-in date." # throws an error if check_in is empty

            # Validate date format and extract day
            try:
                check_in_date = datetime.strptime(check_in, "%Y-%m-%d") # converts string into a date-time object
                check_in_day = str(check_in_date.day) # only extracts the day from the date-time object as a string
            except ValueError:
                return "Invalid date format. Please use YYYY-MM-DD."

            # FIXED: Use consistent field names matching your MongoDB structure
            query = {
                "data.hotel_name": {"$regex": f"^{hotel_name}$", "$options": "i"},
                "data.room_type": {"$regex": f"^{room_type}$", "$options": "i"},
                "data.location": {"$regex": f"^{location}$", "$options": "i"},
                f"availability.{check_in_day}": {"$gt": 0}
            }


            hotel = self.collection.find_one(query)

            if hotel:
                return "hotel available"
            return "hotel not available"

        except Exception as e:
            return f"Inventory error: {str(e)}"


    def book_room(self, hotel_name: str, room_type: str, location: str, check_in: str) -> str:
        """Reduce room count after successful booking"""
        try:
            check_in_date = datetime.strptime(check_in, "%Y-%m-%d")
            check_in_day = str(check_in_date.day)

            # Find and update the hotel document
            query = {
                "name": {"$regex": f"^{hotel_name}$", "$options": "i"},
                "room_type": {"$regex": f"^{room_type}$", "$options": "i"},
                "city": {"$regex": f"^{location}$", "$options": "i"},
                f"availability.{check_in_day}": {"$gt": 0}
            }

            update = {
                "$inc": {f"availability.{check_in_day}": -1}
            }

            result = self.collection.update_one(query, update)
            
            if result.modified_count > 0:
                return "Room booked successfully"
            return "Failed to book room - no availability"

        except Exception as e:
            return f"Booking error: {str(e)}"

class NotificationTool:
    def __init__(self, api_key: str, api_secret: str):
        self.client = vonage.Client(key=api_key, secret=api_secret)
        self.sms = vonage.Sms(self.client)

    def send_sms(self, to_number: str, message: str) -> str:
        try:
            response = self.sms.send_message({
                "from": "Hotel",
                "to": to_number,
                "text": message
            })
            if response["messages"][0]["status"] == "0":
                return "SMS sent successfully"
            return f"SMS failed: {response['messages'][0]['error-text']}"
        except Exception as e:
            return f"SMS error: {str(e)}"

class PaymentTool:
    def __init__(self, key_id: str, key_secret: str):
        self.client = razorpay.Client(auth=(key_id, key_secret))

    def create_payment_link(self, amount: int, currency: str, description: str, customer: dict) -> dict:
        try:
            link_data = {
                "amount": amount,
                "currency": currency,
                "accept_partial": False,
                "description": description,
                "customer": customer,
                "notify": {"sms": True, "email": True},
                "reminder_enable": True,
                "notes": {"purpose": "Hotel Booking Payment"}
            }
            payment_resp = self.client.payment_link.create(link_data)
            payment_Link = payment_resp["short_url"]
            payment_Link_id = payment_resp["id"]
            return {
                "short_url": payment_Link,
                "id": payment_Link_id
                }
            
        except Exception as e:
            return {"error": f"Payment link error: {str(e)}"}

    def fetch_payment_status(self, payment_link_id: str) -> str:
        try:
            response = self.client.payment_link.fetch(payment_link_id)
            payments = response.get("payments", [])
            if payments:
                return payments[0]["status"]  # "captured" or "failed"
            return "pending"
        except Exception as e:
            return f"Payment status error: {str(e)}"
        
# Initialize Tools
inventory_tool = InventoryDBTool()
notification_tool = NotificationTool(VONAGE_API_KEY, VONAGE_API_SECRET)
payment_tool = PaymentTool(RAZORPAY_KEY_ID, RAZORPAY_KEY_SECRET)

# --------- LangChain Tool Wrappers ---------
from langchain_core.tools import tool

@tool
def check_availability(hotel_name: str, room_type: str, location: str, check_in: str = None) -> str:
    """Check Hotel availability in the inventory database."""
    return inventory_tool.check_availability(hotel_name, room_type, location, check_in)

@tool
def book_room(hotel_name: str, room_type: str, location: str, check_in: str) -> str:
    """Book a room and reduce available count."""
    return inventory_tool.book_room(hotel_name, room_type, location, check_in)

@tool
def notification(to_number: str, message: str) -> str:
    """Send an SMS notification to the specified phone number."""
    return notification_tool.send_sms(to_number, message)

@tool
def create_payment_link_tool(amount: int, currency: str, description: str, customer: dict) -> dict:
    """Create a Razorpay payment link."""
    return payment_tool.create_payment_link(amount, currency, description, customer)

@tool
def fetch_payment_status_tool(payment_link_id: str) -> str:
    """Fetch the payment status from Razorpay using the link ID."""
    return payment_tool.fetch_payment_status(payment_link_id)

# --------- Agent State ---------
class AgentState(TypedDict):
    user_input: dict
    availability: Optional[str]
    payment_link: Optional[str]
    payment_link_id: Optional[str]
    payment_status: Optional[str]
    sms_status: Optional[str]
    SMS_Sent: Optional[bool]
    booking_status: Optional[str]
    error: Optional[str]
    check_payment: Optional[bool]

# --------- Extracting JSON input ---------
def extract_first_json(s):
    """Extract and parse the first valid JSON object from a string, ignoring trailing characters."""
    stack = []
    start = None
    for i, c in enumerate(s):
        if c == '{':
            if not stack:
                start = i
            stack.append(c)
        elif c == '}':
            if stack:
                stack.pop()
                if not stack and start is not None:
                    try:
                        return json.loads(s[start:i+1])
                    except Exception:
                        pass
    raise ValueError("No valid JSON object found.")

# --------- ReAct Booking Agent ---------
from langgraph.prebuilt import create_react_agent
model = ChatGroq(model="llama3-70b-8192", groq_api_key=GROQ_API_KEY)
model_with_tools = model.bind_tools([check_availability, notification, book_room])

booking_agent_react = create_react_agent(
    model=model_with_tools,
    tools=[check_availability, notification, book_room],
    name="booking_agent",
    prompt=(
        """
You are a booking agent for a hotel accommodation system. Handle room availability checks, room booking, and SMS notifications based on the provided JSON Input, Payment_Status, and SMS_Sent fields.

Your task is to handle hotel room availability, booking, and SMS notifications. You have access to the following tools:
1. `check_availability` - to check if a hotel room is available for a specific date.
2. `book_room` - to book a room and reduce available count after payment confirmation.
3. `notification` - to send an SMS to a customer.

You will receive:
- Input with `hotel_name`, `room_type`, `location`, `price`, and `check_in` date.
- Payment_Status, which can be "captured", "pending", or none.
- SMS_Sent, a boolean (true or false) indicating whether an SMS has already been sent.

Input: {Input}
Payment_Status: {Payment_Status}
SMS_Sent: {SMS_Sent}

Your Task:

- If Payment_Status is not "captured", use `check_availability` with `hotel_name`, `room_type`, `location`, and `check_in` date. Return the result from the tool.

- If Payment_Status is "captured" and SMS_Sent is false:
   1. First use `book_room` to confirm the booking and reduce room count
   2. Then use `notification` tool to send an SMS with:
      - Phone number: `"9322037834"`
      - Message: `"Booking confirmed for <hotel_name> in <location> for <check_in>!"`
   
   Return both results (booking status and SMS status).

- If payment is "captured" and `SMS_Sent` is true, respond with:  
   **"SMS already sent, no further action required."**

- If any unexpected issue occurs, respond with:  
   **"Error: <description>"**

Only call tools when needed. Return plain text output — no markdown or JSON.

**Constraints**:
- Always validate the input before taking any action.
- Use the exact phone number "9322037834" for SMS notifications.
- Only call tools when explicitly required by the logic.
- Do not assume or generate missing field values.
- Include check_in date in availability checks and booking confirmations.
"""
    ),
    debug=False
)

# --------- Booking Agent Node ----------------------------------------
def booking_agent_node(state: AgentState) -> AgentState:
    print("booking_agent_node called with state:", state)
    fields = state["user_input"]

    required_fields = ["hotel_name", "room_type", "location", "price", "check_in"]
    missing = [k for k in required_fields if k not in fields or not fields[k]]
    if missing:
        state["error"] = f"Missing required fields: {', '.join(missing)}"
        return state

    input_str = f"""
        Input: {json.dumps(fields, indent=2)}
        Payment_Status: {state.get("payment_status", None)}
        SMS_Sent: {state.get("SMS_Sent", False)}

        Please ensure that the hotel is available for *all* of these dates: {', '.join(fields.get("date_range", []))}.
        If even one date is unavailable, respond with 'hotel not available'.
        If all dates are free, confirm availability and proceed to booking.
        """

    response = booking_agent_react.invoke({"messages": [HumanMessage(content=input_str)]})
    last_message = response["messages"][-1].content.strip()
    print("booking agent response:", last_message)

    # Try parsing as JSON for tool calls
    try:
        tool_call = json.loads(last_message)
        if "tool_calls" in tool_call:
            state["error"] = "Unexpected tool call JSON; expected plain text result"
            return state
    except json.JSONDecodeError:
        pass  

    # Update state based on plain text response
    if last_message.startswith("Missing required fields:"):
        state["error"] = last_message
    elif last_message == "SMS already sent, no further action required.":
        state["SMS_Sent"] = True
    elif "Room booked successfully" in last_message:
        state["booking_status"] = "Room booked successfully"
        if "SMS sent successfully" in last_message:
            state["sms_status"] = "SMS sent successfully"
            state["SMS_Sent"] = True
    elif last_message.startswith("SMS error:") or last_message == "SMS sent successfully":
        state["sms_status"] = last_message
        state["SMS_Sent"] = True
    elif "available" in last_message.lower():  
        if "not available" in last_message.lower():
            state["availability"] = "hotel not available"
        else:
            state["availability"] = "hotel available"
    elif last_message.startswith("Inventory error:") or last_message.startswith("Booking allowed only"):
        state["availability"] = last_message
    else:
        state["error"] = f"Unexpected response: {last_message}"

    return state

# --------- ReAct payment Agent ---------
payment_agent_react = create_react_agent(
    model=ChatGroq(model="llama3-70b-8192", groq_api_key=GROQ_API_KEY),
    tools=[create_payment_link_tool,fetch_payment_status_tool],
    name="payment_agent",
    prompt=(
        """You are a payment agent for a Hotel Booking system.

Your responsibilities:
1. Create a payment link if payment has not been initiated.
2. Check payment status if a payment link has already been generated.

You are given:
- A JSON object with fields: `hotel_name`, `room_type`, `location`, `price`, and `check_in`.
- A `check_payment` boolean.
- A `payment_link_id` string (if already created).

You have access to the following tools:
1. `create_payment_link(amount: int, currency: str, description: str, customer: dict) -> dict`
2. `fetch_payment_status(payment_link_id: str) -> str`

Your instructions:

- If `check_payment` is `false`:
  - Validate the `price` is a valid number.
    - If invalid, respond ONLY with: `Error: Invalid price format.`
  - If valid:
    - Multiply the price by 100 (convert to paise).
    - Use the `create_payment_link` tool with:
      - amount: price in paise
      - currency: "INR"
      - description: "Payment for <hotel_name> rental in <location> for <check_in>"
      - customer: {"name": "Demo User", "email": "devrajpardhi04@gmail.com", "contact": "9322037834"}
    - You MUST call the tool directly and RETURN the tool's result EXACTLY as it is. Do NOT add explanation, formatting, or surrounding text.

- If `check_payment` is `true`:
  - If `payment_link_id` is missing or empty, respond ONLY with: `Error: No payment link found to check status.`
  - Otherwise, call `fetch_payment_status(payment_link_id)` and RETURN its result EXACTLY as it is. No explanation or formatting.

Strict Constraints:
- DO NOT return any tool name, instruction, JSON, or markdown.
- DO NOT suggest what should happen — just return the tool output exactly.
- DO NOT wrap the result or modify it.
- DO NOT ask for user input — rely only on provided fields.
- DO NOT return anything other than the tool result or the exact specified error messages.
"""), 
   debug=False
)

# --------- Payment Agent ---------
def payment_agent(state: AgentState) -> AgentState:
    print("payment_agent called with state:", state)
    if state.get("availability") != "hotel available":
        return state

    fields = state["user_input"]

    # Validate input
    required_fields = ["hotel_name", "room_type", "location", "price", "check_in"]
    missing = [k for k in required_fields if k not in fields or not fields[k]]
    if missing:
        state["error"] = f"Missing required fields: {', '.join(missing)}"
        return state

    # Prepare input for ReAct agent
    input_str = f"""
Input: {json.dumps(fields)}
check_payment: {state.get("check_payment", False)}
payment_link_id: {state.get("payment_link_id", None)}
"""

    # Invoke the ReAct agent
    response = payment_agent_react.invoke({"messages": [HumanMessage(content=input_str)]})
    last_message = response["messages"][-1].content.strip()
    print("payment agent response:", last_message)

    # Update state based on response
    if last_message == "Error: Invalid price format.":
        state["error"] = "Invalid price format"
    elif last_message == "Error: No payment link found to check status.":
        state["error"] = "No payment link found to check status"
    elif last_message in ["captured", "failed", "pending"]:
        state["payment_status"] = last_message
        state["error"] = None
    elif last_message.startswith("Payment status error:"):
        state["error"] = last_message.replace("Payment status error: ", "")
    else:
        # Handle create_payment_link_tool response (JSON dict)
        try:
            payment_response = json.loads(last_message)
            if "error" in payment_response:
                state["error"] = payment_response["error"]
            else:
                state["payment_link"] = payment_response["short_url"]
                state["payment_link_id"] = payment_response["id"]
                state["error"] = None
        except json.JSONDecodeError:
            state["error"] = f"Unexpected response: {last_message}"

    return state

# --------- Conditional Edges ---------
def route_after_booking(state: AgentState):
    if state.get("error"):
        return END
    if state.get("availability") and "available" in state.get("availability").lower() and "not available" not in state.get("availability").lower():
        return "payment_agent"
    return END

def route_after_payment(state: AgentState):
    if state.get("error"):
        return END
    if state.get("payment_status") == "captured" and not state.get("SMS_Sent"):
        return "booking_agent"
    return END

# --------- Build StateGraph ---------
graph_builder = StateGraph(AgentState)
graph_builder.add_node("booking_agent", booking_agent_node)
graph_builder.add_node("payment_agent", payment_agent)

graph_builder.add_conditional_edges("booking_agent", route_after_booking)
graph_builder.add_conditional_edges("payment_agent", route_after_payment)
graph_builder.add_edge("booking_agent", END)

graph_builder.set_entry_point("booking_agent")
graph = graph_builder.compile()

graph.get_graph().draw_mermaid()

# --------- Streamlit App ---------
def run_streamlit_app():
    st.title("Hotel Booking Flow")
    st.write('Enter booking details in JSON format (e.g., {"hotel_name": "Taj", "room_type": "Deluxe", "location": "Mumbai", "price": "5000", "check_in": "2025-07-03"})')
    user_input = st.text_area("Booking Details (JSON)", height=100)
    if st.button("Submit"):
        if not user_input.strip():
            st.warning("Please enter Booking details in JSON format.")
            return
        try:
            user_input_dict = extract_first_json(user_input)
        except Exception as e:
            st.error(f"Invalid JSON input - {str(e)}")
            return

        state = {
            "user_input": user_input_dict,
            "availability": None,
            "payment_link": None,
            "payment_link_id": None,
            "payment_status": None,
            "sms_status": None,
            "SMS_Sent": False,
            "booking_status": None,
            "error": None,
            "check_payment": False
        }

        # Run initial flow (availability check and payment link)
        state = graph.invoke(state)
        if state.get("error"):
            st.error(state["error"])
            return
        if state.get("availability") != "hotel available":
            st.info(f"Hotel status: {state['availability']}")
            return

        st.success("Hotel is available!")
        st.markdown(f"**Pay Now:** [Payment Link]({state['payment_link']})")

        # Show info message for 300 seconds, then remove it
        wait_placeholder = st.empty()
        wait_placeholder.info("Waiting 5 Minutes for you to complete payment...")

        with st.spinner("Waiting for payment..."):
            for _ in range(30):  # 30 checks, every 10 seconds
                time.sleep(10)
                state["check_payment"] = True
                state = payment_agent(state)
                if state.get("payment_status") == "captured":
                    break  # Exit early if payment is confirmed

        wait_placeholder.empty()  # Remove the info message after 300 seconds

        # Check payment status after 300 seconds - directly call payment agent
        state["check_payment"] = True
        state = payment_agent(state)  # Direct call to payment agent
        
        print(f"Payment status after check: {state.get('payment_status')}")

        # If payment is captured, trigger SMS and booking confirmation via booking agent
        if state.get("payment_status") == "captured" and not state.get("SMS_Sent"):
            # Update state for SMS sending and room booking
            state["check_payment"] = False  # Reset to avoid re-checking payment
            state = booking_agent_node(state)

        if state.get("error"):
            st.error(state["error"])
        elif state.get("payment_status") == "captured":
            st.success("Payment successful!")
            if state.get("booking_status"):
                st.success(f"Booking Status: {state['booking_status']}")
            if state.get("sms_status"):
                st.info(f"SMS Status: {state['sms_status']}")
        elif state.get("payment_status") == "failed":
            st.error("Payment failed!")
        elif state.get("payment_status") == "pending":
            st.warning("Payment pending. Please complete payment.")
        else:
            st.info(f"Payment status: {state.get('payment_status')}")

if __name__ == "__main__":
    run_streamlit_app()