from typing import TypedDict, Optional
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, END
from search_recommendation_agent import parse_duration_nights
from booking_payment_agent import get_booking_dates
from PIL import Image
import cv2
import os
from pymongo import MongoClient
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

 
# Import your existing modules
from search_recommendation_agent import search_agent, recommendation_agent  # Your first file
from booking_payment_agent import booking_agent_node, payment_agent  # Your second file
from ocr_for_check_in import IDInfoExtractionAgent
from BiometricAgent import extract_face, capture_selfie, verify_faces
from Decision_Support_Agent import KYCDecisionAgent, DecisionType

from Kyc import KYCSystem
 
# Combined state that includes all necessary fields
class MainAgentState(TypedDict):
    # User flow state
    raw_input: Optional[str]
    extracted_input: Optional[dict]
    recommendations: Optional[dict]
    selected_property: Optional[dict]
   
    # Booking/Payment state
    user_input: Optional[dict]
    availability: Optional[str]
    payment_link: Optional[str]
    payment_link_id: Optional[str]
    payment_status: Optional[str]
    sms_status: Optional[str]
    SMS_Sent: Optional[bool]
    booking_status: Optional[str]
    check_payment: Optional[bool]
 
    # For OCR+KYC+Decision
    booking_id_image_path: Optional[str]
    kyc_obj: Optional[object]
    otp_status: Optional[str]
    otp_message: Optional[str]
    user_otp: Optional[str]
    kyc_result: Optional[str]
    phone_verified: Optional[str]
    decision_result: Optional[dict]
 
    # Flow control
    current_step: Optional[str]
    error: Optional[str]
    details: Optional[str]
 
    # Last Part
    id_image_path: Optional[str]
    extracted_info: Optional[dict]
    verification_status: Optional[str]
    verified: Optional[bool]
 
# Wrapper functions to adapt your existing agents
def search_wrapper(state: MainAgentState) -> MainAgentState:
    """Wrapper for search agent to work with main state"""
    search_state = {
        "raw_input": state["raw_input"],
        "extracted_input": state.get("extracted_input"),
        "recommendations": state.get("recommendations"),
        "error": state.get("error"),
        "details": state.get("details")
    }
   
    result = search_agent(search_state)
   
    # Update main state with search results
    state.update({
        "raw_input": result["raw_input"],
        "extracted_input": result["extracted_input"],
        "recommendations": result.get("recommendations"),
        "error": result.get("error"),
        "details": result.get("details"),
        "current_step": "search_completed"
    })
   
    return state
 
def recommendation_wrapper(state: MainAgentState) -> MainAgentState:
    """Wrapper for recommendation agent with availability filtering"""
    recommendation_state = {
        "raw_input": state["raw_input"],
        "extracted_input": state["extracted_input"],
        "recommendations": state.get("recommendations"),
        "error": state.get("error"),
        "details": state.get("details")
    }
    
    result = recommendation_agent(recommendation_state)
    
    # ✅ NEW: Filter recommendations by availability
    if result.get("recommendations") and result["recommendations"].get("properties"):
        extracted_input = state.get("extracted_input", {})
        check_in = extracted_input.get("check_in")
        check_out = extracted_input.get("check_out")
        
        if check_in and check_out:
            original_properties = result["recommendations"]["properties"]
            available_properties = filter_available_properties(original_properties, check_in, check_out)
            
            # Update recommendations with filtered properties
            result["recommendations"]["properties"] = available_properties
            result["recommendations"]["total_available"] = len(available_properties)
            result["recommendations"]["total_found"] = len(original_properties)
            
            # Add helpful message if some properties were filtered out
            if len(available_properties) < len(original_properties):
                filtered_count = len(original_properties) - len(available_properties)
                result["details"] = f"Showing {len(available_properties)} available properties out of {len(original_properties)} found. {filtered_count} properties were not available for your dates."
    
    # Update main state with filtered recommendation results
    state.update({
        "recommendations": result.get("recommendations"),
        "error": result.get("error"),
        "details": result.get("details"),
        "current_step": "recommendations_ready"
    })
    
    return state

 
def property_selection_node(state: MainAgentState) -> MainAgentState:
    """Node to handle property selection (placeholder for user interaction)"""
    # This will be handled by the UI, but we set the state for next steps
    state["current_step"] = "property_selected"
    return state

def check_property_availability(hotel_name: str, check_in: str, check_out: str) -> bool:
    """Check if a property is available for the given date range"""
    try:
        from datetime import datetime, timedelta
        
        MONGO_URI = os.getenv("MONGO_URI")
        MONGO_DB = os.getenv("MONGO_DB")
        MONGO_COLLECTION = os.getenv("MONGO_COLLECTION")
        
        client = MongoClient(MONGO_URI)
        db = client[MONGO_DB]
        collection = db[MONGO_COLLECTION]
        
        # Get availability document
        avail_doc = collection.find_one({"data.hotel_name": hotel_name})
        if not avail_doc:
            return False
            
        availability = avail_doc.get("availability", {})
        
        # Generate date range for booking
        check_in_date = datetime.strptime(check_in, "%Y-%m-%d")
        check_out_date = datetime.strptime(check_out, "%Y-%m-%d")
        delta = (check_out_date - check_in_date).days
        
        # Check availability for all nights
        for i in range(delta):
            date_key = str((check_in_date + timedelta(days=i)).day)
            if availability.get(date_key, 0) <= 0:
                return False
                
        return True
        
    except Exception as e:
        logger.error(f"Availability check error for {hotel_name}: {str(e)}")
        return False

def filter_available_properties(properties: list, check_in: str, check_out: str) -> list:
    """Filter properties to show only available ones"""
    if not properties or not check_in or not check_out:
        return properties
        
    available_properties = []
    for prop in properties:
        hotel_name = prop.get("hotel_name")
        if hotel_name and check_property_availability(hotel_name, check_in, check_out):
            # ✅ CRITICAL: Preserve ALL original property data
            available_properties.append(prop.copy())
            
    return available_properties


def booking_wrapper(state: MainAgentState) -> MainAgentState:
    """Simplified wrapper since properties are pre-filtered for availability"""
    
    if not state.get("selected_property"):
        state["error"] = "No property selected"
        return state
    
    # Transform selected property to booking format
    prop = state["selected_property"]
    duration = state["extracted_input"].get("duration", "")
    check_in = state["extracted_input"].get("check_in", "")
    check_out = state["extracted_input"].get("check_out", "")
    nights = parse_duration_nights(duration)
    date_range = get_booking_dates(check_in, check_out)
    price_per_night = prop.get("price", 0)
    total_price = price_per_night * nights

    booking_input = {
        "hotel_name": prop.get("hotel_name", ""),
        "room_type": prop.get("room_type", ""),
        "location": prop.get("location", ""),
        "price": str(total_price),
        "check_in": check_in,
        "check_out": check_out,
        "date_range": date_range
    }
    
    booking_state = {
        "user_input": booking_input,
        "availability": "available",  # ✅ Pre-filtered, so always available
        "payment_link": state.get("payment_link"),
        "payment_link_id": state.get("payment_link_id"),
        "payment_status": state.get("payment_status"),
        "sms_status": state.get("sms_status"),
        "SMS_Sent": state.get("SMS_Sent", False),
        "booking_status": state.get("booking_status"),
        "error": state.get("error"),
        "check_payment": state.get("check_payment", False)
    }
    
    result = booking_agent_node(booking_state)
    
    # Update main state with booking results
    state.update({
        "user_input": result["user_input"],
        "availability": result.get("availability", "available"),
        "payment_link": result.get("payment_link"),
        "payment_link_id": result.get("payment_link_id"),
        "payment_status": result.get("payment_status"),
        "sms_status": result.get("sms_status"),
        "SMS_Sent": result.get("SMS_Sent"),
        "booking_status": result.get("booking_status"),
        "error": result.get("error"),
        "check_payment": result.get("check_payment"),
        "current_step": "booking_completed"
    })
    
    return state

 
# Node: OCR for KYC
 
def kyc_ocr_node(state: MainAgentState) -> MainAgentState:
    try:
        image_path = state.get("booking_id_image_path")
        if not image_path:
            state["error"] = "No ID image uploaded for KYC."
            return state
 
        image = Image.open(image_path)
        ocr_agent = IDInfoExtractionAgent(os.getenv("GROQ_API_KEY"))
        extracted_info = ocr_agent.extract_user_info(image)
 
        if extracted_info is None:
            # ✅ Provide fallback data structure
            state["extracted_info"] = {
                "full_name": None,
                "id_number": None,
                "date_of_birth": None,
                "phone_number": state.get("user_phone_number")  # Use UI phone
            }
            state["error"] = "OCR extraction failed, but continuing with manual phone number"
        else:
            # Preserve phone if manually added
            state["extracted_info"] = extracted_info.__dict__
            if state.get("user_phone_number"):
                state["extracted_info"]["phone_number"] = state.get("user_phone_number")
 
        return state
 
    except Exception as e:
        state["error"] = f"KYC OCR error: {str(e)}"
        return state
 
 
# Node: KYC OTP Verification
 
def kyc_verification_node(state: MainAgentState) -> MainAgentState:
    try:
        # Get phone number from UI input (stored in session state)
        phone = state.get("user_phone_number")  # From Streamlit UI
       
        if not phone:
            state["error"] = "Phone number missing for KYC."
            return state
 
        # Initialize KYC system and set phone number directly
        kyc = KYCSystem()
       
        # Populate KYC system with available data
        extracted = state.get("extracted_info", {})
        kyc.user_data["full_name"] = extracted.get("full_name")
        kyc.user_data["aadhar_number"] = extracted.get("id_number")
        kyc.user_data["dob"] = extracted.get("date_of_birth")
        kyc.user_data["phone_number"] = phone  # ✅ Set phone from UI
 
        # Send OTP
        otp_sent = kyc.collect_and_verify_phone()
 
        state["kyc_obj"] = kyc
        state["otp_message"] = otp_sent["message"]
        state["otp_status"] = otp_sent["status"]
 
        state["kyc_result"] = {
            "full_name": kyc.user_data.get("full_name"),
            "aadhar_number": kyc.user_data.get("aadhar_number"),
            "dob": kyc.user_data.get("phone_number"),
            "kyc_status": "pending"
        }
       
        return state
 
    except Exception as e:
        state["error"] = f"KYC verification error: {str(e)}"
        return state
 
 
# Node: OTP input + validation
 
def kyc_otp_validation_node(state: MainAgentState) -> MainAgentState:
    try:
        otp = state.get("user_otp")
        kyc_obj = state.get("kyc_obj")
        if not kyc_obj or not otp:
            state["error"] = "Missing OTP or KYC object."
            return state
 
        result = kyc_obj.verify_otp(otp)
        if result["status"] == "success":
            state["phone_verified"] = True
           
            # ✅ Initialize kyc_result if it doesn't exist
            if not state.get("kyc_result"):
                state["kyc_result"] = {}
           
            # ✅ Get KYC verification result and update
            kyc_verification = kyc_obj.perform_kyc_verification("mock")
            state["kyc_result"].update(kyc_verification)
           
            return state
        else:
            state["error"] = "OTP verification failed. Please try again."
            return state
 
    except Exception as e:
        state["error"] = f"OTP error: {str(e)}"
        return state
 
 
# Node: KYC Decision Agent
 
# def kyc_decision_node(state: MainAgentState) -> MainAgentState:
#     try:
#         # Validation checks
#         if not state.get("kyc_result"):
#             state["error"] = "KYC result missing for decision making."
#             return state
           
#         if not state.get("extracted_info"):
#             state["error"] = "OCR data missing for decision making."
#             return state
 
#         decision_agent = KYCDecisionAgent(cohere_api_key=os.getenv("COHERE_API_KEY"))
 
#         # Fixed data mapping
#         kyc_data = {
#             "full_name": state["kyc_result"].get("full_name"),
#             "aadhar_number": state["kyc_result"].get("aadhar_number"),
#             "dob": state["kyc_result"].get("dob"),
#             "phone_number": state.get("user_phone_number"),
#             "phone_verified": state.get("phone_verified", False),
#             "kyc_status": state["kyc_result"].get("kyc_status")
#         }
 
#         ocr_data = {
#             "full_name": state["extracted_info"].get("full_name"),
#             "aadhaar_number": state["extracted_info"].get("id_number"),
#             "dob": state["extracted_info"].get("date_of_birth")
#         }
 
#         result = decision_agent.make_decision(kyc_data, ocr_data)
       
#         # Safe result handling
#         if result is None:
#             state["error"] = "Decision agent returned no result."
#             return state
 
#         if hasattr(result, '__dict__'):
#             state["decision_result"] = result.__dict__
#         else:
#             state["decision_result"] = result if isinstance(result, dict) else {"error": "Invalid result format"}
 
#         return state
   
#     except Exception as e:
#         state["error"] = f"Decision agent error: {str(e)}"
#         return state
def kyc_decision_node(state: MainAgentState) -> MainAgentState:
    try:
        # Validation checks
        if not state.get("kyc_result"):
            state["error"] = "KYC result missing for decision making."
            return state
           
        if not state.get("extracted_info"):
            state["error"] = "OCR data missing for decision making."
            return state
 
        # Validate API key
        cohere_api_key = os.getenv("COHERE_API_KEY")
        if not cohere_api_key:
            state["error"] = "COHERE_API_KEY not found in environment variables."
            return state
 
        decision_agent = KYCDecisionAgent(cohere_api_key=cohere_api_key)
 
        # Enhanced data mapping with null checks
        kyc_data = {
            "full_name": state["kyc_result"].get("full_name"),
            "aadhar_number": state["kyc_result"].get("aadhar_number") or state["kyc_result"].get("aadhaar_number"),
            "dob": state["kyc_result"].get("dob") or state["kyc_result"].get("date_of_birth"),
            "phone_number": state.get("user_phone_number"),
            "phone_verified": state.get("phone_verified", False),
            "kyc_status": state["kyc_result"].get("kyc_status", "pending")
        }
 
        ocr_data = {
            "full_name": state["extracted_info"].get("full_name"),
            "aadhaar_number": state["extracted_info"].get("id_number") or state["extracted_info"].get("aadhaar_number"),
            "dob": state["extracted_info"].get("date_of_birth") or state["extracted_info"].get("dob")
        }
 
        # Log data for debugging
        logger.info(f"KYC Data: {kyc_data}")
        logger.info(f"OCR Data: {ocr_data}")
 
        result = decision_agent.make_decision(kyc_data, ocr_data)
       
        # Safe result handling with proper structure conversion
        if result is None:
            state["error"] = "Decision agent returned no result."
            return state
 
        # Convert DecisionResult to expected format
        if hasattr(result, '__dict__'):
            result_dict = result.__dict__
            # Convert enum values to strings and create expected structure
            state["decision_result"] = {
                "approved": result_dict.get("decision") == DecisionType.APPROVE or str(result_dict.get("decision", "")).lower() == "approve",
                "decision": str(result_dict.get("decision", "")).replace("DecisionType.", "").lower(),
                "risk_level": str(result_dict.get("risk_level", "")).replace("RiskLevel.", "").lower(),
                "confidence_score": result_dict.get("confidence_score", 0.0),
                "reasons": result_dict.get("reasons", []),
                "recommendations": result_dict.get("recommendations", []),
                "additional_checks_required": result_dict.get("additional_checks_required", []),
                "metadata": result_dict.get("metadata", {}),
                "reason": "; ".join(result_dict.get("reasons", ["Processing completed"]))
            }
        else:
            state["decision_result"] = {
                "approved": False,
                "reason": "Invalid result format from decision agent",
                "error": "Invalid result format"
            }
 
        logger.info(f"Final decision result: {state['decision_result']}")
        return state
   
    except Exception as e:
        error_msg = f"Decision agent error: {str(e)}"
        logger.error(error_msg)
        state["error"] = error_msg
        state["decision_result"] = {
            "approved": False,
            "reason": f"System error: {str(e)}",
            "error": str(e)
        }
        return state
 
def payment_wrapper(state: MainAgentState) -> MainAgentState:
    """Wrapper for payment agent to work with main state"""
    payment_state = {
        "user_input": state["user_input"],
        "availability": state.get("availability"),
        "payment_link": state.get("payment_link"),
        "payment_link_id": state.get("payment_link_id"),
        "payment_status": state.get("payment_status"),
        "sms_status": state.get("sms_status"),
        "SMS_Sent": state.get("SMS_Sent"),
        "booking_status": state.get("booking_status"),
        "error": state.get("error"),
        "check_payment": state.get("check_payment", False)
    }
   
    result = payment_agent(payment_state)
   
    # Update main state with payment results
    state.update({
        "payment_link": result.get("payment_link"),
        "payment_link_id": result.get("payment_link_id"),
        "payment_status": result.get("payment_status"),
        "error": result.get("error"),
        "current_step": "payment_completed"
    })
   
    return state

def finalize_booking_and_update_db(state: MainAgentState):
    MONGO_URI = os.getenv("MONGO_URI")
    MONGO_DB = os.getenv("MONGO_DB")         # Availability DB
    MONGO_DB_2 = os.getenv("MONGO_DB_2")     # Room occupancy DB
    MONGO_COLLECTION = os.getenv("MONGO_COLLECTION")

    client = MongoClient(MONGO_URI)
    db_avail = client[MONGO_DB]
    db_rooms = client[MONGO_DB_2]
    collection_avail = db_avail[MONGO_COLLECTION]
    collection_rooms = db_rooms[MONGO_COLLECTION]

    hotel_name = state["selected_property"].get("hotel_name")
    check_in = state["extracted_input"].get("check_in")
    check_out = state["extracted_input"].get("check_out")
    aadhar = state["extracted_info"].get("id_number")

    if not all([hotel_name, check_in, check_out, aadhar]):
        state["error"] = "Missing required fields for booking finalization."
        return state

    day_in = int(datetime.strptime(check_in, "%Y-%m-%d").day)
    day_out = int(datetime.strptime(check_out, "%Y-%m-%d").day)

    ### Step 1: Update Room Occupancy in MONGO_DB_2 ###
    room_doc = collection_rooms.find_one({"hotel_name": hotel_name})
    if not room_doc:
        state["error"] = f"Room DB: Hotel '{hotel_name}' not found."
        return state

    days = room_doc["days"]
    assigned_room = None

    for room_id in ["room_1", "room_2", "room_3"]:
        if all(str(day) in days and days[str(day)].get(room_id) in [None, "", "null"] for day in range(day_in, day_out)):
            assigned_room = room_id
            break

    if not assigned_room:
        state["error"] = "No single room available for full duration."
        return state

    for day in range(day_in, day_out):
        days[str(day)][assigned_room] = aadhar

    collection_rooms.update_one(
        {"hotel_name": hotel_name},
        {"$set": {"days": days}}
    )

    ### Step 2: Reduce Availability in MONGO_DB ###
    avail_doc = collection_avail.find_one({"data.hotel_name": hotel_name})
    if not avail_doc:
        state["error"] = f"Availability DB: Hotel '{hotel_name}' not found."
        return state

    availability = avail_doc["availability"]

    for day in range(day_in, day_out):
        key = str(day)
        if key in availability and availability[key] > 0:
            availability[key] -= 1
        else:
            state["error"] = f"Invalid or full availability for day {key}."
            return state

    collection_avail.update_one(
        {"data.hotel_name": hotel_name},
        {"$set": {"availability": availability}}
    )

    return state

 # OCR node
def ocr_node(state: MainAgentState) -> MainAgentState:
    try:
        image_path = state['id_image_path']
        image = Image.open(image_path)
 
        ocr_agent = IDInfoExtractionAgent(os.getenv("GROQ_API_KEY"))
        user_info = ocr_agent.extract_user_info(image)
 
        state["extracted_info"] = user_info.__dict__
        return state
    except Exception as e:
        state["error"] = f"OCR error: {str(e)}"
        return state
   
# Biometric verification node
def biometric_node(state: MainAgentState) -> MainAgentState:
    try:
        image_path = state["id_image_path"]
        id_image = cv2.imread(image_path)
        id_face = extract_face(id_image)
 
        if id_face is None:
            state["verification_status"] = False
            state["error"] = "No face found in ID image"
            return state
 
        selfie = capture_selfie(name=state["extracted_info"].get("full_name", "User"))
        selfie_face = extract_face(selfie)
 
        if selfie_face is None:
            state["verification_status"] = False
            state["error"] = "No face detected in selfie"
            return state
 
        verified, error = verify_faces(id_face, selfie_face)
        state["verification_status"] = verified
        state["error"] = error
        return state
 
    except Exception as e:
        state["verification_status"] = False
        state["error"] = f"Biometric error: {str(e)}"
        return state
 
# Conditional routing functions
def route_after_search(state: MainAgentState):
    """Route after search extraction"""
    if state.get("error"):
        return END
    return "recommendation_agent"
 
def route_after_recommendations(state: MainAgentState):
    """Route after getting recommendations"""
    if state.get("error"):
        return END
    if state.get("recommendations") and state["recommendations"].get("properties"):
        return "property_selection"
    return END
 
def route_after_property_selection(state: MainAgentState):
    """Route after property selection"""
    if state.get("error"):
        return END
    if state.get("selected_property"):
        return "booking_agent"
    return END
 
def route_after_booking(state: MainAgentState):
    """Simplified routing since properties are pre-filtered"""
    if state.get("error"):
        return END
    
    # Since properties are pre-filtered, availability should always be "available"
    availability = state.get("availability", "")
    if "available" in availability.lower():
        return "kyc_ocr"
    else:
        # This shouldn't happen with pre-filtering, but handle gracefully
        state["error"] = "Unexpected availability issue. Please try again."
        return END

 
def route_after_validation(state: MainAgentState):
    "Route after otp validation"
    if state.get("error"):
        return END
    if state.get("phone_verified"):
        return "kyc_decision"
    return END
 
def route_after_decision(state: MainAgentState):
    if state.get("error"):
        return END
   
    result = state.get("decision_result", {})
    if result.get("approved") is True:
        return "payment_agent"
    return END
 
def route_after_payment(state: MainAgentState):
    """Route after payment processing"""
    if state.get("error"):
        return END
 
    payment_status = state.get("payment_status")
 
    # If SMS already sent, proceed to ID verification
    if payment_status == "captured":
        return "extract_id_info"
 
    return END
 
# Build the main orchestrator graph
def build_main_orchestrator():
    graph_builder = StateGraph(MainAgentState)
 
    # --- Existing nodes ---
    graph_builder.add_node("search_agent", search_wrapper)
    graph_builder.add_node("recommendation_agent", recommendation_wrapper)
    graph_builder.add_node("property_selection", property_selection_node)
    graph_builder.add_node("booking_agent", booking_wrapper)
    graph_builder.add_node("payment_agent", payment_wrapper)
    graph_builder.add_node("kyc_ocr", kyc_ocr_node)
    graph_builder.add_node("kyc_verification", kyc_verification_node)
    graph_builder.add_node("kyc_otp_validation", kyc_otp_validation_node)
    graph_builder.add_node("kyc_decision", kyc_decision_node)
 
    # --- New ID verification nodes ---
    graph_builder.add_node("extract_id_info", ocr_node)
    graph_builder.add_node("biometric_verification", biometric_node)
 
    # --- Edges ---
    graph_builder.add_conditional_edges("search_agent", route_after_search)
    graph_builder.add_conditional_edges("recommendation_agent", route_after_recommendations)
    graph_builder.add_conditional_edges("property_selection", route_after_property_selection)
    graph_builder.add_conditional_edges("booking_agent", route_after_booking)
    graph_builder.add_edge("kyc_ocr", "kyc_verification")
    graph_builder.add_edge("kyc_verification", "kyc_otp_validation")
    graph_builder.add_conditional_edges("kyc_otp_validation", route_after_validation)
    graph_builder.add_conditional_edges("kyc_decision", route_after_decision)
    graph_builder.add_conditional_edges("payment_agent", route_after_payment)
 
    # --- ID verification path ---
    graph_builder.add_edge("extract_id_info", "biometric_verification")
    graph_builder.set_finish_point("biometric_verification")
 
    graph_builder.set_entry_point("search_agent")
    return graph_builder.compile()
 
 
# Main orchestrator instance
main_orchestrator = build_main_orchestrator()
 
def run_booking_flow(user_message: str):
    """Run the complete booking flow"""
    initial_state = {
        "raw_input": user_message,
        "extracted_input": None,
        "recommendations": None,
        "selected_property": None,
        "user_input": None,
        "availability": None,
        "decision_result": None,
        "booking_id_image_path": None,
        "kyc_obj":None,
        "otp_status":None,
        "otp_message":None,
        "user_otp":None,
        "kyc_result":None,
        "phone_verified":None,
        "payment_link": None,
        "payment_link_id": None,
        "payment_status": None,
        "sms_status": None,
        "SMS_Sent": False,
        "booking_status": None,
        "check_payment": False,
        "current_step": "starting",
        "id_image_path": None,
        "extracted_info": None,
        "verification_status": None,
        "verified": False,
        "error": None,
        "details": None
    }
   
    return main_orchestrator.invoke(initial_state)
 
def select_property_and_continue(state: MainAgentState, selected_property: dict):
    """Continue the flow after property selection"""
    state["selected_property"] = selected_property
    state["current_step"] = "property_selected"
   
    # Continue from booking agent
    remaining_graph = StateGraph(MainAgentState)
    remaining_graph.add_node("booking_agent", booking_wrapper)
    remaining_graph.add_node("kyc_ocr", kyc_ocr_node)
    remaining_graph.add_node("kyc_verification", kyc_verification_node)
    remaining_graph.add_node("kyc_otp_validation", kyc_otp_validation_node)
    remaining_graph.add_node("kyc_decision", kyc_decision_node)
    remaining_graph.add_node("payment_agent", payment_wrapper)
    remaining_graph.add_conditional_edges("booking_agent", route_after_booking)
    remaining_graph.add_edge("kyc_ocr", "kyc_otp_validation")
    remaining_graph.add_conditional_edges("kyc_otp_validation", route_after_validation)
    remaining_graph.add_conditional_edges("kyc_decision", route_after_decision)
    remaining_graph.add_conditional_edges("payment_agent", route_after_payment)
    remaining_graph.set_entry_point("booking_agent")
   
    compiled_remaining = remaining_graph.compile()
    return compiled_remaining.invoke(state)
 
def check_payment_and_complete(state: MainAgentState):
    """Check payment status and complete booking"""
    state["check_payment"] = True

    # Run payment check
    state = payment_wrapper(state)

    # If payment is successful and not already processed
    if state.get("payment_status") == "captured" and not state.get("SMS_Sent"):
        state["check_payment"] = False
        state = booking_wrapper(state)
        
        # ✅ Update MongoDB with booking data
        state = finalize_booking_and_update_db(state)
    return state

 
def verify_identity_and_continue(state: MainAgentState) -> MainAgentState:
    """Run only ID extraction and biometric verification steps"""
    graph = StateGraph(MainAgentState)
    graph.add_node("extract_id_info", ocr_node)
    graph.add_node("biometric_verification", biometric_node)
    graph.add_edge("extract_id_info", "biometric_verification")
    graph.set_entry_point("extract_id_info")
    graph.set_finish_point("biometric_verification")
   
    compiled = graph.compile()
    return compiled.invoke(state)