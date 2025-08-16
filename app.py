import streamlit as st
import os
from mainOrchestrator import run_booking_flow, select_property_and_continue, check_payment_and_complete, verify_identity_and_continue, booking_wrapper
from search_recommendation_agent import parse_duration_nights
from mainOrchestrator import kyc_ocr_node, kyc_verification_node
from mainOrchestrator import kyc_otp_validation_node, kyc_decision_node
from pymongo import MongoClient
from datetime import datetime, timedelta

def check_booking_today_in_mongo2(hotel_name: str, aadhar_id: str):
    try:
        client = MongoClient(os.getenv("MONGO_URI"))  # or your MongoDB URI
        db = client[os.getenv("MONGO_DB_2")]  # Replace with your actual room DB name
        collection = db[os.getenv("MONGO_COLLECTION")]  # Replace with actual collection

        today_day = str(datetime.now().day)  # '1', '2', etc.
        document = collection.find_one({"hotel_name": hotel_name})

        if not document:
            return False, None

        day_data = document.get("days", {}).get(today_day)
        if not day_data:
            return False, None

        for room, occupant in day_data.items():
            if occupant == aadhar_id:
                return True, room  # ✅ Booking exists

        return False, None  # ❌ No match
    except Exception as e:
        print("Error during MongoDB_2 check:", e)
        return False, None

def detect_missing_dates(user_input: str) -> bool:
    """
    Detect if user input is missing date information
    Returns True if dates are missing and calendar widget should be shown
    """
    import re
    from datetime import datetime
    
    # Convert to lowercase for easier matching
    input_lower = user_input.lower()
    
    # Common date patterns to look for
    date_patterns = [
        r'\d{1,2}(st|nd|rd|th)?\s+(of\s+)?(january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)',
        r'\d{1,2}[/-]\d{1,2}[/-]\d{2,4}',
        r'(january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\s+\d{1,2}',
        r'(today|tomorrow|next week|this week)',
        r'from\s+\d{1,2}',
        r'on\s+\d{1,2}',
        r'\d{1,2}\s+(days?|nights?)\s+from',
        r'check.?in',
        r'check.?out'
    ]
    
    # Check if any date pattern exists
    for pattern in date_patterns:
        if re.search(pattern, input_lower):
            return False  # Dates found, no need for calendar
    
    # Check for duration without specific dates
    duration_patterns = [
        r'\d+\s+(days?|nights?)',
        r'for\s+\d+',
        r'stay\s+\d+'
    ]
    
    has_duration = any(re.search(pattern, input_lower) for pattern in duration_patterns)
    
    # If has duration but no specific dates, still need calendar
    if has_duration:
        return True
    
    # If no date patterns found at all, need calendar
    return True

def main():
    st.set_page_config(page_title="Hotel Booking System", page_icon="🏨", layout="wide")
   
    st.title("🏨 Hotel Booking System")
    st.markdown("### Find and book your perfect hotel with AI assistance")
   
    # Initialize session state
    if 'booking_state' not in st.session_state:
        st.session_state.booking_state = None
    if 'current_step' not in st.session_state:
        st.session_state.current_step = 'search'
    if 'selected_property' not in st.session_state:
        st.session_state.selected_property = None
    if 'payment_started' not in st.session_state:
        st.session_state.payment_started = False
    if 'kyc_started' not in st.session_state:
        st.session_state.kyc_started = False
    if 'otp_requested' not in st.session_state:
        st.session_state.otp_requested = False
    if 'kyc_phone_number' not in st.session_state:
        st.session_state.kyc_phone_number = None
    if 'needs_date_input' not in st.session_state:
        st.session_state.needs_date_input = False
    if 'original_user_input' not in st.session_state:
        st.session_state.original_user_input = ""
    if 'selected_dates' not in st.session_state:
        st.session_state.selected_dates = None

    # Step 1: Search Input
    if st.session_state.current_step == 'search':
        st.subheader("🔍 Tell us what you're looking for")
    
        # Example inputs
        st.markdown("**Example inputs:**")
        st.markdown("- *I need a hotel in Goa for 2 days from 2nd of July*")
        st.markdown("- *Looking for a budget hotel in Mumbai under 3000 with free breakfast*")
        st.markdown("- *Want a luxury hotel in Bangalore with pool and spa for 5 nights*")
        st.markdown("- *Need a hotel in Pune* (dates will be asked separately)")
    
        user_input = st.text_area(
            "Describe your hotel requirements:",
            placeholder="e.g., I need a hotel in Goa for 2 days from 2nd of July with sea view",
            height=100
        )
    
        col1, col2 = st.columns([1, 4])
    
        with col1:
            if st.button("🔍 Search Hotels", type="primary"):
                if user_input.strip():
                    # Check if dates are missing
                    if detect_missing_dates(user_input.strip()):
                        # Store original input and show calendar
                        st.session_state.original_user_input = user_input.strip()
                        st.session_state.needs_date_input = True
                        st.session_state.current_step = 'date_selection'
                        st.rerun()
                    else:
                        # Proceed with normal flow
                        with st.spinner("Searching for hotels..."):
                            try:
                                state = run_booking_flow(user_input)
                                st.session_state.booking_state = state
                            
                                if state.get('error'):
                                    st.error(f"Error: {state['error']}")
                                    if state.get('details'):
                                        st.error(f"Details: {state['details']}")
                                else:
                                    st.session_state.current_step = 'recommendations'
                                    st.rerun()
                            except Exception as e:
                                st.error(f"An error occurred: {str(e)}")
                else:
                    st.warning("Please enter your hotel requirements")
    
        with col2:
            if st.button("🔄 Reset", type="secondary"):
                # Clear session state
                st.session_state.booking_state = None
                st.session_state.current_step = 'search'
                st.session_state.selected_property = None
                st.session_state.payment_started = False
                st.session_state.kyc_started = False
                st.session_state.otp_requested = False
                st.session_state.kyc_phone_number = None
                st.session_state.needs_date_input = False
                st.session_state.original_user_input = ""
                st.session_state.selected_dates = None
                st.rerun()

    # Step 1.5: Date selection in case it has not been mentioned in the prompt already
    elif st.session_state.current_step == 'date_selection':
        st.subheader("📅 Select Your Travel Dates")
        
        st.info(f"**Your search:** {st.session_state.original_user_input}")
        st.markdown("Please select your check-in and check-out dates to find available hotels.")
        
        # Date selection
        col1, col2 = st.columns(2)
        
        with col1:
            check_in_date = st.date_input(
                "📅 Check-in Date",
                value=datetime.now().date(),
                min_value=datetime.now().date(),
                help="Select your arrival date"
            )
        
        with col2:
            # Default check-out to next day
            default_checkout = datetime.now().date() + timedelta(days=1)
            check_out_date = st.date_input(
                "📅 Check-out Date", 
                value=default_checkout,
                min_value=check_in_date + timedelta(days=1) if check_in_date else default_checkout,
                help="Select your departure date"
            )
        
        # Validate dates
        if check_out_date <= check_in_date:
            st.error("Check-out date must be after check-in date")
        else:
            # Calculate nights
            nights = (check_out_date - check_in_date).days
            st.success(f"✅ **{nights} night{'s' if nights != 1 else ''}** from {check_in_date.strftime('%B %d, %Y')} to {check_out_date.strftime('%B %d, %Y')}")
            
            # Continue button
            col1, col2 = st.columns([1, 4])
            
            with col1:
                if st.button("🔍 Search Hotels", type="primary"):
                    # Construct enhanced user input with dates
                    enhanced_input = f"{st.session_state.original_user_input} from {check_in_date.strftime('%Y-%m-%d')} to {check_out_date.strftime('%Y-%m-%d')} for {nights} nights"
                    
                    with st.spinner("Searching for hotels..."):
                        try:
                            state = run_booking_flow(enhanced_input)
                            st.session_state.booking_state = state
                            
                            if state.get('error'):
                                st.error(f"Error: {state['error']}")
                                if state.get('details'):
                                    st.error(f"Details: {state['details']}")
                            else:
                                st.session_state.current_step = 'recommendations'
                                st.rerun()
                        except Exception as e:
                            st.error(f"An error occurred: {str(e)}")
            
            with col2:
                if st.button("⬅️ Back to Search", type="secondary"):
                    st.session_state.current_step = 'search'
                    st.session_state.needs_date_input = False
                    st.rerun()

   
    # Step 2: Show Recommendations
    elif st.session_state.current_step == 'recommendations':
        state = st.session_state.booking_state
       
        if state and state.get('recommendations'):
            st.subheader("🏨 Recommended Hotels")
           
            # Show extracted search parameters
            if state.get('extracted_input'):
                extracted = state['extracted_input']
                st.markdown("**Your search parameters:**")
                cols = st.columns(4)
               
                with cols[0]:
                    if extracted.get('location'):
                        st.info(f"📍 **Location:** {extracted['location']}")
               
                with cols[1]:
                    if extracted.get('check_in'):
                        st.info(f"📅 **Check-in:** {extracted['check_in']}")
               
                with cols[2]:
                    if extracted.get('duration'):
                        st.info(f"⏱️ **Duration:** {extracted['duration']}")
               
                with cols[3]:
                    budget = extracted.get('budget', {})
                    if budget:
                        budget_text = ""
                        if budget.get('min') and budget.get('max'):
                            budget_text = f"₹{budget['min']}-{budget['max']}"
                        elif budget.get('min'):
                            budget_text = f"₹{budget['min']}+"
                        elif budget.get('max'):
                            budget_text = f"Under ₹{budget['max']}"
                        if budget_text:
                            st.info(f"💰 **Budget:** {budget_text}")
               
                if extracted.get('facilities'):
                    st.info(f"🏷️ **Facilities:** {', '.join(extracted['facilities'])}")
           
            st.markdown("---")
           
            # Show recommendations
            recommendations = state['recommendations']
            properties = recommendations.get('properties', [])
           
            # In the recommendations step, around line 150
            if properties:
                # Show filtering information
                recommendations = state['recommendations']
                total_found = recommendations.get('total_found', len(properties))
                total_available = recommendations.get('total_available', len(properties))
                
                if total_found > total_available:
                    st.info(f"ℹ️ Showing {total_available} available hotels out of {total_found} found matching your criteria")
                else:
                    st.markdown(f"**Found {len(properties)} available hotels matching your criteria:**")
                
                # Display properties (same as before)
                for i, prop in enumerate(properties):
                    with st.container():
                        col1, col2, col3 = st.columns([3, 2, 1])
                        
                        with col1:
                            st.markdown(f"### {prop.get('hotel_name', 'Unknown Hotel')}")
                            st.markdown(f"📍 **Location:** {prop.get('location', 'N/A')}")
                            st.markdown(f"🛏️ **Room Type:** {prop.get('room_type', 'N/A')}")
                            
                            facilities = prop.get('facilities', [])
                            if facilities:
                                st.markdown(f"🏷️ **Facilities:** {', '.join(facilities)}")
                            
                            # ✅ Show availability confirmation
                            st.markdown("✅ **Available for your dates**")
                        
                        with col2:
                            st.markdown(f"### ₹{prop.get('price', 'N/A')}")
                            st.markdown("*per night*")
                        
                        with col3:
                            if st.button(f"Book Now", key=f"select_{i}", type="primary"):
                                st.session_state.selected_property = prop
                                st.session_state.current_step = 'booking'
                                st.rerun()
                    
                    st.markdown("---")

               
                # Back button
                if st.button("⬅️ Back to Search"):
                    st.session_state.current_step = 'search'
                    st.rerun()
            else:
                st.warning("No hotels found matching your criteria. Please try different search terms.")
                if st.button("⬅️ Back to Search"):
                    st.session_state.current_step = 'search'
                    st.rerun()
        else:
            st.error("No recommendations available. Please start a new search.")
            if st.button("⬅️ Back to Search"):
                st.session_state.current_step = 'search'
                st.rerun()
   
    # Step 3: Booking Process
    elif st.session_state.current_step == 'booking':
        if st.session_state.selected_property:
            prop = st.session_state.selected_property
            
            st.subheader("🏨 Booking Details")
            st.success("✅ This hotel is available for your selected dates!")
            
            # Show selected hotel details
            st.markdown(f"**Hotel:** {prop.get('hotel_name', 'N/A')}")
            st.markdown(f"**Location:** {prop.get('location', 'N/A')}")
            st.markdown(f"**Room Type:** {prop.get('room_type', 'N/A')}")
            
            # Directly proceed to KYC
            if st.button("Continue to KYC Verification", type="primary"):
                with st.spinner("Preparing booking..."):
                    try:
                        state = st.session_state.booking_state
                        state["selected_property"] = prop
                        
                        updated_state = booking_wrapper(state)
                        st.session_state.booking_state = updated_state
                        
                        if updated_state.get('error'):
                            st.error(f"Error: {updated_state['error']}")
                        else:
                            st.session_state.current_step = "kyc_upload"
                            st.rerun()
                    except Exception as e:
                        st.error(f"An error occurred: {str(e)}")

           
 
    # Step 4: KYC Document Upload and Phone Number
    elif st.session_state.current_step == 'kyc_upload':
        st.subheader("📄 KYC Verification - Document Upload")
        st.info("Please upload your government ID and provide your phone number for verification.")
       
        # Create temp directory if it doesn't exist
        os.makedirs("temp", exist_ok=True)
       
        # Document upload
        uploaded_file = st.file_uploader("📤 Upload your government ID (e.g., Aadhaar card, PAN card, Driver's License)", type=["jpg", "jpeg", "png"])
       
        # Phone number input
        phone_number = st.text_input("📱 Enter your phone number for OTP verification:",
                                   placeholder="e.g., 9876543210 or +919876543210",
                                   help="Enter the phone number where you want to receive the OTP")
       
        # Validate and process
        if uploaded_file is not None and phone_number.strip():
            # Save the uploaded file
            kyc_image_path = f"temp/kyc_{uploaded_file.name.replace(' ', '_')}"
            with open(kyc_image_path, "wb") as f:
                f.write(uploaded_file.read())
           
            # Display uploaded image for confirmation
            st.image(uploaded_file, caption="Uploaded ID Document", width=300)
           
            # Update state with KYC image path and phone number
            state = st.session_state.booking_state
            state["booking_id_image_path"] = kyc_image_path
            # Store phone number in session state and state
            st.session_state.kyc_phone_number = phone_number.strip()
            state["user_phone_number"] = phone_number.strip()
            st.session_state.booking_state = state
           
            # Show confirmation
            st.success("✅ Document uploaded successfully!")
            st.info(f"📱 OTP will be sent to: {phone_number}")
           
            if st.button("🔍 Process KYC Document & Send OTP", type="primary"):
                with st.spinner("Processing your KYC document and sending OTP..."):
                    try:
                       
                        # Process OCR
                        state = kyc_ocr_node(state)
                        if state.get('error'):
                            st.error(f"KYC OCR Error: {state['error']}")
                        else:
                            # Process verification (OTP) - now with user-provided phone number
                            state = kyc_verification_node(state)
                            st.session_state.booking_state = state
                           
                            if state.get('error'):
                                st.error(f"OTP Sending Error: {state['error']}")
                            else:
                                st.session_state.otp_requested = True
                                st.session_state.current_step = 'kyc_otp'
                                st.rerun()
                    except Exception as e:
                        st.error(f"KYC processing error: {str(e)}")
       
        elif uploaded_file is not None:
            st.warning("Please enter your phone number to continue.")
        elif phone_number.strip():
            st.warning("Please upload your government ID document to continue.")
       
        if st.button("⬅️ Back to Booking"):
            st.session_state.current_step = 'booking'
            st.session_state.kyc_started = False
            st.rerun()
 
    # Step 5: KYC OTP Verification
    elif st.session_state.current_step == 'kyc_otp':
        st.subheader("📱 KYC Verification - OTP")
       
        state = st.session_state.booking_state
       
        # Display phone number for confirmation
        if st.session_state.kyc_phone_number:
            st.info(f"📱 OTP has been sent to: {st.session_state.kyc_phone_number}")
       
        if state.get('otp_message'):
            st.success(f"📨 {state['otp_message']}")
       
        # Show extracted information from ID document
        if state.get('extracted_info'):
            if st.session_state.kyc_phone_number:
                state["extracted_info"]["phone_number"] = st.session_state.kyc_phone_number
            st.session_state.booking_state = state
            extracted = state['extracted_info']
            st.markdown("### 📋 Extracted Information from ID Document:")
           
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"**Name:** {extracted.get('full_name', 'N/A')}")
                st.markdown(f"**ID Number:** {extracted.get('id_number', 'N/A')}")
            with col2:
                st.markdown(f"**Date of Birth:** {extracted.get('date_of_birth', 'N/A')}")
                st.markdown(f"**Phone (for OTP):** {st.session_state.kyc_phone_number}")
           
            st.markdown("---")
       
        # OTP Input
        otp_input = st.text_input("🔢 Enter the 6-digit OTP sent to your phone:",
                                max_chars=6,
                                type="password",
                                help="Check your SMS for the OTP code")
       
        col1, col2, col3 = st.columns([1, 1, 2])
       
        with col1:
            if st.button("✅ Verify OTP", type="primary"):
                if otp_input.strip():
                    with st.spinner("Verifying OTP..."):
                        try:
                            
                           
                            # Add OTP to state
                            state['user_otp'] = otp_input.strip()
                            st.session_state.booking_state = state
                           
                            # Validate OTP
                            state = kyc_otp_validation_node(state)
                            if state.get('error'):
                                st.error(f"OTP Verification Error: {state['error']}")
                            else:
                                # Run decision agent
                                state = kyc_decision_node(state)
                                st.session_state.booking_state = state
                               
                                if state.get('error'):
                                    st.error(f"Decision Error: {state['error']}")
                                else:
                                    decision = state.get('decision_result', {})
                                    if decision.get('approved'):
                                        st.success("✅ KYC Verification Successful!")
                                        st.balloons()
                                        st.session_state.current_step = 'payment'
                                        st.rerun()
                                    else:
                                        st.error(f"❌ KYC Verification Failed: {decision.get('reason', 'Unknown reason')}")
                        except Exception as e:
                            st.error(f"Verification error: {str(e)}")
                else:
                    st.warning("Please enter the OTP")
       
        with col2:
            if st.button("🔄 Resend OTP", type="secondary"):
                with st.spinner("Resending OTP..."):
                    try: 
                        # Resend OTP
                        state = kyc_verification_node(state)
                        st.session_state.booking_state = state
                       
                        if state.get('error'):
                            st.error(f"Error resending OTP: {state['error']}")
                        else:
                            st.success("📨 OTP has been resent to your phone!")
                    except Exception as e:
                        st.error(f"Error resending OTP: {str(e)}")
       
        with col3:
            if st.button("⬅️ Back to Upload"):
                st.session_state.current_step = 'kyc_upload'
                st.session_state.otp_requested = False
                st.rerun()
 
    # Step 6: Payment
    elif st.session_state.current_step == 'payment':
        st.subheader("💳 Payment")
       
        state = st.session_state.booking_state
        prop = st.session_state.selected_property
       
        if not st.session_state.payment_started:
            # Show KYC success
            st.success("✅ KYC Verification Completed Successfully!")
           
            # Show payment details
            if prop and state.get('extracted_input'):
                duration_str = state.get("extracted_input", {}).get("duration", "")
                num_nights = parse_duration_nights(duration_str)
                price_per_night = prop.get("price", 0)
                total_price = price_per_night * num_nights
               
                st.info(f"💰 **Total Amount:** ₹{price_per_night} × {num_nights} nights = ₹{total_price}")
           
            if st.button("💳 Generate Payment Link", type="primary"):
                with st.spinner("Generating payment link..."):
                    try:
                        from mainOrchestrator import payment_wrapper
                       
                        # Generate payment link
                        state = payment_wrapper(state)
                        st.session_state.booking_state = state
                       
                        if state.get('error'):
                            st.error(f"Payment Error: {state['error']}")
                        elif state.get('payment_link'):
                            st.session_state.payment_started = True
                            st.rerun()
                        else:
                            st.error("Unable to generate payment link. Please try again.")
                    except Exception as e:
                        st.error(f"Payment generation error: {str(e)}")
       
        else:
            # Show payment link
            if state.get('payment_link'):
                st.success("💳 Payment Link Generated!")
               
                # Payment link
                st.markdown(f"**[🔗 Complete Payment]({state['payment_link']})**")
                st.info("Please complete the payment using the link above.")
               
                # Payment check
                col1, col2 = st.columns(2)
               
                with col1:
                    if st.button("🔄 Check Payment Status", type="secondary"):
                        with st.spinner("Checking payment status..."):
                            try:
                                updated_state = check_payment_and_complete(state)
                                st.session_state.booking_state = updated_state
                               
                                if updated_state.get('payment_status') == 'captured':
                                    st.session_state.current_step = 'confirmation'
                                    st.rerun()
                                elif updated_state.get('payment_status') == 'failed':
                                    st.error("Payment failed. Please try again.")
                                else:
                                    st.warning("Payment is still pending. Please complete the payment.")
                            except Exception as e:
                                st.error(f"Error checking payment: {str(e)}")
               
                with col2:
                    if st.button("⬅️ Back to Hotels"):
                        st.session_state.current_step = 'recommendations'
                        st.session_state.payment_started = False
                        st.session_state.kyc_started = False
                        st.rerun()
   
    # Step 7: Confirmation
    elif st.session_state.current_step == 'confirmation':
        st.subheader("🎉 Booking Confirmed!")
       
        state = st.session_state.booking_state
        prop = st.session_state.selected_property
       
        if state and prop:
            st.success("Your hotel booking has been confirmed!")
           
            # Show booking details
            col1, col2 = st.columns(2)
           
            with col1:
                st.markdown("### 📋 Booking Summary")
                st.markdown(f"**Hotel:** {prop.get('hotel_name', 'N/A')}")
                st.markdown(f"**Location:** {prop.get('location', 'N/A')}")
                st.markdown(f"**Room Type:** {prop.get('room_type', 'N/A')}")
                st.markdown(f"**Check-in:** {state.get('extracted_input', {}).get('check_in', 'N/A')}")
                duration_str = state.get("extracted_input", {}).get("duration", "")
                num_nights = parse_duration_nights(duration_str)
                price_per_night = prop.get("price", 0)
                total_price = price_per_night * num_nights
                st.markdown(f"**Amount Paid:** ₹{price_per_night} × {num_nights} nights = ₹{total_price}")
           
            with col2:
                st.markdown("### 📱 Confirmation")
                if state.get('sms_status'):
                    st.success(f"SMS Status: {state['sms_status']}")
                if state.get('booking_status'):
                    st.success(f"Booking Status: {state['booking_status']}")
               
                st.info("📧 Confirmation details have been sent to your registered contact.")
           
            # Proceed to final verification
            if st.button("🔐 Proceed to Final Identity Verification"):
                st.session_state.current_step = 'final_verify'
                st.rerun()
 
    # Step 8: Final ID Verification
    elif st.session_state.current_step == 'final_verify':
        st.subheader("🔐 Final Step: Identity Verification")
 
        state = st.session_state.booking_state
 
        if not state.get("payment_status") == "captured":
            st.error("Payment not verified. Please go back and complete the payment.")
            if st.button("⬅️ Back to Payment"):
                st.session_state.current_step = 'payment'
                st.rerun()
        else:
            st.success("✅ Payment captured. Now, verify your identity for check-in.")
 
            # Upload ID card
            uploaded_file = st.file_uploader("📤 Upload your government ID for final verification", type=["jpg", "jpeg", "png"])
            if uploaded_file is not None:
                # Save temp file
                id_image_path = f"temp/final_id_{uploaded_file.name.replace(' ', '_')}"
                with open(id_image_path, "wb") as f:
                    f.write(uploaded_file.read())
 
                state["id_image_path"] = id_image_path
                st.session_state.booking_state = state
 
                if st.button("🔍 Verify Identity", type="primary"):
                    with st.spinner("Verifying your identity..."):
                        try:
                            verified_state = verify_identity_and_continue(state)
                            st.session_state.booking_state = verified_state
 
                            if verified_state.get("verification_status") is True:
                                aadhar_id = verified_state.get("extracted_info", {}).get("id_number", "")
                                hotel_name = verified_state.get("selected_property", {}).get("hotel_name", "")

                                found, room = check_booking_today_in_mongo2(hotel_name, aadhar_id)

                                if found:
                                    st.success(f"✅ Booking found for today at this hotel. Your room number is **{room}**.")
                                else:
                                    st.warning("❌ No booking found for today at this hotel.")
                        except Exception as e:
                            st.error(f"Verification error: {str(e)}")
 
    # Step 9: Final Done Screen
    elif st.session_state.current_step == 'final_done':
        st.balloons()
        st.success("🎉 Completed Booking and Identity Verification Successful!")
 
        st.markdown("✅ Your hotel is booked and your identity has been fully verified.")
        st.markdown("📱 You can now proceed to check-in at the hotel.")
        st.markdown("🏨 We look forward to hosting you!")
 
        if st.button("🏨 Book Another Hotel"):
            st.session_state.booking_state = None
            st.session_state.current_step = 'search'
            st.session_state.selected_property = None
            st.session_state.payment_started = False
            st.session_state.kyc_started = False
            st.session_state.otp_requested = False
            st.session_state.kyc_phone_number = None
            st.rerun()
 
if __name__ == "__main__":
    main()