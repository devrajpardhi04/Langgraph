import json
import re
import os
from datetime import datetime
import cohere
from twilio.rest import Client
from twilio.base.exceptions import TwilioException
import requests
from typing import Dict, Optional, Tuple
from dotenv import load_dotenv

load_dotenv()

class KYCSystem:
    def __init__(self):
        # Initialize API clients
        self.cohere_clientV2 = cohere.ClientV2(os.getenv("COHERE_API_KEY"))
        self.twilio_client = Client(
            os.getenv("TWILIO_SID"),
            os.getenv("TWILIO_TOKEN")
        )
        self.twilio_service_sid = os.getenv("TWILIO_SERVICE_TOKEN")
        
        # Initialize user data storage
        self.user_data = {
            "full_name": None,
            "aadhar_number": None,
            "dob": None,
            "phone_number": None,
            "phone_verified": False,
            "kyc_status": None
        }
        
        # Conversation history for context
        self.conversation_history = []
        
        # System prompt for Cohere
        self.system_prompt = """You are an intelligent assistant chatbot that collects user details step-by-step through a friendly conversation.
Your goal is to extract these three required details from the user:
- full name (string)
- aadhar number (12-digit numeric string)
- date of birth (DOB in DD/MM/YYYY format)
- phone number (10-digit numeric string or 12 digit numeric string with country code)

The user may provide full or partial info in any message. Your job is to:
1. Extract any of these fields mentioned in the user's message.
2. Update the current JSON object with extracted values.
3. If any fields are missing, ask for the missing field one by one in a natural way.
4. If all fields are collected, respond with the completed JSON object showing all collected data and politely confirm the completion.

Follow these rules exactly:
- Always return a JSON object with keys: "full_name", "aadhar_number", "dob", "phone_number".
- For missing fields, set the value to null.
- After extracting info from the user message, print the updated JSON.
- Then, ask for the next missing field, or confirm completion if none are missing.
- Use natural, polite language when asking for missing info.
- Validate the Aadhar number format (should be exactly 12 digits).
- Validate DOB format as DD/MM/YYYY; if user provides another format, ask for DOB again in correct format.
- If the user provides info not matching required fields, ignore it politely."""

    def collect_basic_info(self, user_message: str) -> Tuple[str, bool]:
        """
        Function 1: Collect user details using Cohere API
        Returns: (bot_response, is_complete)
        """
        try:
            # Add user message to conversation history
            self.conversation_history.append(f"User: {user_message}")
            
            # Create context with current data and conversation history
            context = f"""
Current user data: {json.dumps(self.user_data)}
Conversation history: {' | '.join(self.conversation_history[-7:])}
User's latest message: {user_message}

Please extract any relevant information and update the JSON accordingly.
"""
            
            messages = [
                {
                    "role": "system",
                    "content": self.system_prompt
                },
                {
                    "role": "user", 
                    "content": context
                }
            ]

            # Generate response using Cohere
            response = self.cohere_clientV2.chat(
                model='command-r-plus',
                messages=messages, # type: ignore
                max_tokens=300,
                temperature=0.2,
                stop_sequences=["\n\n"]
            )
            
            bot_response = response.message.content[0].text.strip() # type: ignore
            # Add bot response to conversation history
            self.conversation_history.append(f"Bot: {bot_response}")
            
            # Extract and update user data from the response
            self._extract_data_from_response(bot_response, user_message)
            
            # Check if all basic info is collected
            is_complete = all([
                self.user_data["full_name"],
                self.user_data["aadhar_number"],
                self.user_data["dob"],
                self.user_data["phone_number"]
            ])
            
            return bot_response, is_complete
            
        except Exception as e:
            return f"Sorry, I encountered an error: {str(e)}", False

    def _extract_data_from_response(self, bot_response: str, user_message: str):
        """Helper function to extract data from user message"""
        # Extract name (look for patterns like "My name is", "I am", etc.)
        if not self.user_data["full_name"]:
            name_patterns = [
                r"(?:my name is|i am|i'm|name is)\s+([a-zA-Z\s]+)",
                r"^([a-zA-Z\s]+)(?:\s|$)"  # Simple name at start
            ]
            for pattern in name_patterns:
                match = re.search(pattern, user_message.lower())
                if match:
                    name = match.group(1).strip().title()
                    if len(name.split()) >= 2:  # At least first and last name
                        self.user_data["full_name"] = name
                        break
        
        # Extract Aadhar number (12 digits)
        if not self.user_data["aadhar_number"]:
            aadhar_match = re.search(r'\b(\d{12})\b', user_message)
            if not aadhar_match:
                aadhar_match = re.search(r'\b(\d{4}\s\d{4}\s\d{4})\b', user_message)
            if aadhar_match:
                self.user_data["aadhar_number"] = aadhar_match.group(1)
        
        # Extract DOB (DD/MM/YYYY format)
        if not self.user_data["dob"]:
            dob_match = re.search(r'\b(\d{1,2}/\d{1,2}/\d{4})\b', user_message)
            if dob_match:
                dob = dob_match.group(1)
                if self._validate_date(dob):
                    self.user_data["dob"] = dob

        # Extract phone number (10 or 12 digits, with or without country code)
        if not self.user_data["phone_number"]:
            phone_match = re.search(r'(\+91[6-9]\d{9}|91[6-9]\d{9}|[6-9]\d{9})', user_message)
            if phone_match:
                phone = phone_match.group(1)
                # Normalize phone number to +91XXXXXXXXXX
                if phone.startswith('+91'):
                    self.user_data["phone_number"] = phone
                elif phone.startswith('91'):
                    self.user_data["phone_number"] = '+' + phone
                elif len(phone) == 10:
                    self.user_data["phone_number"] = '+91' + phone

    def _validate_date(self, date_str: str) -> bool:
        """Validate date format DD/MM/YYYY"""
        try:
            datetime.strptime(date_str, '%d/%m/%Y')
            return True
        except ValueError:
            return False

    def collect_and_verify_phone(self) -> Dict[str, any]: # type: ignore
        """
        Function 2: Send OTP via Twilio to the phone number already collected in user_data
        Returns: Dictionary with status and message
        """
        try:
            phone_number = self.user_data["phone_number"]
            if not phone_number:
                return {
                    "status": "error",
                    "message": "Phone number not found. Please provide your phone number first."
                }
            # Clean and validate phone number
            phone_number = re.sub(r'[^\d+]', '', phone_number)
            # Add country code if not present (assuming India +91)
            if not phone_number.startswith('+'):
                if phone_number.startswith('91'):
                    phone_number = '+' + phone_number
                elif len(phone_number) == 10:
                    phone_number = '+91' + phone_number
                else:
                    return {
                        "status": "error",
                        "message": "Invalid phone number format. Please provide a 10-digit Indian mobile number."
                    }
            # Store normalized phone number
            self.user_data["phone_number"] = phone_number
            # Send OTP via Twilio Verify
            verification = self.twilio_client.verify \
                .v2 \
                .services(self.twilio_service_sid) \
                .verifications \
                .create(to=phone_number, channel='sms')
            return {
                "status": "success",
                "message": f"OTP sent to {phone_number}. Please enter the 6-digit code.",
                "verification_sid": verification.sid
            }
        except TwilioException as e:
            return {
                "status": "error",
                "message": f"Failed to send OTP: {str(e)}"
            }
        except Exception as e:
            return {
                "status": "error",
                "message": f"An error occurred: {str(e)}"
            }

    def verify_otp(self, otp_code: str) -> Dict[str, any]: # type: ignore
        """
        Verify the OTP code entered by user
        Returns: Dictionary with verification status
        """
        try:
            phone_number = self.user_data.get("phone_number")
            if not self.user_data["phone_number"]:
                return {
                    "status": "error",
                    "message": "No phone number found. Please provide phone number first."
                }
            
            # Verify OTP
            verification_check = self.twilio_client.verify \
                .v2 \
                .services(self.twilio_service_sid) \
                .verification_checks \
                .create(to=self.user_data["phone_number"], code=otp_code)
            
            if verification_check.status == 'approved':
                self.user_data["phone_verified"] = True
                return {
                    "status": "success",
                    "message": "Phone number verified successfully!"
                }
            else:
                return {
                    "status": "error",
                    "message": "Invalid OTP. Please try again."
                }
                
        except TwilioException as e:
            return {
                "status": "error",
                "message": f"OTP verification failed: {str(e)}"
            }
        except Exception as e:
            return {
                "status": "error",
                "message": f"An error occurred: {str(e)}"
            }

    def perform_kyc_verification(self, api_provider: str = "mock") -> Dict[str, any]: # type: ignore
        """
        Function 3: Perform KYC verification using third-party API
        
        Args:
            api_provider: Type of KYC provider ("mock", "karza", "signdesk", etc.)
        
        Returns: Dictionary with KYC verification result
        """
        try:
            # Check if all required data is collected
            required_fields = ["full_name", "aadhar_number", "dob", "phone_number"]
            missing_fields = [field for field in required_fields if not self.user_data.get(field)]
            
            if missing_fields:
                return {
                    "status": "error",
                    "message": f"Missing required fields: {', '.join(missing_fields)}"
                }
            
            if not self.user_data["phone_verified"]:
                return {
                    "status": "error",
                    "message": "Phone number not verified. Please verify your phone number first."
                }
            
            # Perform KYC verification based on provider
            if api_provider == "mock":
                return self._mock_kyc_verification()
            else:
                return {
                    "status": "error",
                    "message": f"Unsupported KYC provider: {api_provider}"
                }
                
        except Exception as e:
            return {
                "status": "error",
                "message": f"KYC verification failed: {str(e)}"
            }

    def _mock_kyc_verification(self) -> Dict[str, any]: # type: ignore
        """Mock KYC verification for testing (calls local mock_kyc_api)"""
        aadhar = self.user_data["aadhar_number"]
        dob = self.user_data["dob"]
        full_name = self.user_data["full_name"]

        # Prepare payload for the local mock API
        payload = {
            "aadhar_number": aadhar,
            "dob": dob,
            "full_name": full_name
        }

        try:
            # Call the local mock API (ensure mock_kyc_api.py is running)
            response = requests.post(
                "http://127.0.0.1:5001/mock_kyc_verify",
                json=payload,
                timeout=5
            )
            if response.status_code == 200:
                result = response.json()
                self.user_data["kyc_status"] = "verified" if result.get("status") == "success" else "failed"
                return result
            else:
                return {
                    "status": "error",
                    "message": f"Mock KYC API error: {response.text}"
                }
        except Exception as e:
            return {
                "status": "error",
                "message": f"Could not connect to mock KYC API: {str(e)}"
            }

    def get_user_data(self) -> dict:
        """Return the current user data dictionary."""
        return self.user_data

# Example usage and testing
if __name__ == "__main__":
    # Initialize KYC system
    kyc = KYCSystem()
    
    print("=== KYC System Demo ===")
    print("Step 1: Collecting basic information...")
    
    # Simulate conversation for basic info collection
    test_messages = [
        "Hi, I want to complete my KYC",
        "My name is John Doe and my date of birth is 15/06/1990",
        "My Aadhar number is 123456789012",
        "My phone number is 7718032207"
    ]
    
    for message in test_messages:
        print(f"\nUser: {message}")
        response, is_complete = kyc.collect_basic_info(message)
        print(f"Bot: {response}")
        
        if is_complete:
            print("\n✅ Basic information collection completed!")
            break
    
    print(f"\nCollected data: {kyc.get_user_data()}")
    
    # Step 2: Phone verification
    print("\n=== Step 2: Phone Verification ===")
    phone_result = kyc.collect_and_verify_phone()
    print(f"Phone verification result: {phone_result}")
    
    # Simulate OTP verification
    if phone_result["status"] == "success":
        otp_code = input("Enter the OTP you received on your phone: ")
        otp_result = kyc.verify_otp(otp_code)
        print(f"OTP verification result: {otp_result}")
    
    # Step 3: KYC verification
    print("\n=== Step 3: KYC Verification ===")
    kyc_result = kyc.perform_kyc_verification("mock")
    print(f"KYC verification result: {kyc_result}")
    
    print(f"\nFinal user data: {kyc.get_user_data()}")