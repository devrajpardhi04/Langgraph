import streamlit as st
import json
from datetime import datetime
from typing import Dict, Any, Optional
from groq import Groq
from PIL import Image
import pytesseract
import cv2
import numpy as np
from dataclasses import dataclass, asdict
import logging
import os

groq_api_key = os.getenv("GROQ_API_KEY")


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class ExtractedUserInfo:
    """Data class for extracted user information"""
    full_name: Optional[str] = None
    first_name: Optional[str] = None
    last_name: Optional[str] = None
    date_of_birth: Optional[str] = None
    gender: Optional[str] = None
    nationality: Optional[str] = None
    id_number: Optional[str] = None
    id_type: Optional[str] = None
    address: Optional[str] = None
    issue_date: Optional[str] = None
    expiry_date: Optional[str] = None
    issuing_authority: Optional[str] = None
    phone_number: Optional[str] = None
    email: Optional[str] = None
    confidence_score: float = 0.0
    extracted_text: Optional[str] = None

class IDInfoExtractionAgent:
    """AI Agent for extracting user information from ID documents"""
    
    def __init__(self, groq_api_key: str):
        self.client = Groq(api_key=groq_api_key)
        self.model = "llama3-70b-8192"
        
    def preprocess_image(self, image: Image.Image) -> Image.Image:
        """Preprocess image for better OCR results"""
        try:
            # Convert PIL to OpenCV format
            img_array = np.array(image)
            
            # Convert to grayscale
            if len(img_array.shape) == 3:
                gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
            else:
                gray = img_array
            
            # Apply noise reduction
            denoised = cv2.medianBlur(gray, 3)
            
            # Apply sharpening
            kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
            sharpened = cv2.filter2D(denoised, -1, kernel)
            
            # Enhance contrast
            enhanced = cv2.equalizeHist(sharpened)
            
            # Convert back to PIL
            return Image.fromarray(enhanced)
            
        except Exception as e:
            logger.error(f"Image preprocessing failed: {e}")
            return image
        
    ### ENSURE APPROPRIATE PATH TO TESSERACT.EXE IS PROVIDED BELOW ###    
    pytesseract.pytesseract.tesseract_cmd = r"C:\Users\your.name\tesseract.exe" # This path is just an example

    def extract_text_from_image(self, image: Image.Image) -> str:
        """Extract text from image using OCR"""
        try:
            # Preprocess image
            processed_image = self.preprocess_image(image)
            
            # Configure Tesseract for better accuracy
            custom_config = r'--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz.,-/:() '
            
            # Extract text
            text = pytesseract.image_to_string(processed_image, config=custom_config)
            
            return text.strip()
            
        except Exception as e:
            logger.error(f"OCR extraction failed: {e}")
            return ""
    
    def create_extraction_prompt(self, ocr_text: str) -> str:
        """Create a structured prompt for LLM-based information extraction"""
        # Note: More examples can be added in the prompt to improve performance
        prompt = f"""
You are an expert AI agent specialized in extracting structured information from Indian identity documents.
Analyze the following OCR text extracted from an Aadhaar or other Indian ID, and extract the required user details.

OCR Text:
{ocr_text}

Please extract the following information and return it as a **valid JSON object** with exactly these keys:
- full_name: Complete name as it appears on the document
- first_name: First/given name only
- last_name: Last/family name only
- DOB: Date of birth (strictly prefer DD-MM-YYYY or DD/MM/YYYY, look for patterns like DOB, D.O.B., Birth Date)
- gender: Gender (M/F/Male/Female/Other, look for nearby indicators or single letters M/F)
- nationality: Nationality or citizenship (use 'Indian' if from Aadhaar)
- id_number: ID/Document number (e.g., Aadhaar 12-digit number; remove dots/spaces)
- id_type: Type of document (Aadhaar Card, PAN Card, Passport, etc.)
- issuing_authority: Authority that issued the document (e.g., 'Government of India')
- phone_number: Phone number, if mentioned
- email: Email address, if mentioned

🧾 Example Aadhaar Format:
--------------------------
Government of India

Jane Doe

DOB: 01/01/2000

Female

[Aadhaar logo in Hindi]

0123 4567 8901

Expected Output:
{{
  "full_name": "Jane Doe",
  "first_name": "Jane",
  "last_name": "Doe",
  "DOB": "01/02/2000", 
  "gender": "Female",
  "nationality": "Indian",
  "id_number": "012345678901",
  "id_type": "Aadhaar Card",
  "issuing_authority": "Government of India",
  "phone_number": null,
  "email": null
}}

📌 Important Rules:
1. Return **only** a valid JSON object – no markdown, comments, or explanations.
2. Use `null` for any missing field.
3. Normalize and clean extracted values (e.g., remove punctuation from Aadhaar).
4. Do **not guess**; leave values as null if uncertain.
5. Aadhaar is often written in Hindi or near logo – detect that.
6. Try your best to find DOB and Gender even from fuzzy formats.

Return strictly the JSON object.
"""

        return prompt
    
    def extract_info_with_llm(self, ocr_text: str) -> Dict[str, Any]:
        """Use LLM to extract structured information from OCR text"""
        try:
            prompt = self.create_extraction_prompt(ocr_text)
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a precise information extraction AI. Always return valid JSON."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.1,
                max_tokens=1000
            )
            
            # Extract JSON from response
            response_text = response.choices[0].message.content.strip()
            
            # Clean response to extract JSON
            if "```json" in response_text:
                json_start = response_text.find("```json") + 7
                json_end = response_text.find("```", json_start)
                response_text = response_text[json_start:json_end].strip()
            elif "{" in response_text:
                json_start = response_text.find("{")
                json_end = response_text.rfind("}") + 1
                response_text = response_text[json_start:json_end]
            
            # Parse JSON
            extracted_data = json.loads(response_text)
            return extracted_data
            
        except json.JSONDecodeError as e:
            logger.error(f"JSON parsing failed: {e}")
            return {}
        except Exception as e:
            logger.error(f"LLM extraction failed: {e}")
            return {}
    
    def calculate_confidence_score(self, extracted_data: Dict[str, Any], ocr_text: str) -> float:
        """Calculate confidence score based on extracted information quality"""
        score = 0.0
        max_score = 100.0
        
        # Check for essential fields
        essential_fields = ['full_name', 'id_number', 'date_of_birth']
        for field in essential_fields:
            if extracted_data.get(field) and extracted_data[field] != "null":
                score += 25.0
        
        # Check for additional fields
        additional_fields = ['gender', 'nationality', 'address', 'expiry_date']
        for field in additional_fields:
            if extracted_data.get(field) and extracted_data[field] != "null":
                score += 6.25
        
        # Text quality assessment
        if len(ocr_text) > 50:
            score += 5.0
        
        return min(score, max_score)
    
    def extract_user_info(self, image: Image.Image) -> ExtractedUserInfo:
        """Main method to extract user information from ID document image"""
        try:
            # Step 1: Extract text using OCR
            ocr_text = self.extract_text_from_image(image)
            
            if not ocr_text:
                logger.warning("No text extracted from image")
                return ExtractedUserInfo(extracted_text="No text detected")
            
            # Step 2: Use LLM to structure the information
            extracted_data = self.extract_info_with_llm(ocr_text)
            
            # Step 3: Calculate confidence score
            confidence = self.calculate_confidence_score(extracted_data, ocr_text)
            # Clean Aadhaar number if it contains dots or spaces
            id_number = extracted_data.get('id_number')
            if id_number:
                cleaned_id = ''.join(filter(str.isdigit, id_number))
                if len(cleaned_id) == 12:  # Aadhaar should be 12 digits
                    extracted_data['id_number'] = cleaned_id
                else:
                    logger.warning(f"Unexpected Aadhaar format: {id_number}")

            
            # Step 4: Create structured response
            user_info = ExtractedUserInfo(
                full_name=extracted_data.get('full_name'),
                first_name=extracted_data.get('first_name'),
                last_name=extracted_data.get('last_name'),
                date_of_birth=extracted_data.get('DOB'),
                gender=extracted_data.get('gender'),
                nationality=extracted_data.get('nationality'),
                id_number=extracted_data.get('id_number'),
                id_type=extracted_data.get('id_type'),
                address=extracted_data.get('address'),
                issue_date=extracted_data.get('issue_date'),
                expiry_date=extracted_data.get('expiry_date'),
                issuing_authority=extracted_data.get('issuing_authority'),
                phone_number=extracted_data.get('phone_number'),
                email=extracted_data.get('email'),
                confidence_score=confidence,
                extracted_text=ocr_text
            )
            
            return user_info
            
        except Exception as e:
            logger.error(f"User info extraction failed: {e}")
            return ExtractedUserInfo(
                extracted_text=f"Extraction failed: {str(e)}",
                confidence_score=0.0
            )

def main():
    """Streamlit UI for ID Info Extraction"""
    st.set_page_config(
        page_title="Hotel AI - ID Information Extraction",
        page_icon="🏨",
        layout="wide"
    )
    
    st.title("🏨 Hotel AI - ID Information Extraction Agent")
    st.markdown("---")
    
    # Sidebar for configuration
    with st.sidebar:
    
        # Instructions
        st.header("Instructions")
        st.markdown("""
        1. Upload an ID document image
        2. Supported formats: JPG, PNG, JPEG
        3. Ensure image is clear and readable
        4. The AI will extract user information
        """)
    
    # Main interface
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("📤 Upload ID Document")
        
        uploaded_file = st.file_uploader(
            "Choose an ID document image",
            type=['png', 'jpg', 'jpeg'],
            help="Upload a clear image of an ID document"
        )
        
        if uploaded_file is not None:
            # Display uploaded image
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded ID Document", use_column_width=True)
            
            # Process button
            if st.button("🚀 Extract Information", type="primary"):
                with st.spinner("Extracting information..."):
                    # Initialize agent
                    agent = IDInfoExtractionAgent(groq_api_key)
                    
                    # Extract information
                    user_info = agent.extract_user_info(image)
                    
                    # Store in session state
                    st.session_state.extracted_info = user_info
    
    with col2:
        st.header("📋 Extracted Information")
        
        if hasattr(st.session_state, 'extracted_info'):
            info = st.session_state.extracted_info
            
            # Confidence score
            confidence_color = "green" if info.confidence_score >= 70 else "orange" if info.confidence_score >= 50 else "red"
            st.markdown(f"**Confidence Score:** :{confidence_color}[{info.confidence_score:.1f}%]")
            
            # Display extracted information
            if info.confidence_score > 0:
                st.subheader("Personal Information")
                
                info_dict = asdict(info)
                display_fields = [
                    ('Full Name', 'full_name'),
                    ('First Name', 'first_name'),
                    ('Last Name', 'last_name'),
                    ('Date of Birth', 'DOB'),
                    ('Gender', 'gender'),
                    ('Nationality', 'nationality'),
                ]
                
                for label, key in display_fields:
                    value = info_dict.get(key)
                    if value and value != "null":
                        st.text(f"{label}: {value}")
                
                st.subheader("Document Information")
                doc_fields = [
                    ('ID Number', 'id_number'),
                    ('ID Type', 'id_type'),
                    ('Issue Date', 'issue_date'),
                    ('Expiry Date', 'expiry_date'),
                    ('Issuing Authority', 'issuing_authority'),
                ]
                
                for label, key in doc_fields:
                    value = info_dict.get(key)
                    if value and value != "null":
                        st.text(f"{label}: {value}")
                
                st.subheader("Contact Information")
                contact_fields = [
                    ('Address', 'address'),
                    ('Phone Number', 'phone_number'),
                    ('Email', 'email'),
                ]
                
                for label, key in contact_fields:
                    value = info_dict.get(key)
                    if value and value != "null":
                        st.text(f"{label}: {value}")
                
                # Raw OCR text (expandable)
                with st.expander("Raw OCR Text"):
                    st.text_area("Extracted Text", info.extracted_text, height=150)
                
                # Download extracted data
                json_data = json.dumps(asdict(info), indent=2)
                st.download_button(
                    label="📥 Download JSON",
                    data=json_data,
                    file_name=f"extracted_info_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json"
                )
            
            else:
                st.error("Failed to extract information. Please try with a clearer image.")
        
        else:
            st.info("Upload an ID document to see extracted information here.")
    
    # Footer
    st.markdown("---")
    st.markdown("**Hotel AI Agent System** | ID Information Extraction Module")

if __name__ == "__main__":
    main()