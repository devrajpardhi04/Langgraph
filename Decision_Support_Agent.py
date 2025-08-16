import json
import re
import os
from typing import Dict, List, Any, Tuple, Optional
from datetime import datetime, timedelta
from dataclasses import dataclass
from enum import Enum
import requests
import cohere
from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RiskLevel(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

class DecisionType(Enum):
    APPROVE = "approve"
    REJECT = "reject"

@dataclass
class KYCInput:
    """Standardized input structure from KYC system"""
    full_name: Optional[str]
    aadhar_number: Optional[str]
    dob: Optional[str]
    phone_number: Optional[str]
    phone_verified: bool
    kyc_status: Optional[str]

@dataclass
class OCRInput:
    """Standardized input structure from OCR system"""
    full_name: Optional[str]
    aadhaar_number: Optional[str]
    dob: Optional[str]

@dataclass
class DecisionResult:
    """Decision output structure"""
    decision: DecisionType
    risk_level: RiskLevel
    confidence_score: float
    reasons: List[str]
    recommendations: List[str]
    additional_checks_required: List[str]
    metadata: Dict[str, Any]

class KYCKnowledgeBase:
    """RAG-based knowledge base for KYC rules and patterns"""
    
    def __init__(self, cohere_api_key: str, pinecone_api_key: str = None):
        self.co = cohere.ClientV2(cohere_api_key)
        self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
        # Initialize knowledge base with KYC rules and patterns
        self.knowledge_base = self._initialize_knowledge_base()
        self.embeddings = self._create_embeddings()
        
        # Risk scoring weights
        self.risk_weights = {
            'name_mismatch': 0.3,
            'dob_mismatch': 0.25,
            'aadhar_mismatch': 0.35,
            'phone_verification': 0.5,
            'document_quality': 0,
            'suspicious_patterns': 0.2
        }

    def _initialize_knowledge_base(self) -> List[Dict[str, Any]]:
        """Initialize knowledge base with KYC rules, patterns, and guidelines"""
        return [
            {
                "id": "name_validation",
                "category": "name_matching",
                "rule": "Names should match with minor variations allowed for common abbreviations",
                "pattern": "Allow variations like 'MOHAMMED' vs 'MOHAMMAD', 'KUMAR' vs 'KR'",
                "risk_level": "medium",
                "action": "fuzzy_match_analysis"
            },
            {
                "id": "aadhar_format",
                "category": "document_validation", 
                "rule": "Aadhaar number must be exactly 12 digits",
                "pattern": "\\d{12}",
                "risk_level": "high",
                "action": "format_validation"
            },
            {
                "id": "dob_format",
                "category": "date_validation",
                "rule": "Date of birth should be in DD/MM/YYYY format and reasonable age",
                "pattern": "\\d{2}/\\d{2}/\\d{4}",
                "risk_level": "medium",
                "action": "date_validation"
            },
            {
                "id": "phone_verification",
                "category": "contact_verification",
                "rule": "Phone number must be verified via OTP for security",
                "pattern": "phone_verified: true",
                "risk_level": "high",
                "action": "mandatory_verification"
            },
            {
                "id": "suspicious_patterns",
                "category": "fraud_detection",
                "rule": "Check for known fraudulent patterns in data",
                "pattern": "Sequential numbers, repeated patterns, blacklisted data",
                "risk_level": "critical",
                "action": "fraud_analysis"
            },
            {
                "id": "data_consistency",
                "category": "cross_validation",
                "rule": "OCR extracted data should match user-provided data",
                "pattern": "Compare OCR vs user input with tolerance",
                "risk_level": "high",
                "action": "consistency_check"
            },
            {
                "id": "document_quality",
                "category": "image_analysis",
                "rule": "Document image quality affects OCR accuracy",
                "pattern": "Low quality images increase error probability", 
                "risk_level": "medium",
                "action": "quality_assessment"
            },
            {
                "id": "age_validation",
                "category": "demographic_check",
                "rule": "Age should be between 18-100 years for KYC",
                "pattern": "Calculate age from DOB and validate range",
                "risk_level": "medium",
                "action": "age_verification"
            },
            {
                "id": "third_party_status",
                "category": "external_verification",
                "rule": "Third-party KYC verification status is crucial",
                "pattern": "kyc_status: verified/failed/pending",
                "risk_level": "critical",
                "action": "external_validation"
            },
            {
                "id": "incomplete_data",
                "category": "data_completeness",
                "rule": "All mandatory fields must be present and valid",
                "pattern": "Missing or null values in required fields",
                "risk_level": "high", 
                "action": "completeness_check"
            }
        ]

    def _create_embeddings(self) -> np.ndarray:
        """Create embeddings for knowledge base entries"""
        texts = [f"{item['category']} {item['rule']} {item['pattern']}" 
                for item in self.knowledge_base]
        return self.sentence_model.encode(texts)

    def query_knowledge_base(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Query knowledge base using semantic search"""
        query_embedding = self.sentence_model.encode([query])
        similarities = cosine_similarity(query_embedding, self.embeddings)[0]
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            result = self.knowledge_base[idx].copy()
            result['similarity_score'] = similarities[idx]
            results.append(result)
        
        return results

class KYCDecisionAgent:
    """Main decision support agent for KYC verification"""
    
    def __init__(self, cohere_api_key: str, pinecone_api_key: str = None):
        self.knowledge_base = KYCKnowledgeBase(cohere_api_key, pinecone_api_key)
        self.co = cohere.ClientV2(api_key=cohere_api_key)
        
        # Decision thresholds
        self.thresholds = {
            'auto_approve': 0.85,
            'manual_review': 0.65,
            'auto_reject': 0.30
        }

    def normalize_inputs(self, kyc_data: Dict, ocr_data: Dict) -> Tuple[KYCInput, OCRInput]:
        """Normalize inputs from different systems"""
        kyc_input = KYCInput(
            full_name=kyc_data.get('full_name'),
            aadhar_number=kyc_data.get('aadhar_number'),
            dob=kyc_data.get('dob'),
            phone_number=kyc_data.get('phone_number'),
            phone_verified=kyc_data.get('phone_verified', False),
            kyc_status=kyc_data.get('kyc_status')
        )
        
        ocr_input = OCRInput(
            full_name=ocr_data.get('full_name'),
            aadhaar_number=ocr_data.get('aadhaar_number'),
            dob=ocr_data.get('dob'),
        )
        
        return kyc_input, ocr_input

    def calculate_name_similarity(self, name1: str, name2: str) -> float:
        """Calculate name similarity with fuzzy matching"""
        if not name1 or not name2:
            return 0.0
        
        # Normalize names
        name1 = re.sub(r'[^\w\s]', '', name1.upper().strip())
        name2 = re.sub(r'[^\w\s]', '', name2.upper().strip())
        
        # Direct match
        if name1 == name2:
            return 1.0
        
        # Use embedding similarity for semantic matching
        embeddings = self.knowledge_base.sentence_model.encode([name1, name2])
        similarity = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
        
        # Apply common name variation rules
        common_variations = {
    # MOHAMMED/MUHAMMAD variations with OCR confusions
    'MOHAMMED': [
        'MOHAMMAD', 'MOHAMED', 'MUHAMMAD', 'MUHAMMED', 'MOHAMAD', 'MOHMED', 'MOHD', 'MD', 'MOHD.',
        'M0HAMMED', 'MOH4MMED', 'MOHAMM3D', 'MOHAMMFD', 'MOHAMMBD', 'MOHANNED', 'MOHAMMEO'
    ],
    'MUHAMMAD': [
        'MOHAMMED', 'MOHAMMAD', 'MUHAMMED', 'MOHAMAD', 'MOHD', 'MD', 'MOHD.',
        'MUHAMM4D', 'MUHAMM0D', 'MUHAMM8D'
    ],

    # SINGH variations with OCR confusions
    'SINGH': [
        'SINGHJI', 'SINGHANIA', 'SINH', 'SINHG', 'SING', 'S1NGH', 'SINGGH', 'S1NGH', 'SINGH.', 'S1NG', 'SINGN',
        'SINGM', '5INGH', 'SINGHI'
    ],

    # KUMAR variations with OCR confusions
    'KUMAR': [
        'KUMARAN', 'KUMARA', 'KR', 'KUMARI', 'KUMARJI', 'KMR',
        'KUM4R', 'KUM4R', 'KUMAR.', 'KUMARJI', 'KUMR', 'KUMARL', 'KUMAR1'
    ],
    'KUMARI': [
        'KUMAR', 'KUMARAN', 'KMR', 'KUMAR1', 'KUMARI.', 'KUMARIJI'
    ],

    # DEVI variations with OCR confusions
    'DEVI': [
        'DEVIJI', 'DEBI', 'DEVE', 'DEVY', 'DEWI', 'DEVI.', 'DEVIJI', 'DEVI1', 'DEVI7', 'DEVIY', 'DEVIJ'
    ],

    # SHARMA variations
    'SHARMA': [
        'SHARMAJI', 'SARMA', 'SARMAH', 'SHARMAH', 'SHARMAA', 'SH4RMA', 'SHARMA.', '5HARMA', 'SHARNIA'
    ],

    # PATEL variations
    'PATEL': [
        'PATIL', 'PATELJI', 'PATELL', 'PATE1', 'PATEI', 'PATEL.', 'PATELI'
    ],

    # RAO variations
    'RAO': [
        'RAJU', 'RAOJI', 'RAHOO', 'RAO SAHIB', 'RA0', 'R40', 'RAO.', 'RAQ'
    ],

    # REDDY variations
    'REDDY': [
        'REDDI', 'REDDIAR', 'REDDYAR', 'REDDDY', 'REDDY.', 'REDDIY', 'REDDYI', 'REDDV'
    ],

    # CHOUDHARY variations with OCR confusions
    'CHOUDHARY': [
        'CHOWDHURY', 'CHOWDHARY', 'CHAUDHARY', 'CHAUDHURI', 'CHOWDARY', 'CHOWDHRY', 'CHOWDHARI', 'CH0UDHARY', 'CH0WDHARY',
        'CH0WDHURY', 'CH0UDHARI', 'CH0WDHARI'
    ],

    # DAS variations
    'DAS': [
        'DASS', 'DASA', 'DASU', 'DASJI', 'DASGUPTA', 'D45', 'DA5', 'D4S', 'DAS.', 'DASJ'
    ],

    # KAUR variations
    'KAUR': [
        'KAURJI', 'KAURAN', 'KAURR', 'KAUR.', 'KAUR1', 'KAURJ'
    ],

    # PRASAD variations
    'PRASAD': [
        'PRASHAD', 'PRASADA', 'PRASADH', 'PRASADJI', 'PRAS4D', 'PRASAD.', 'PRASAO'
    ],

    # VARMA/VERMA variations
    'VARMA': [
        'VERMA', 'VIRMA', 'VARMAH', 'VARMAJI', 'VARM4', 'VARMA.', 'VARM4', 'V4RMA'
    ],

    # NAIR variations
    'NAIR': [
        'NAIRU', 'NAIRJI', 'NAYAR', 'NAYIR', 'NA1R', 'NAIR.', 'NAIRJ'
    ],

    # PILLAI variations
    'PILLAI': [
        'PILLAIY', 'PILAI', 'PILLAIJI', 'P1LLAI', 'PILLA1', 'PILLAI.', 'PILLAIJ'
    ],

    # MENON variations
    'MENON': [
        'MENONJI', 'MENAN', 'MEN0N', 'MENON.', 'MEN0NJI'
    ],

    # GUPTA variations
    'GUPTA': [
        'GUPTHA', 'GUPTAJI', 'GUPTHA', 'GUPTAH', 'GUPT4', 'GUPTA.', '6UPTA', 'GUP7A'
    ],

    # AGARWAL variations
    'AGARWAL': [
        'AGRAWAL', 'AGARWALA', 'AGRAWALA', 'AGARWALL', 'AGARWALJI', 'AG4RWAL', 'AGARW4L', 'AGARWAL.', 'AGARWAI'
    ],

    # RAM variations
    'RAM': [
        'RAMU', 'RAMJI', 'RAMA', 'RAMAN', 'RAMANA', 'RAM.', 'R4M', 'RAMJ', 'R4MJ'
    ],

    # KRISHNA variations
    'KRISHNA': [
        'KRISHNAJI', 'KRISHAN', 'KRISHNAN', 'KRISHEN', 'KRUSHNA', 'KRUSHNAJI', 'KR1SHNA', 'KRISHN4', 'KRISHNA.', 'KRISHN4'
    ],

    # SURESH variations
    'SURESH': [
        'SURESHA', 'SURESHJI', 'SURESHAN', 'SURESH.', '5URESH', 'SURE5H'
    ],

    # VIJAY variations
    'VIJAY': [
        'VIJAYA', 'VIJAYJI', 'VIJAI', 'VIJAYA', 'VIJ4Y', 'VIJAY.', 'VIJ4I'
    ],

    # ARUN variations
    'ARUN': [
        'ARUNA', 'ARUNJI', 'ARUNAN', 'ARUN.', 'ARVN', 'ARU1'
    ],

    # RAVI variations
    'RAVI': [
        'RAVIE', 'RAVY', 'RAVIJ', 'RAVI.', 'R4VI', 'RAVI1'
    ],

    # AMIT variations
    'AMIT': [
        'AMITH', 'AMITJI', 'AMITABH', 'AM1T', 'AMIT.', 'AM1TH'
    ],

    # AJAY variations
    'AJAY': [
        'AJAYA', 'AJAI', 'AJAYJI', 'AJ4Y', 'AJAY.', 'AJ4I'
    ],

    # RAMESH variations
    'RAMESH': [
        'RAMESHA', 'RAMESHJI', 'RAMESH.', 'R4MESH', 'RAMESH1'
    ],

    # SANTOSH variations
    'SANTOSH': [
        'SANTOSHA', 'SANTOSHJI', 'SANTOSH.', '5ANTOSH', 'SANT05H'
    ],

    # LAKSHMI variations
    'LAKSHMI': [
        'LAXMI', 'LAXMIJI', 'LAKSHMEE', 'LAKSHMIBAI', 'LAK5HMI', 'LAKSHM1', 'LAKSHMI.', 'LAXM1'
    ],

    # POOJA variations
    'POOJA': [
        'PUJA', 'POOJAA', 'PUJAA', 'POOJAH', 'PO0JA', 'POOJA.', 'POOJ4'
    ],

    # ANITA variations
    'ANITA': [
        'ANEETA', 'ANITHA', 'ANITAJI', 'AN1TA', 'ANITA.', 'AN1THA'
    ],

    # GEETA variations
    'GEETA': [
        'GITA', 'GEETHA', 'GEETAA', 'GEETAJI', 'GE3TA', 'GEETA.', 'G3ETA'
    ],

    # SITA variations
    'SITA': [
        'SEETA', 'SITHA', 'SITAA', 'SITAJI', 'S1TA', 'SITA.', 'S1TAA'
    ],
    }

        
        words1 = set(name1.split())
        words2 = set(name2.split())
        
        for word in words1.copy():
            if word in common_variations:
                words1.update(common_variations[word])
        
        for word in words2.copy():
            if word in common_variations:
                words2.update(common_variations[word])
        
        word_overlap = len(words1.intersection(words2)) / max(len(words1), len(words2))
        
        return max(similarity, word_overlap)

    def validate_aadhar_format(self, aadhar: str) -> Tuple[bool, str]:
        """Validate Aadhaar number format and detect patterns"""
        if not aadhar:
            return False, "Aadhaar number is missing"
        
        # Remove spaces and special characters
        clean_aadhar = re.sub(r'[^\d]', '', aadhar)
        
        if len(clean_aadhar) != 12:
            return False, f"Invalid length: {len(clean_aadhar)} digits (expected 12)"
        
        # Check for suspicious patterns
        if len(set(clean_aadhar)) < 3:
            return False, "Suspicious pattern: too few unique digits"
        
        # Check for sequential numbers
        if self._is_sequential(clean_aadhar):
            return False, "Suspicious pattern: sequential numbers detected"
        
        return True, "Valid format"

    def _is_sequential(self, number: str) -> bool:
        """Check if number contains long sequential patterns"""
        for i in range(len(number) - 3):
            sequence = number[i:i+4]
            if all(int(sequence[j+1]) == int(sequence[j]) + 1 for j in range(3)):
                return True
        return False

    def validate_dob(self, dob: str) -> Tuple[bool, str, int]:
        """Validate date of birth and calculate age"""
        if not dob:
            return False, "Date of birth is missing", 0
        
        try:
            # Parse date
            dob_obj = datetime.strptime(dob, '%d/%m/%Y')
            current_date = datetime.now()
            
            # Calculate age
            age = current_date.year - dob_obj.year
            if current_date.month < dob_obj.month or \
               (current_date.month == dob_obj.month and current_date.day < dob_obj.day):
                age -= 1
            
            # Validate age range
            if age < 18:
                return False, f"Age {age} is below minimum requirement (18)", age
            elif age > 100:
                return False, f"Age {age} seems unrealistic", age
            
            return True, f"Valid age: {age}", age
            
        except ValueError:
            return False, "Invalid date format (expected DD/MM/YYYY)", 0

    def analyze_data_consistency(self, kyc_input: KYCInput, ocr_input: OCRInput) -> Dict[str, Any]:
        """Analyze consistency between KYC and OCR data"""
        consistency = {
            'name_match': 0.0,
            'aadhar_match': 0.0,
            'dob_match': 0.0,
            'issues': []
        }
        
        # Name consistency
        if kyc_input.full_name and ocr_input.full_name:
            consistency['name_match'] = self.calculate_name_similarity(
                kyc_input.full_name, ocr_input.full_name
            )
            if consistency['name_match'] < 0.7:
                consistency['issues'].append(f"Name mismatch: '{kyc_input.full_name}' vs '{ocr_input.full_name}'")
        
        # Aadhaar consistency
        if kyc_input.aadhar_number and ocr_input.aadhaar_number:
            kyc_aadhar = re.sub(r'[^\d]', '', kyc_input.aadhar_number)
            ocr_aadhar = re.sub(r'[^\d]', '', ocr_input.aadhaar_number)
            consistency['aadhar_match'] = 1.0 if kyc_aadhar == ocr_aadhar else 0.0
            if consistency['aadhar_match'] == 0.0:
                consistency['issues'].append(f"Aadhaar mismatch: '{kyc_aadhar}' vs '{ocr_aadhar}'")
        
        # DOB consistency  
        if kyc_input.dob and ocr_input.dob:
            consistency['dob_match'] = 1.0 if kyc_input.dob == ocr_input.dob else 0.0
            if consistency['dob_match'] == 0.0:
                consistency['issues'].append(f"DOB mismatch: '{kyc_input.dob}' vs '{ocr_input.dob}'")
        
        return consistency

    def get_ai_recommendation(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Get AI-powered recommendation using Cohere"""
        prompt = f"""You are an expert KYC verification analyst. Analyze the following KYC data and provide recommendations:

KYC Data:
- Name: {context['kyc_name']}
- Aadhaar: {context['kyc_aadhar']}
- DOB: {context['kyc_dob']}
- Phone Verified: {context['phone_verified']}
- Third-party Status: {context['kyc_status']}

OCR Data:
- Name: {context['ocr_name']}
- Aadhaar: {context['ocr_aadhar']}
- DOB: {context['ocr_dob']}

Data Consistency:
- Name Match Score: {context['name_match']:.2f}
- Aadhaar Match: {context['aadhar_match']}
- DOB Match: {context['dob_match']}
- Issues: {context['issues']}

Risk Factors:
{json.dumps(context['risk_factors'], indent=2)}

Based on this analysis, provide a JSON response with:
1. risk_assessment: (low/medium/high/critical)
2. recommended_action: (approve/reject/manual_review/request_additional_info)
3. confidence_score: (0-1 as a decimal)
4. reasons: (array of key reasons for your decision)
5. recommendations: (array of additional recommendations)

Respond only with valid JSON format without any additional text or explanations."""

        try:
            response = self.co.chat(
                model="command-r-plus",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=1000
            )
            
            content = response.message.content[0].text
            
            # Extract JSON from response
            json_start = content.find('{')
            json_end = content.rfind('}') + 1
            
            if json_start != -1 and json_end != -1:
                json_content = content[json_start:json_end]
                return json.loads(json_content)
            else:
                # Try to parse the entire content as JSON
                return json.loads(content)
                
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse AI response as JSON: {e}")
            logger.error(f"Response content: {content}")
            return {"error": f"JSON parsing failed: {str(e)}"}
        except Exception as e:
            logger.error(f"AI recommendation failed: {e}")
            return {"error": str(e)}

    def calculate_risk_score(self, kyc_input: KYCInput, ocr_input: OCRInput, 
                           consistency: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        """Calculate comprehensive risk score"""
        risk_factors = {}
        
        # Name mismatch risk
        risk_factors['name_risk'] = 1.0 - consistency['name_match']
        
        # Aadhaar validation risk
        aadhar_valid, aadhar_msg = self.validate_aadhar_format(kyc_input.aadhar_number)
        risk_factors['aadhar_format_risk'] = 0.0 if aadhar_valid else 1.0
        risk_factors['aadhar_consistency_risk'] = 1.0 - consistency['aadhar_match']
        
        # DOB validation risk
        dob_valid, dob_msg, age = self.validate_dob(kyc_input.dob)
        risk_factors['dob_format_risk'] = 0.0 if dob_valid else 1.0
        risk_factors['dob_consistency_risk'] = 1.0 - consistency['dob_match']
        
        # Phone verification risk
        risk_factors['phone_verification_risk'] = 0.0 if kyc_input.phone_verified else 1.0
        
        # Third-party verification risk
        if kyc_input.kyc_status == 'verified':
            risk_factors['third_party_risk'] = 0.0
        elif kyc_input.kyc_status == 'failed':
            risk_factors['third_party_risk'] = 1.0
        else:
            risk_factors['third_party_risk'] = 0.5
        
        # Calculate weighted risk score
        weighted_score = (
            risk_factors['name_risk'] * self.knowledge_base.risk_weights['name_mismatch'] +
            risk_factors['aadhar_format_risk'] * self.knowledge_base.risk_weights['aadhar_mismatch'] +
            risk_factors['aadhar_consistency_risk'] * self.knowledge_base.risk_weights['aadhar_mismatch'] +
            risk_factors['dob_format_risk'] * self.knowledge_base.risk_weights['dob_mismatch'] +
            risk_factors['dob_consistency_risk'] * self.knowledge_base.risk_weights['dob_mismatch'] +
            risk_factors['phone_verification_risk'] * self.knowledge_base.risk_weights['phone_verification'] +
            risk_factors['third_party_risk'] * 0.3
        )
        
        return min(weighted_score, 1.0), risk_factors

    def make_decision(self, kyc_data: Dict, ocr_data: Dict) -> DecisionResult:
        """Main decision-making function"""
        try:
            # Normalize inputs
            kyc_input, ocr_input = self.normalize_inputs(kyc_data, ocr_data)
            
            # Analyze data consistency
            consistency = self.analyze_data_consistency(kyc_input, ocr_input)
            
            # Calculate risk score
            risk_score, risk_factors = self.calculate_risk_score(kyc_input, ocr_input, consistency)
            
            # Query knowledge base for relevant rules
            query = f"KYC verification {kyc_input.kyc_status} phone_verified {kyc_input.phone_verified}"
            relevant_rules = self.knowledge_base.query_knowledge_base(query)
            
            # Prepare context for AI recommendation
            context = {
                'kyc_name': kyc_input.full_name,
                'kyc_aadhar': kyc_input.aadhar_number,
                'kyc_dob': kyc_input.dob,
                'phone_verified': kyc_input.phone_verified,
                'kyc_status': kyc_input.kyc_status,
                'ocr_name': ocr_input.full_name,
                'ocr_aadhar': ocr_input.aadhaar_number,
                'ocr_dob': ocr_input.dob,
                'name_match': consistency['name_match'],
                'aadhar_match': consistency['aadhar_match'],
                'dob_match': consistency['dob_match'],
                'issues': consistency['issues'],
                'risk_factors': risk_factors
            }
            
            # Get AI recommendation
            ai_recommendation = self.get_ai_recommendation(context)
            
            # Determine final decision based on risk score
            if risk_score <= self.thresholds['auto_approve']:
                decision = DecisionType.APPROVE
                risk_level = RiskLevel.LOW
            elif risk_score <= self.thresholds['manual_review']:
                decision = DecisionType.APPROVE
                risk_level = RiskLevel.MEDIUM
            elif risk_score <= self.thresholds['auto_reject']:
                decision = DecisionType.REJECT
                risk_level = RiskLevel.HIGH
            else:
                decision = DecisionType.REJECT
                risk_level = RiskLevel.CRITICAL
            
            # Override with AI recommendation if available and valid
            if 'error' not in ai_recommendation and 'recommended_action' in ai_recommendation:
                ai_action = ai_recommendation['recommended_action'].lower()
                if ai_action in ['approve', 'reject']:
                    try:
                        decision = DecisionType(ai_action)
                    except ValueError:
                        pass  # Keep original decision if AI recommendation is invalid
            
            # Compile reasons and recommendations
            reasons = []
            recommendations = []
            additional_checks = []
            
            # Add consistency issues
            if consistency['issues']:
                reasons.extend(consistency['issues'])
            
            # Add risk factor explanations
            if risk_factors['phone_verification_risk'] > 0:
                reasons.append("Phone number not verified")
                additional_checks.append("Complete phone verification via OTP")
            
            if risk_factors['third_party_risk'] > 0.5:
                reasons.append(f"Third-party KYC status: {kyc_input.kyc_status}")
                if kyc_input.kyc_status != 'verified':
                    additional_checks.append("Complete third-party KYC verification")
            
            # Add AI insights if available
            if 'error' not in ai_recommendation:
                if 'reasons' in ai_recommendation:
                    reasons.extend(ai_recommendation['reasons'])
                if 'recommendations' in ai_recommendation:
                    recommendations.extend(ai_recommendation['recommendations'])
            
            # Default recommendations based on decision
            if decision == DecisionType.APPROVE:
                recommendations.append("Proceed with account activation")
            elif decision == DecisionType.REJECT:
                recommendations.append("Request user to resubmit with correct documents")
            else:
                recommendations.append("Request additional documentation from user")
            
            return DecisionResult(
                decision=decision,
                risk_level=risk_level,
                confidence_score=1.0 - risk_score,
                reasons=reasons,
                recommendations=recommendations,
                additional_checks_required=additional_checks,
                metadata={
                    'risk_score': risk_score,
                    'risk_factors': risk_factors,
                    'consistency_analysis': consistency,
                    'relevant_rules': [rule['id'] for rule in relevant_rules[:3]],
                    'ai_recommendation': ai_recommendation,
                    'processing_timestamp': datetime.now().isoformat()
                }
            )
            
        except Exception as e:
            logger.error(f"Decision making failed: {e}")
            return DecisionResult(
                decision=DecisionType.REJECT,
                risk_level=RiskLevel.HIGH,
                confidence_score=0.0,
                reasons=[f"System error: {str(e)}"],
                recommendations=["Manual review required due to system error"],
                additional_checks_required=["System diagnostic check"],
                metadata={'error': str(e)}
            )

# Main function for standalone usage
def main():
    """
    Main function for standalone Decision Support Agent processing.
    For integrated workflow usage, import KYCDecisionAgent class directly.
    """
    print("Decision Support Agent module loaded successfully.")
    print("For integrated workflow, use: from Decision_Support_Agent import KYCDecisionAgent")
    print("For standalone usage, create an instance: agent = KYCDecisionAgent(cohere_api_key='your_key')")

if __name__ == "__main__":
    main()