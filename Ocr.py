import json
import pytesseract
import cv2
import numpy as np
from PIL import Image, ImageEnhance
from typing import List, Tuple
import re
import cohere
import os

co = cohere.ClientV2(os.getenv("COHERE_API_KEY"))
pytesseract.pytesseract.tesseract_cmd = r"C:\Users\debanjan.guha\tesseract.exe"

class IDTextExtractor:
    def __init__(self):
       self.multishot_prompt = self.create_multishot_prompt()
    pass

    def create_multishot_prompt(self) -> str:
        """Create a multi-shot prompt with examples for ID data extraction"""
        return """You are an expert at extracting structured information from Indian ID documents (Aadhaar card). 
Given OCR text from these documents, extract the following fields:
- full_name: The full name as it appears on the document, in capital letters with individual words separated by spaces.
- aadhaar_number: The 12-digit Aadhaar number, with all spaces removed.
- dob: The date of birth in DD/MM/YYYY format.
If any field is not found, use null. Return only valid JSON format.

Examples:

Input OCR Text: "--- Extracted Text #1 ---
a be ag BA W GOVERNMENTOFINDIA AADHARR SAMARTHSHARMA 20061986 OAD 123456789012 MYAADHAAR

--- Extracted Text #2 ---
a be ag BA \\. GOVERNMENT OF INDIA AADHARR * SAMARTH SHARMA fp ) 20-06-1986 OAD 1234 5678 9012 MY AADHAAR 

--- Extracted Text #3 ---
ES SS 4 rie y GOVERNMENTOFINDIA AADNAAR SAMARTHSHARMA J Male 20061986 123456789012 Ber MYAADHAAR

--- Extracted Text #4 ---
a be x BA W GOVERNMENTOFINDIA AADHARR f SAMARTHSHARMA po 20061986 COBY 123456789012 MYAADHAAR

--- Extracted Text #5 ---
i

--- Extracted Text #6 ---
a be x BA \\. GOVERNMENT OF INDIA AADHARR (* SAMARTH SHARMA po) 20-06-1986 COBY 1234 5678 9012 MY AADHAAR 

--- Extracted Text #7 ---
a 4 rie y GOVERNMENTOFINDIA AADNAAR SAMARTHSHARMA J Male 20061986 123456789012 Bxr MYAADHAAR"
Output: {"full_name": "SAMARTH SHARMA", "aadhaar_number": "123456789012", "dob": "20/06/1986"}

Input OCR Text: "--- Extracted Text #1 ---
F22o22777Se ee GovernmentiofIndialm OTUs J HAGAR Q KamalKumar S wHfafeDOB05032000 FeyMALE 5 Be 4 021800172095 VID9193765747783147 ART3ireneAHdearet

--- Extracted Text #2 ---
a

--- Extracted Text #3 ---
Fp = = = = = = 2 2 2 oo 2 - = 2-7-7 ---------S - ee Governmentiof India OTUs | HA GAR Q | Kamal Kumar S aH fafe/DOB: 05/03/2000 = _ -Fey/ MALE Be 4 vo 0218 0017 2095 VID : 9193 7657 4778 3147 | ART siren, AH dearer

--- Extracted Text #4 ---
S eon FNATPLAT a TN g mete Government ofindar aT HAcTPAR KamalKumar wrfef8DOB05032000 ge9MALE Wr x u Wh S218 00172095 9193765747783147 SS

--- Extracted Text #5 ---
p2o277Se ee Governmentofindial OTETT wAGAR Q KamalKumar S 3FFfefDOB05032000 s qegMALE 5 By 621800172095 VID9193765747783147 ART3irenAHdgearet

--- Extracted Text #6 ---
p= = = = = = 2 2 oo = 2-7 -----------S - ee Governmentofindial= = OTETT | BA GAR Q | Kamal Kumar S FF fef/DOB: 05/03/2000 = qeg/ MALE By ~ 6218 0017 2095 VID : 9193 7657 4778 3147 | ART siren, AH gear

--- Extracted Text #7 ---
4 S FXATBLAT TN Governmentofindamm2 aT inet HActPAR KamalKumar wyfPf8DOB05032000 geaMALE hy x u Wh S218 00172095 9193765747783147 SereAaGeaT"
Output: {"full_name": "KAMAL KUMAR", "aadhaar_number": 621800172095, "dob": "05/03/2000"}

# Input OCR Text: "--- Extracted Text #1 ---
pomaemmnmmmmnnnmnnnnnnmmnnnmmenenme fac GovernmentofIndia ores fea 5 Rishab 8 wrafAfeDOB31122003 eYMALE 2 586594246303 7344 4 art3sirenmANGdeudtet

--- Extracted Text #2 ---
a

--- Extracted Text #3 ---
pom ae mmm mmm nnn nnn nnn nm nnn mene = = = Se (ec) Government of India ores fea 5 Rishab 8 ura fAfe/DOB: 31/12/2003 : ey) MALE 2 5865 9424 6303 : 734 4 4 art siren, AN Gdeudtet

--- Extracted Text #4 ---
S ANABHT ee TAN sweet ae rmmentof Rishab oAfafaDOB31122003 qeaMALE 246303 2865 ca 44 at3ienALHGdeadiet    

--- Extracted Text #5 ---
pomawmmnmmmnnnmnnnnemnnnmemno GovernmentofIndias Sree fea 5 Rishab g wrafAfeDOB31122003 geaMALE 2 586594246303 7344 4 art3sirenANGdeadtet

--- Extracted Text #6 ---
pom aw mn mn nn nnn enn nm enn mo = = Se = Government of'Indias== - Sree fea 5 Rishab g ura fAfe/DOB: 31/12/2003 = gea/ MALE 2 5865 9424 6303 : 734 4 4 art siren, AN Ged

--- Extracted Text #7 ---
S ARaABHT TAN sweet Ge overni mentof as Rishab orAfafeDOB31122003 qeaMALE 5865 aa24 6303 7344 SarosrenzAHueaist"
Output: {"full_name": "RISHAB", "aadhaar_number": "586594246303", "dob": "31/12/2003"}

# Input OCR Text: "--- Extracted Text #1 ---
aTaName To Sidmalhorta 1 aeqakkeDOB28052000 Female BRE 342506531151 BISaaROSSE 3TINHGATHrsteaIiHT

--- Extracted Text #2 ---
i

--- Extracted Text #3 ---
EY ama / Name: To Sid malhorta 1 | | aq ake / DOB: 28/05/2000 _ / Female BR eae ce el 3425 0653 1151 BSS aROS SE STN - WGA Hr steaIiHT

--- Extracted Text #4 ---
GED a OW wnat an aTaName Sidmalhorta wraakkaDOB28052000 x AO yegFemale Roepe rf 342506531151 Ole ACA 3TeaHaaAlHr3teafHT

--- Extracted Text #5 ---
amaName J Sidmalhorta ed aeqakkeaDOB28052000 Female BRE 342506531151 BISaaROSSE STINHGATHTsteaiHwT        

--- Extracted Text #6 ---
Ay

--- Extracted Text #7 ---
EY ama / Name: J. Sid malhorta ed | | aq aka / DOB: 28/05/2000 _ / Female BR eae ce el 3425 0653 1151 BSS aROS SE STI - AGA HT steaiHwT

--- Extracted Text #8 ---
GED a OW wnat an amaName Sidmalhorta wreaakkaDOB28052000 x AO yeayFemale Roepe o 342506531151 Ole ACA 3TeIWaaAlHr3teafHwT"
Output: {"full_name": "SID MALHOTRA", "aadhaar_number": "342506531151", "dob": "28/05/2000"}

# Input OCR Text: "--- Extracted Text #1 ---
niger STUTS FtdALAR GovernmentofIndia atdiaTafesesiaeeiflenxor UniqueIdentificationAuthorityofIndia alevftmAieEnrolmentNo28213503205643 8To Sartrgeredet Hy AryamanSuhasSonawane sSOSuhasraoSonavane 3 YASHRESIDENCYROWHOUSENO8 8PASHANSUSROAD 3PASHAN 8 NEARANUSHREEHOTEL Pashan PuneMaharashtra411021 9049370770 g 5 9 SignatureN Verified i marl Biaeeimecmeeesege bees HENSSootee 3 aeeeoes Pees ak Eetieseete a aeerageon es Reese SEANYWvietoenateeeies nas 31Ge3mTe1XHATHYourAadhaarNo 955061332922 VID9147559069906490 ATest377eATsit3itew wrtrrrrrrrrrrrrrrrrceenrnrriSe foo Governmentofiindial2 orrere 58 orbrGeraBrat 4 AryamanSuhasSonawane g 3 GFTaNTaDOB03102003 S 9 GeaMALE Ky g 2 2 Nn z FY 8 955061332922 Wib9147559069906490 arst377TerRssil3freeet

--- Extracted Text #2 ---
z

--- Extracted Text #3 ---
wig tree STUTS Ftd ALAR Government of India ada Tafese sie flexor Unique Identification Authority of India alevft #Aie:/ Enrolment No.: 2821/35032/05643 To 5 art gers det Hy Aryaman Suhas Sonawane so S/O Suhasrao Sonavane 3 YASH RESIDENCY ROW HOUSE NO. 8& 8 PASHAN SUS ROAD 3 PASHAN 8 NEAR ANUSHREE HOTEL ~ Pashan Pune Maharashtra - 411021 9049370770 g 5 9 Signature No Verified i marl Biaeeimecmeeesege : bap mp HENS cote 3 eee oes Pee Renee ak Ee ties ee te a aaa rage es po Rees ae SEY viet own ateee ies nas 31a: -3mTe1X HATH / Your Aadhaar No. : _ 9550 6133 2922 VID : 9147559069906490 ATest 3772, Arsh 3itew wrt rr rr rrr rr rrr cern rrr ---- ae- foo Government ofiindial== - orrere 5 8 orb Gera Brat 4 Aryaman Suhas Sonawane g 3 GFT aNTa/DOB: 03/10/2003 S 9 Gea/ MALE Ky g 2 : 2 Nn = FY 8 9550 6133 2922 Vib: 9147559069906490 arst 377T)erR, ssi 3freeet

--- Extracted Text #4 ---
3g a erat ARABa STATS FNAGAT GovernmentofIndia WNaafafesesieoewfleaor UniqueIdentificationAuthorityofIndia alevftmAieEnrolmentNo28213503205643 To orirtGereSrat AryamanSuhasSonawane SOSuhasraoSonavane YASHRESIDENCYROWHOUSENO8 PASHANSUSROAD PASHAN NEARANUSHREEHOTEL Pashan PuneMaharashtra411021 9049370770 SignatureNotVeriied Digaallysfpned UNIOUEIBENTIAICATION UTHORITY essa Bx Rey ae Bao2021103p rere as ot on ray 2 ore Ee St a Bk Soe 31Ge3mTe1XHATHYourAadhaarNo 955061332922 VID9147559069906490 Arst317eIArsirswoe pe aN yy 1 nm India I orbrGeraBrat AryamanSuhasSonawane FTaRRaDOB03102003 ge9MALE 955061332922 VID9147559069906490 wATst377T2TR ATSsir3ireor

--- Extracted Text #5 ---
niger STUTS FtdALAN GovernmentofIndia adiaTafersesitaeeorfelenxor UniqueIdentificationAuthorityofIndia alevftwaieEnrolmentNo28213503205643 8To Saretrgeredet Hy AryamanSuhasSonawane sSOSuhasraoSonavane YASHRESIDENCYROWHOUSENO8 8PASHANSUSROAD PASHAN 8NEARANUSHREEHOTEL Pashan PuneMaharashtra411021 9049370770 a 2 oO 9 SignatureN Verified aoe Biaeeimecmeecesege 3 ir ed os ae i ae 3 ieee Pees Eeeerew Reese SEANYWvietoenateeeies ee 31e3mTe11XHATHYourAadhaarNo 955061332922 VID9147559069906490 ATest317eXATsit3iteewt foo WGovemmentotindamenSTEe o6g onirtgeradratt 4 AryamanSuhasSonawane g 3 GFTaNTeDOB03102003 5 o Je5MALE 4 g 2 s a Nn z 3 3 8 R 955061332922 Vi9147559069906490 wArst377T2mR1arsil3ireowt

--- Extracted Text #6 ---
F

--- Extracted Text #7 ---
wig tree STUTS Ftd ALAN Government of India ada Taferse site orfelenxor Unique Identification Authority of India alevft #aie:/ Enrolment No.: 2821/35032/05643 To 5 art gers det Hy Aryaman Suhas Sonawane so S/O Suhasrao Sonavane & YASH RESIDENCY ROW HOUSE NO. 8 8 PASHAN SUS ROAD 3 PASHAN 8 NEAR ANUSHREE HOTEL ~ Pashan Pune Maharashtra - 411021 9049370770 a 2 oO 9 Signature No Verified & aoe Bicep cmeecesege 3 ir ed os ae i ae 3 ieee eee Pee Ree Eee ot ere po Rees ae SEY viet own ateee ies ee 31e:-3mTe11X HATH / Your Aadhaar No. : _ 9550 6133 2922 VID : 9147559069906490 ATest 3172, ATsit 3iteewt foo) @Govemmentotindame= Stee 6g opie Gera drat 4 Aryaman Suhas Sonawane g 3 GFT aNTe/DOB: 03/10/2003 5 Je5/ MALE 4 g 2 s = Nn = 3 3 8 R 9550 6133 2922 Vi 9147559069906490 wars? 377T2mR,, asi! 3ireowt

--- Extracted Text #8 ---
3g eaaah ARABa STUTST FINAGHIT GovernmentofIndia Naefafesesieoawflearor UniqueIdentificationAuthorityofIndia alevftwaieEnrolmentNo28213503205643 To oreirtGeraSrat AryamanSuhasSonawane SOSuhasraoSonavane YASHRESIDENCYROWHOUSENO8 PASHANSUSROAD PASHAN NEARANUSHREEHOTEL Pashan PuneMaharashtra411021 9049370770 SignatureNotVeried Digaallysfpnod UNIOUEIBENTAICATION UTHORITY essa By Rey ae Qao2021103p rere as ot on ray 2 ore Ee St a Bk Soe 31e3mTe11XHATHYourAadhaarNo 955061332922 VID9147559069906490 Arst377eIArsit31woer pe ZEN yy LY nm India oRbrGertBrar AryamanSuhasSonawane FTaRRaDOB03102003 ge9MALE 955061332922 VID9147559069906490 wArst377T27R ATSstr31reor"
Output: {"full_name": "ARYAMAN SUHAS SONAWANE", "aadhaar_number": "955061332922", "dob": "03/10/2003"}

# Input OCR Text: "--- Extracted Text #1 ---
nea a aryName WINEMESANJANAKADIWANAROHIT AyserarteD0B21082002 Z geyMale pa kl ae sete 128888244396 eee sTetseaHrsafaN a

--- Extracted Text #2 ---
1

--- Extracted Text #3 ---
nea a ary / Name: WIRE = SANJANA KA DIWANA ROHIT < Ay serarte / DB: 21/08/2002 | Z gey / Male pa ee kl ae sete 1288 8824 4396 eee sTet - sea Hr sala

--- Extracted Text #4 ---
Raa OW mua aut amqName SANJANAKADIWANAROHIT 4A weaakkaDOB21082002 Uf Zl yegMale OR cere reply AN fl Al 128888244396 Ras PAwNE 3TeIt3GaTHT3TeaIlHw

--- Extracted Text #5 ---
nea a amyName WIRESANJANAKADIWANAROHIT i AyserarteD0B21082002 Z geyMale pa kl ae sete 128888244396 eee sTentsealtHrstafaHN a

--- Extracted Text #6 ---
nea a amy / Name: WIRE = SANJANA KA DIWANA ROHIT < Ay serarte / DB: 21/08/2002 | Z gey / Male pa ee kl ae sete 1288 8824 4396 eee sTent - seal Hr staf a

--- Extracted Text #7 ---
er OW mua aut am4Name SANJANAKADIWANAROHIT 4A weaakkaDOB21082002 Uf Zl yegMale OR cere reply AN fl Al 128888244396 Ras PAwNE 3Te3GaATHrBeaIlHN"
Output: {"full_name": "SANJANA KA DIWANA ROHIT", "aadhaar_number": "128888244396", "dob": "21/08/2002"}

Instructions:
- Extract the full name as it appears on the document
- For Aadhaar numbers, remove all spaces and combine into 12 digits
- For dates, maintain or convert to the DD/MM/YYYY format
- If any field is not found, use null
- Return only valid JSON format
- Names may be followed by relationship indicators like S/O, D/O, W/O (son of, daughter of, wife of)
- Name should be in Capital Letters with individual words separated by spaces.
- You return only one json object per all 7 or 8 extracted texts, which will have the best cumulative info collected so far.


Now extract from this OCR text:"""

    def enhance_image_quality(self, image_path: str) -> np.ndarray:
        # Read image
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not read image from {image_path}")
        
        # Convert to PIL for enhancement
        pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        
        # Enhance contrast and sharpness
        enhancer = ImageEnhance.Contrast(pil_img)
        pil_img = enhancer.enhance(1.5)
        
        enhancer = ImageEnhance.Sharpness(pil_img)
        pil_img = enhancer.enhance(2.0)
        
        # Convert back to OpenCV format
        img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        
        return img

    def preprocess_image(self, image_path: str, method: str = "default") -> np.ndarray:
        """preprocessing with multiple methods"""
        img = self.enhance_image_quality(image_path)
        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if method == "denoise":
            # Apply denoising
            gray = cv2.fastNlMeansDenoising(gray)
        elif method == "threshold":
            # Apply adaptive thresholding
            gray = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                       cv2.THRESH_BINARY, 11, 2)
        elif method == "morph":
            # Apply morphological operations
            kernel = np.ones((1,1), np.uint8)
            gray = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
            gray = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel)
        elif method == "blur":
            # Apply Gaussian blur to reduce noise
            gray = cv2.GaussianBlur(gray, (1, 1), 0)
        # Resize image for better OCR (if too small)
        height, width = gray.shape
        if height < 800 or width < 800:
            scale_factor = max(800/height, 800/width)
            new_width = int(width * scale_factor)
            new_height = int(height * scale_factor)
            gray = cv2.resize(gray, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
        return gray

    def filter_english_only(self, text: str) -> str:
        """Filter text to keep only English characters, numbers, and common punctuation"""
        # Keep only English letters, numbers, spaces, and common punctuation
        filtered = re.sub(r'[^\x00-\x7F]+', ' ', text)  # Remove non-ASCII characters
        # Clean up multiple spaces
        filtered = re.sub(r'\s+', ' ', filtered)
        return filtered.strip()

    def preprocess_for_numbers(self, gray: np.ndarray) -> np.ndarray:
        """Special preprocessing to improve number recognition"""
        # Apply bilateral filter to reduce noise while keeping edges sharp
        filtered = cv2.bilateralFilter(gray, 9, 75, 75)
        
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        enhanced = clahe.apply(filtered)
        
        # Apply slight dilation to make numbers thicker/clearer
        kernel = np.ones((1,1), np.uint8)
        dilated = cv2.dilate(enhanced, kernel, iterations=1)
        
        return dilated

    def extract_text_multiple_configs(self, processed_img: np.ndarray) -> list:
        """Try multiple OCR configurations optimized for English and numbers"""
        from PIL import Image
        results = []
        # Convert processed_img (numpy array) to PIL Image
        if len(processed_img.shape) == 2:  # grayscale
            pil_img = Image.fromarray(processed_img)
        else:  # color
            pil_img = Image.fromarray(cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB))
        # Configuration 1: English only with number optimization
        config1 = r'--oem 3 --psm 6 -l eng -c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz /-:.()'
        # Configuration 2: English only, treat as single text block
        config2 = r'--oem 3 --psm 8 -l eng -c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz /-:.()'
        # Configuration 3: English only, single uniform block
        config3 = r'--oem 3 --psm 6 -l eng -c classify_bln_numeric_mode=1'
        # Configuration 4: Numbers and letters optimized
        config4 = r'--oem 3 --psm 7 -l eng -c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'
        # Configuration 5: Sparse text, English only
        config5 = r'--oem 3 --psm 11 -l eng -c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz /-:.()'
        configs = [config1, config2, config3, config4, config5]
        for config in configs:
            try:
                data = pytesseract.image_to_data(pil_img, config=config, output_type=pytesseract.Output.DICT)
                text = pytesseract.image_to_string(pil_img, config=config)
                filtered_text = self.filter_english_only(text)
                if filtered_text.strip():
                    results.append(filtered_text.strip())
            except Exception as e:
                continue
        return results

    def extract_text(self, image_path: str) -> list:
        """Enhanced text extraction: return all unique non-empty texts from all configs and methods"""
        all_texts = []
        seen_texts = set()
        methods = ["default", "denoise", "morph", "blur", "numbers"]
        for method in methods:
            try:
                processed_img = self.preprocess_image(image_path, method)
                results = self.extract_text_multiple_configs(processed_img)
                for text in results:
                    if text not in seen_texts:
                        all_texts.append(text)
                        seen_texts.add(text)
            except Exception as e:
                continue
        return all_texts
    
    def extract_structured_data(self, ocr_text: str) -> dict[str, any]: # type: ignore
        """Use Cohere to extract structured data from OCR text"""
        try:
            # Create document with OCR text
            documents = [
                {
                    "data": {
                        "title": "OCR Extracted Text",
                        "snippet": ocr_text,
                    }
                }
            ]
            
            # Create message with multi-shot prompt
            message = f"{self.multishot_prompt}\n\n{ocr_text}"
            messages = [{"role": "user", "content": message}]
            
            # Get response from Cohere
            response = co.chat(
                model="command-r-03-2024",
                messages=messages, # type: ignore
                documents=documents, # type: ignore
                temperature=0.1,  # Low temperature for consistent extraction
            )
            
            # Extract JSON from response
            response_text = response.message.content[0].text # type: ignore

            # Remove Markdown code block if present
            if response_text.strip().startswith("```"):
                response_text = re.sub(r"^```[a-zA-Z]*\n?", "", response_text.strip())
                response_text = re.sub(r"\n?```$", "", response_text.strip())

            # Try to parse JSON from response
            json_start = response_text.find('{')
            json_end = response_text.rfind('}') + 1

            if json_start != -1 and json_end != -1:
                json_str = response_text[json_start:json_end]
                return json.loads(json_str)
            else:
                # Fallback: try to extract from the entire response
                return json.loads(response_text.strip())
                
        except json.JSONDecodeError as e:
            print(f"JSON parsing error: {e}")
            print(f"Response was: {response_text}") # type: ignore
            return {"full_name": None, "aadhaar_number": None, "dob": None, "error": "JSON parsing failed"}
        except Exception as e:
            print(f"Error in structured extraction: {e}")
            return {"full_name": None, "aadhaar_number": None, "dob": None, "error": str(e)}