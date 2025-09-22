"""
Use Case 3: Dokumente & Compliance
Modellansatz: OCR + LLM Parsing
"""

from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel
from typing import List, Dict, Optional, Any
import openai
import pytesseract
from PIL import Image
import cv2
import numpy as np
import json
import logging
from datetime import datetime
import re

app = FastAPI(title="Logistik KI - Dokumentenverarbeitung")

class DocumentData(BaseModel):
    document_id: str
    document_type: str  # "lieferschein", "zolldokument", "rechnung"
    extracted_data: Dict[str, Any]
    confidence_score: float
    processing_timestamp: str
    compliance_flags: List[str] = []

class LieferscheinData(BaseModel):
    lieferant: str
    empfänger: str
    lieferdatum: str
    artikel: List[Dict[str, Any]]
    gewicht: Optional[float] = None
    volumen: Optional[float] = None
    tracking_nummer: Optional[str] = None

class ZolldokumentData(BaseModel):
    absender: str
    empfänger: str
    warenbeschreibung: str
    wert: float
    währung: str
    hs_code: Optional[str] = None
    herkunftsland: str
    zielstaat: str
    zolltarif: Optional[float] = None

class DocumentProcessingService:
    def __init__(self):
        self.openai_client = openai.OpenAI(api_key="your-openai-api-key")
        self.compliance_rules = self._load_compliance_rules()
    
    def _load_compliance_rules(self) -> Dict[str, List[str]]:
        """Lädt Compliance-Regeln für verschiedene Dokumenttypen"""
        return {
            "lieferschein": [
                "Lieferant muss registriert sein",
                "Empfänger-Adresse vollständig",
                "Lieferdatum nicht in der Zukunft",
                "Artikel-Beschreibung ausreichend detailliert"
            ],
            "zolldokument": [
                "HS-Code muss angegeben sein",
                "Warenwert muss plausibel sein",
                "Herkunftsland muss EU-konform sein",
                "Zolltarif muss berechnet werden"
            ]
        }
    
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Bildvorverarbeitung für bessere OCR-Ergebnisse"""
        # Graustufen konvertieren
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Rauschen reduzieren
        denoised = cv2.medianBlur(gray, 3)
        
        # Kontrast verstärken
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        enhanced = clahe.apply(denoised)
        
        # Schwellenwert für bessere Text-Erkennung
        _, thresh = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        return thresh
    
    def extract_text_with_ocr(self, image: np.ndarray) -> str:
        """Text aus Bild mit OCR extrahieren"""
        try:
            # Bild vorverarbeiten
            processed_image = self.preprocess_image(image)
            
            # OCR mit Tesseract
            custom_config = r'--oem 3 --psm 6 -l deu+eng'
            text = pytesseract.image_to_string(processed_image, config=custom_config)
            
            return text.strip()
        except Exception as e:
            logging.error(f"OCR-Fehler: {e}")
            raise HTTPException(status_code=500, detail="OCR-Verarbeitung fehlgeschlagen")
    
    def classify_document_type(self, text: str) -> str:
        """Klassifiziert Dokumenttyp basierend auf Textinhalt"""
        text_lower = text.lower()
        
        # Einfache Regel-basierte Klassifizierung
        if any(keyword in text_lower for keyword in ["lieferschein", "delivery note", "lieferung"]):
            return "lieferschein"
        elif any(keyword in text_lower for keyword in ["zoll", "customs", "hs code", "tariff"]):
            return "zolldokument"
        elif any(keyword in text_lower for keyword in ["rechnung", "invoice", "betrag", "total"]):
            return "rechnung"
        else:
            return "unbekannt"
    
    def parse_lieferschein_with_llm(self, text: str) -> LieferscheinData:
        """LLM-basiertes Parsing von Lieferschein-Daten"""
        prompt = f"""
        Extrahiere strukturierte Daten aus folgendem Lieferschein-Text:
        
        {text}
        
        Extrahiere folgende Informationen im JSON-Format:
        {{
            "lieferant": "Name des Lieferanten",
            "empfänger": "Name des Empfängers", 
            "lieferdatum": "YYYY-MM-DD",
            "artikel": [
                {{
                    "bezeichnung": "Artikelbezeichnung",
                    "menge": "Anzahl",
                    "einheit": "Stück, kg, etc.",
                    "preis": "Preis pro Einheit"
                }}
            ],
            "gewicht": "Gesamtgewicht in kg",
            "volumen": "Volumen in m³",
            "tracking_nummer": "Tracking-Nummer falls vorhanden"
        }}
        
        Wenn Informationen nicht verfügbar sind, verwende null.
        Antworte nur mit dem JSON, keine zusätzlichen Erklärungen.
        """
        
        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-4",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1
            )
            
            json_str = response.choices[0].message.content.strip()
            # JSON bereinigen (falls zusätzlicher Text vorhanden)
            json_str = re.search(r'\{.*\}', json_str, re.DOTALL).group()
            
            data = json.loads(json_str)
            return LieferscheinData(**data)
            
        except Exception as e:
            logging.error(f"LLM-Parsing Fehler: {e}")
            raise HTTPException(status_code=500, detail="Daten-Parsing fehlgeschlagen")
    
    def parse_zolldokument_with_llm(self, text: str) -> ZolldokumentData:
        """LLM-basiertes Parsing von Zolldokument-Daten"""
        prompt = f"""
        Extrahiere strukturierte Daten aus folgendem Zolldokument-Text:
        
        {text}
        
        Extrahiere folgende Informationen im JSON-Format:
        {{
            "absender": "Name des Absenders",
            "empfänger": "Name des Empfängers",
            "warenbeschreibung": "Detaillierte Warenbeschreibung",
            "wert": "Warenwert als Zahl",
            "währung": "Währung (EUR, USD, etc.)",
            "hs_code": "HS-Code falls vorhanden",
            "herkunftsland": "Herkunftsland",
            "zielstaat": "Zielstaat",
            "zolltarif": "Zolltarif als Zahl"
        }}
        
        Wenn Informationen nicht verfügbar sind, verwende null.
        Antworte nur mit dem JSON, keine zusätzlichen Erklärungen.
        """
        
        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-4",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1
            )
            
            json_str = response.choices[0].message.content.strip()
            json_str = re.search(r'\{.*\}', json_str, re.DOTALL).group()
            
            data = json.loads(json_str)
            return ZolldokumentData(**data)
            
        except Exception as e:
            logging.error(f"LLM-Parsing Fehler: {e}")
            raise HTTPException(status_code=500, detail="Daten-Parsing fehlgeschlagen")
    
    def check_compliance(self, document_type: str, extracted_data: Dict[str, Any]) -> List[str]:
        """Prüft Compliance-Regeln für extrahierte Daten"""
        flags = []
        rules = self.compliance_rules.get(document_type, [])
        
        if document_type == "lieferschein":
            if not extracted_data.get("lieferant"):
                flags.append("Lieferant nicht identifiziert")
            if not extracted_data.get("empfänger"):
                flags.append("Empfänger nicht identifiziert")
            if not extracted_data.get("lieferdatum"):
                flags.append("Lieferdatum fehlt")
            
            # Datum-Validierung
            lieferdatum = extracted_data.get("lieferdatum")
            if lieferdatum:
                try:
                    delivery_date = datetime.strptime(lieferdatum, "%Y-%m-%d")
                    if delivery_date > datetime.now():
                        flags.append("Lieferdatum in der Zukunft")
                except ValueError:
                    flags.append("Ungültiges Lieferdatum-Format")
        
        elif document_type == "zolldokument":
            if not extracted_data.get("hs_code"):
                flags.append("HS-Code fehlt - Zollabfertigung nicht möglich")
            if not extracted_data.get("wert") or extracted_data.get("wert", 0) <= 0:
                flags.append("Ungültiger oder fehlender Warenwert")
            if not extracted_data.get("herkunftsland"):
                flags.append("Herkunftsland nicht angegeben")
        
        return flags
    
    def calculate_confidence_score(self, text: str, extracted_data: Dict[str, Any]) -> float:
        """Berechnet Konfidenz-Score für Extraktion"""
        # Einfache Heuristik basierend auf Vollständigkeit
        required_fields = {
            "lieferschein": ["lieferant", "empfänger", "lieferdatum"],
            "zolldokument": ["absender", "empfänger", "warenbeschreibung", "wert"],
            "rechnung": ["rechnungsnummer", "betrag", "datum"]
        }
        
        document_type = self.classify_document_type(text)
        fields = required_fields.get(document_type, [])
        
        if not fields:
            return 0.5
        
        filled_fields = sum(1 for field in fields if extracted_data.get(field))
        confidence = filled_fields / len(fields)
        
        # Text-Länge als zusätzlicher Faktor
        text_quality = min(1.0, len(text) / 1000)  # 1000 Zeichen = perfekt
        
        return (confidence * 0.7 + text_quality * 0.3)
    
    def process_document(self, image: np.ndarray, document_id: str) -> DocumentData:
        """Hauptmethode für Dokumentenverarbeitung"""
        # OCR: Text extrahieren
        text = self.extract_text_with_ocr(image)
        
        if not text.strip():
            raise HTTPException(status_code=400, detail="Kein Text im Dokument erkannt")
        
        # Dokumenttyp klassifizieren
        document_type = self.classify_document_type(text)
        
        # LLM-basiertes Parsing
        if document_type == "lieferschein":
            parsed_data = self.parse_lieferschein_with_llm(text)
            extracted_data = parsed_data.dict()
        elif document_type == "zolldokument":
            parsed_data = self.parse_zolldokument_with_llm(text)
            extracted_data = parsed_data.dict()
        else:
            # Fallback für unbekannte Typen
            extracted_data = {"raw_text": text}
        
        # Compliance prüfen
        compliance_flags = self.check_compliance(document_type, extracted_data)
        
        # Konfidenz-Score berechnen
        confidence = self.calculate_confidence_score(text, extracted_data)
        
        return DocumentData(
            document_id=document_id,
            document_type=document_type,
            extracted_data=extracted_data,
            confidence_score=confidence,
            processing_timestamp=datetime.now().isoformat(),
            compliance_flags=compliance_flags
        )

# Service-Instanz
doc_service = DocumentProcessingService()

@app.post("/process-document", response_model=DocumentData)
async def process_document(
    file: UploadFile = File(...),
    document_id: str = "auto"
):
    """API-Endpoint für Dokumentenverarbeitung"""
    
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="Nur Bilddateien werden unterstützt")
    
    # Bild laden
    image_data = await file.read()
    image = cv2.imdecode(np.frombuffer(image_data, np.uint8), cv2.IMREAD_COLOR)
    
    if image is None:
        raise HTTPException(status_code=400, detail="Bild konnte nicht geladen werden")
    
    # Dokument verarbeiten
    if document_id == "auto":
        document_id = f"doc_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    result = doc_service.process_document(image, document_id)
    
    return result

@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "document-processing"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8003)
